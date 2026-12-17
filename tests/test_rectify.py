"""Automated test suite for Rectify routing, repair cards, deltas, provenance, and cloud safety."""
from __future__ import annotations

import os
from pathlib import Path
import re
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from repair import llm_config, provenance
from repair.clustering import build_slices, slice_cases
from repair.delta_report import compute_delta
from repair.loader import load_eval_results
from repair.models import (
    ChunkRelevance,
    DiagnosticFields,
    EvalCase,
    FailureFamily,
    HallucinatedClaim,
    RAGVueScores,
    RepairSlice,
)
from repair.repair_planner import build_repair_card


def _make_case(
    case_id: str,
    scores: RAGVueScores,
    diag: DiagnosticFields | None = None,
) -> EvalCase:
    return EvalCase(
        case_id=case_id,
        question="When was Python 3.0 released?",
        answer="Python 3.0 was released in 2008.",
        contexts=["Python 3.0 was released on December 3, 2008."],
        scores=scores,
        diagnostics=diag or DiagnosticFields(),
    )


def test_deterministic_routing_and_repair_cards():
    # 1. Healthy case -> FailureFamily.none
    healthy = _make_case(
        "c_healthy",
        RAGVueScores(
            strict_faithfulness=0.95,
            answer_relevance=0.92,
            retrieval_relevance=0.90,
            answer_completeness=0.90,
            context_utilization=0.90,
            coherence=0.95,
            clarity=0.95,
        ),
        DiagnosticFields(per_chunk_relevance=[ChunkRelevance(chunk_id=0, relevance=0.9)]),
    )

    # 2. Retrieval failure (low retrieval_relevance & weak chunks)
    ret_fail = _make_case(
        "c_ret",
        RAGVueScores(
            strict_faithfulness=0.80,
            answer_relevance=0.60,
            retrieval_relevance=0.20,
            answer_completeness=0.40,
            context_utilization=0.50,
            retrieval_coverage=0.25,
        ),
        DiagnosticFields(per_chunk_relevance=[ChunkRelevance(chunk_id=0, relevance=0.2)]),
    )

    # 3. Grounding failure (hallucinated temporal claim)
    grd_fail = _make_case(
        "c_grd",
        RAGVueScores(
            strict_faithfulness=0.20,
            answer_relevance=0.85,
            retrieval_relevance=0.85,
            answer_completeness=0.80,
            context_utilization=0.80,
        ),
        DiagnosticFields(
            per_chunk_relevance=[ChunkRelevance(chunk_id=0, relevance=0.85)],
            hallucinated_claims=[
                HallucinatedClaim(claim="Released in 2015", type="temporal", reason="Wrong year")
            ],
        ),
    )

    # 4. Abstention failure (negative_rejection < 0.5)
    abs_fail = _make_case(
        "c_abs",
        RAGVueScores(
            strict_faithfulness=0.80,
            answer_relevance=0.80,
            retrieval_relevance=0.80,
            answer_completeness=0.80,
            context_utilization=0.80,
            negative_rejection=0.10,
        ),
        DiagnosticFields(per_chunk_relevance=[ChunkRelevance(chunk_id=0, relevance=0.8)]),
    )

    sliced = slice_cases([healthy, ret_fail, grd_fail, abs_fail])
    by_id = {sc.case.case_id: sc for sc in sliced}

    assert by_id["c_healthy"].family == FailureFamily.none
    assert by_id["c_ret"].family == FailureFamily.retrieval
    assert by_id["c_grd"].family == FailureFamily.grounding
    assert by_id["c_abs"].family == FailureFamily.abstention

    slices = build_slices(sliced)
    failure_slices = [s for s in slices if s.slice_type != RepairSlice.none]
    assert len(failure_slices) == 3

    for sl in failure_slices:
        card = build_repair_card(sl)
        assert card is not None
        assert card.affected_cases
        assert card.confidence > 0


def test_shipped_eval_run_loads_and_slices():
    bm25_eval = Path(__file__).resolve().parents[1] / "evals" / "eval_run_bm25.json"
    assert bm25_eval.exists()
    cases = load_eval_results(bm25_eval)
    assert len(cases) > 0
    sliced = slice_cases(cases)
    assert len(sliced) == len(cases)


def test_compute_delta_verdicts():
    before = [
        _make_case(
            "c1",
            RAGVueScores(
                strict_faithfulness=0.2,
                answer_relevance=0.3,
                retrieval_relevance=0.4,
                answer_completeness=0.2,
            ),
        ),
        _make_case(
            "c2",
            RAGVueScores(
                strict_faithfulness=0.8,
                answer_relevance=0.8,
                retrieval_relevance=0.8,
                answer_completeness=0.8,
            ),
        ),
    ]
    after = [
        _make_case(
            "c1",
            RAGVueScores(
                strict_faithfulness=0.9,
                answer_relevance=0.9,
                retrieval_relevance=0.8,
                answer_completeness=0.85,
            ),
        ),
        _make_case(
            "c2",
            RAGVueScores(
                strict_faithfulness=0.8,
                answer_relevance=0.8,
                retrieval_relevance=0.8,
                answer_completeness=0.8,
            ),
        ),
    ]
    report = compute_delta(before, after, card_id="R1", cluster_type="R1_partial_coverage", family="retrieval")
    assert report.improved == ["c1"]
    assert report.unchanged == ["c2"]
    assert report.regressed == []
    assert report.improvement_rate == 0.5
    assert report.avg_deltas["strict_faithfulness"] > 0


def test_provenance_approve_reject_reopen_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "PROVENANCE_PATH", tmp_path / "prov.json")

    sl = build_slices(
        slice_cases([
            _make_case(
                "c1",
                RAGVueScores(strict_faithfulness=0.2, retrieval_relevance=0.8, answer_completeness=0.8, context_utilization=0.8),
                DiagnosticFields(per_chunk_relevance=[ChunkRelevance(chunk_id=0, relevance=0.8)]),
            )
        ])
    )[0]
    card = build_repair_card(sl)
    assert card is not None

    rec = provenance.log_approval(card, approved_by="keerthi")
    assert rec["action"] == "approved"
    assert not provenance.is_closed(card.card_id)

    provenance.log_rejection(card, rejected_by="keerthi", reason="acceptable")
    assert provenance.is_closed(card.card_id)

    assert provenance.reopen(card.card_id) is True
    assert not provenance.is_closed(card.card_id)

    assert provenance.delete_record(card.card_id, rec["approved_at"]) is True
    assert provenance.get_history() == []


def test_multi_provider_llm_config_and_thread_isolation(monkeypatch):
    for env_var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MISTRAL_API_KEY", "OPENROUTER_API_KEY", "HF_TOKEN", "RECTIFY_LLM_PROVIDER", "RECTIFY_LLM_MODEL"):
        monkeypatch.delenv(env_var, raising=False)

    assert llm_config.get_active_provider() == "ollama"
    assert llm_config.has_provider_credentials("ollama") is True
    assert llm_config.has_provider_credentials("mistral") is False

    # Qwen 3 <think> stripping
    assert llm_config.strip_think_tags("<think>internal notes</think>Final summary.") == "Final summary."

    # Multi-thread ContextVar isolation
    results = {}

    def worker(name: str, cfg: dict[str, str]):
        llm_config.set_runtime_config(cfg)
        results[name] = (
            llm_config.get_active_provider(),
            llm_config.get_active_model(),
            llm_config.get_config_value("MISTRAL_API_KEY"),
            llm_config.get_config_value("OPENROUTER_API_KEY"),
        )

    t1 = threading.Thread(
        target=worker,
        args=("alice", {"RECTIFY_LLM_PROVIDER": "mistral", "MISTRAL_API_KEY": "ms-alice"}),
    )
    t2 = threading.Thread(
        target=worker,
        args=("bob", {"RECTIFY_LLM_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "or-bob"}),
    )
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert results["alice"] == ("mistral", "ministral-8b-latest", "ms-alice", "")
    assert results["bob"] == ("openrouter", "qwen/qwen3-8b", "", "or-bob")
    assert os.getenv("MISTRAL_API_KEY") is None
    assert os.getenv("OPENROUTER_API_KEY") is None


def test_call_text_llm_open_weights_mock(monkeypatch):
    import sys

    fake_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="<think>check</think>Root cause: low recall."))]
    )
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = fake_resp
    fake_openai_cls = MagicMock(return_value=fake_client)
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=fake_openai_cls))

    with llm_config.use_runtime_config({
        "RECTIFY_LLM_PROVIDER": "openrouter",
        "OPENROUTER_API_KEY": "or-test-key",
    }):
        out = llm_config.call_text_llm([{"role": "user", "content": "Explain slice"}])

    assert out == "Root cause: low recall."
    fake_openai_cls.assert_called_once_with(
        api_key="or-test-key",
        base_url="https://openrouter.ai/api/v1",
    )


def test_cloud_security_guardrails():
    root = Path(__file__).resolve().parents[1]
    for rel in ("streamlit_app.py", "repair/ui.py", "repair/explainer.py", "repair/sandbox_runner.py"):
        text = (root / rel).read_text(encoding="utf-8")
        assert re.search(r"os\.environ\[", text) is None, f"Unsafe os.environ[...] write in {rel}"
        assert "os.environ.setdefault(" not in text, f"Unsafe os.environ.setdefault in {rel}"

    app_text = (root / "streamlit_app.py").read_text(encoding="utf-8")
    assert "set_runtime_config" in app_text
    assert "list_eval_files" in app_text
    assert "list_delta_files" in app_text
