from __future__ import annotations

from repair.llm_config import call_text_llm, has_provider_credentials
from repair.models import RepairCard, Slice


def explain_slice(sl: Slice, card: RepairCard | None = None) -> str:
    """Call the active LLM provider (Claude, OpenAI, Ministral, Qwen, or Ollama)
    to produce a natural-language explanation of the slice.
    Falls back to a deterministic summary if no credentials are configured.
    """
    if not has_provider_credentials():
        return _fallback_explanation(sl, card)

    try:
        case_snippets = "\n".join(
            f"- [{sc.case.case_id}] Q: {sc.case.question[:80]} | "
            f"faith={sc.case.scores.strict_faithfulness:.2f} "
            f"ret={sc.case.scores.retrieval_relevance:.2f} "
            f"comp={sc.case.scores.answer_completeness:.2f}"
            for sc in sl.cases[:5]
        )

        card_summary = ""
        if card:
            params = ", ".join(f"{p.name}→{p.suggested_value}" for p in card.params)
            card_summary = (
                f"\nProposed repair: {card.label}\n"
                f"Params: {params}\n"
                f"Benefit: {card.expected_benefit}\n"
                f"Tradeoff: {card.expected_tradeoff}"
            )

        prompt = f"""You are analyzing a RAG pipeline failure slice for a researcher.

Slice: {sl.slice_label}
Family: {sl.family.value}
Cases ({sl.size} total), sample:
{case_snippets}

Average scores: {sl.avg_scores}
{card_summary}

Write a 3–4 sentence explanation:
1. Why these cases were grouped together (shared pattern)
2. The likely root cause in plain language
3. Why the proposed repair addresses it (if a repair card is provided)

Be specific and concise. Do not use bullet points."""

        return call_text_llm(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=300,
        )

    except Exception as exc:
        return _fallback_explanation(sl, card) + f"\n\n*(Agent unavailable: {exc})*"


def _fallback_explanation(sl: Slice, card: RepairCard | None) -> str:
    lines = [
        f"**{sl.slice_label}** ({sl.family.value} family, {sl.size} cases)",
        f"Avg scores — faithfulness: {sl.avg_scores.get('strict_faithfulness', 0):.2f}, "
        f"retrieval: {sl.avg_scores.get('retrieval_relevance', 0):.2f}, "
        f"completeness: {sl.avg_scores.get('answer_completeness', 0):.2f}",
    ]
    if card:
        lines.append(f"Repair: {card.label} | Benefit: {card.expected_benefit}")
    return "  \n".join(lines)
