<h1 align="center">Rectify</h1>
<p align="center">
  <strong>An Interactive Post-Evaluation Workbench for RAG Diagnosis, Repair &amp; Verification</strong>
</p>

<p align="center">
  <a href="https://rectify-ragvue.streamlit.app/">
    <img src="https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?style=flat-square&labelColor=1e293b&logo=streamlit&logoColor=white" alt="Live Demo"/>
  </a>
  <img src="https://img.shields.io/badge/Failure_Routing-Deterministic-6366f1?style=flat-square&labelColor=1e293b" alt="Deterministic Routing"/>
  <img src="https://img.shields.io/badge/Taxonomy-4_Families_%C2%B7_23_Slices-0d9488?style=flat-square&labelColor=1e293b" alt="Taxonomy"/>
  <img src="https://img.shields.io/badge/LLM_Backends-Claude_%C2%B7_OpenAI_%C2%B7_Ministral_%C2%B7_Qwen_%C2%B7_Ollama-0284c7?style=flat-square&labelColor=1e293b" alt="Supported LLM Backends"/>
  <img src="https://img.shields.io/badge/License-Apache_2.0-475569?style=flat-square&labelColor=1e293b" alt="License"/>
</p>

https://github.com/user-attachments/assets/30b03d0a-a107-49c2-8c1d-9b74450163d4

Rectify sits downstream of your RAG evaluator (such as [RAGVue](https://github.com/KeerthanaMurugaraj/RAGVue-Diagnostic)). It takes per-case evaluation results, groups failures by root cause into named repair slices, proposes config-level fixes, lets you approve and edit them, reruns only the broken cases, and shows a verified before/after delta report.

## Quick Start

```bash
git clone https://github.com/KeerthanaMurugaraj/Rectify-An-Interactive-Workbench-for-Post-Evaluation-RAG-Repair-and-Verification.git
cd Rectify-An-Interactive-Workbench-for-Post-Evaluation-RAG-Repair-and-Verification
pip install -r requirements.txt      # lightweight UI + BM25 + multi-LLM support
# pip install -r requirements-full.txt  # optional: adds dense embeddings & RAGAS
streamlit run streamlit_app.py
```

Three sample eval files are included in `evals/` (plus 3 sample delta reports in `evals/deltas/`) — load any of them from the **Upload / Load** tab to explore the full workflow instantly with no API key setup.

### Running Tests

```bash
pytest -v
```

---
## Interface Screenshots

Selected screenshots of the Streamlit interface are available in the [`Streamlit_screenshots/`](Streamlit_screenshots/) folder.

---
## Why Rectify?

Most RAG evaluation tools tell you *what score a case got*. They do not tell you:
- Which cases share the same root cause
- What specifically to change in your pipeline
- Whether the change actually helped

Rectify closes that loop.

| | RAGVue / RAGAS / ARES | Rectify |
|---|---|---|
| Per-case failure scores | ✓ | ✓ |
| Group cases by root cause | ✗ | ✓ |
| Suggest a specific config fix | ✗ | ✓ |
| Developer approval before applying | ✗ | ✓ |
| Verified before/after delta | ✗ | ✓ |
| Compound failure detection | ✗ | ✓ |

---

## How It Works

```
Baseline RAG run
      ↓
Evaluate with RAGVue 
      ↓
Route each case into a macro failure family
      ↓
Assign a named repair slice within the family
      ↓
Detect compound failures (secondary family)
      ↓
Generate a repair card (config patch)
      ↓
Developer inspects, approves or edits
      ↓
Sandbox rerun on affected cases only
      ↓
Before/after delta report
```

### Two-layer failure routing

**Layer 1 — 4 macro families** (deterministic, priority-ordered):

| Family | Primary signal |
|---|---|
| Abstention | Model answers when it should refuse |
| Retrieval | Evidence quality or coverage problems |
| Grounding | Answer is unfaithful to retrieved context |
| Generation | Clarity, coherence, or completeness degraded |

**Layer 2 — 23 named repair slices** within each family (e.g. R2 Noisy retrieval, G2 Entity substitution, Q3 Internal inconsistency, S1 Partial aspect coverage).

**Secondary family detection** — when two families co-fire, Rectify generates a compound repair card that patches both layers at once.


## App Tabs

| Tab | What it does |
|---|---|
| **📂 Upload / Load** | Select one of the included eval files or upload your own RAGVue JSON |
| **🔎 Case Explorer** | Inspect every case: query · contexts · generated answer · gold answer · scores · config — filterable by family, retriever, verdict |
| **🔍 Diagnose** | Slice breakdown by family, avg scores, root cause per slice — export HTML report |
| **🛠 Repair Lab** | Full repair workflow — inspect, approve, run sandbox, view before/after answer comparison |
| **📈 Delta Explorer** | Persisted before/after metric deltas for every sandbox run across sessions |
| **📋 Approval History** | Audit log of all approved and rejected repairs with sandbox outcome |

---

## Repair Cards

Each repair slice produces a repair card with:
- A short label and rationale
- Editable config parameters (current → suggested value)
- Expected benefit and expected tradeoff
- Confidence score (scales with slice size)
- Scope: entire slice or single case

**7 patchable config params:** `retriever_top_k` · `chunk_size` · `chunk_overlap` · `reranker_enabled` · `prompt_mode` · `abstain_if_unsupported` · `temperature`

**7 prompt modes:** `normal` · `grounded` · `citation_only` · `multi_step` · `structured_output` · `abstain_aware` · `explicit_citation`

---
---

## Project Structure

```
streamlit_app.py        ← main app (6 tabs + sidebar docs)
capture.py              ← @capture.trace decorator + RAGCapture.export()
evaluate.py             ← RAGVue evaluation runner
repair/
  loader.py             ← load RAGVue eval output + proxy metric derivation
  clustering.py         ← two-layer routing (family → slice) + gold-answer pre-filter
  models.py             ← all shared data models (Pydantic v2)
  root_cause.py         ← deterministic root cause per slice
  repair_planner.py     ← repair card templates (23 slices) + compound repair cards
  report.py             ← HTML report generator (diagnosis + repair cards + deltas)
  adapters.py           ← RAGAS → Rectify field mapping
  explainer.py          ← LLM explanation agent (optional, requires API key)
  sandbox_runner.py     ← subset rerun with patched config
  delta_report.py       ← before/after score delta computation
  provenance.py         ← audit log → repair_provenance.json
  ui.py                 ← Repair Lab Streamlit tab
rag/
  runner.py             ← baseline RAG pipeline runner (BM25 / dense / hybrid)
  generator.py          ← Ollama/Mistral answer generator (7 prompt modes)
  bm25_retriever.py     ← BM25 keyword retriever
  dense_retriever.py    ← sentence-transformer dense retriever (all-MiniLM-L6-v2)
  hybrid_retriever.py   ← BM25 + dense hybrid retriever
  chunker.py            ← document chunker with overlap
data/
  corpus.jsonl          ← synthetic document corpus
  questions_100.jsonl   ← 100 evaluation questions
evals/
  eval_run_bm25.json    ← BM25 evaluation results (100 cases)
  eval_run_dense.json   ← Dense evaluation results (100 cases)
  eval_run_hybrid.json  ← Hybrid evaluation results (100 cases)
```

---

## Optional: LLM Explanations & Live Sandbox Reruns

The Repair Lab has a **Generate explanation** button and a **▶ Run Sandbox** button. Both support **Claude (Anthropic)**, **OpenAI**, **open-weights models (Ministral, Qwen)** via Mistral API, OpenRouter, or Hugging Face Inference Router, and **local Ollama** — selectable directly in the sidebar (per-session isolated) or via environment variables:

```bash
export RECTIFY_LLM_PROVIDER=anthropic   # anthropic | openai | mistral | openrouter | huggingface | ollama
export ANTHROPIC_API_KEY=your_key_here  # or OPENAI_API_KEY / MISTRAL_API_KEY / OPENROUTER_API_KEY / HF_TOKEN
```
Without an API key, **Generate explanation** falls back to a deterministic summary. The explanation agent does not affect routing, slicing, or repair decisions.

---

## Ecosystem: RAGVue → Rectify

| Step | Tool | Live Demo | Role |
|---|---|---|---|
| **1. Evaluate** | [RAGVue](https://github.com/KeerthanaMurugaraj/RAGVue-Diagnostic) | [ragvue-diagnostic.streamlit.app](https://ragvue-diagnostic.streamlit.app/) | Reference-free per-case evaluation across 22 retrieval, grounding, and answer metrics |
| **2. Diagnose & Repair** | **Rectify** *(this repo)* | [rectify-ragvue.streamlit.app](https://rectify-ragvue.streamlit.app/) | Clusters failures into 23 slices, proposes human-approved config patches, and verifies before/after deltas |

## Key Design Principles

- **Rule-based routing, not ML clustering** — fully deterministic, reproducible, no training data
- **LLM for explanation only** — does not route or decide
- **Config patches only** — repairs are parameter changes, never code mutations
- **Developer at the decision point** — no repair is applied without explicit approval
- **Provenance as a first-class output** — every decision is logged with who, when, and measured effect

## LICENSE

This project is released under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.
