# MedicalQA Multi-Expert (CAMEC)

Vietnamese Medical QA testbed and MVP web app combining **Complexity Routing**, **Chain-of-Thought (CoT)**, **Hybrid RAG with Rerank Abstain**, **Multi-Agent Judge Debate**, and **FastAPI SSE serving**.

## Key Contributions

- **Vietnamese Medical RAG Corpus (`A5`: `64,573` docs / `146,897` parents / `302,626` children):** Extracted `1,426` Vietnam Ministry of Health clinical guidelines/procedures and `700` National Pharmacopoeia (2018) monographs with section-isolated contextual parent-child chunking and Markdown table-header preservation (`0/688` broken tables), unified with `ViMedAQA (train)` contexts and clinical web sources (`0` GPU seconds CPU assembly in ~3.3 min).
- **Anti-Leakage 4-Tier OOD Benchmark (`VM14K`):** Cleaned `12,488 → 11,173` questions into `Train (4,474) / Val (1,133) / Test (5,566)` across `9,594` leak groups and `75` specialty clusters, cutting cross-split semantic leakage (`cosine >= 0.85` on mean-centered `ViHealthBERT`) from **`10.90%` (random) to `0.00%`** (`21/21` integrity checks passed).
- **Hybrid RAG with Calibrated Abstention & Low-VRAM Web Deployment:** Combined `ViHealthBERT` + `BM25` + RRF + `bge-reranker-v2-m3` with model-calibrated cutoff gating (`t* = 0.60` for `Qwen3.5-9B`, `t* = 0.25` for `Gemma-E4B`), served via `FastAPI` + SSE + SQLite WAL within **`2.74 GiB` VRAM** on a 4 GB GPU (`Quadro T1000`).

## Benchmark Results (VM14K OOD Test, N = 5,566)

All runs use greedy decoding (`temperature = 0.0`, Non-Thinking mode). Significance vs. `0-shot` is measured via two-tailed Exact McNemar.

| Model | Method | Overall Acc | $\Delta$ vs 0-shot | Context Acc | Latency / q | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`Qwen3.5-9B`** | `0-shot` | `67.27%` | — | — | `0.23s` | Baseline |
| | `CoT` | `69.12%` | `+1.85 pp` | — | `8.31s` | `68` parse fails |
| | `RAG A2 (t=0.60)` | `67.39%` | `+0.12 pp` | `72.31%` | — | `p = 0.736` (n.s.) |
| | `RAG A3 (t=0.60)` | `67.73%` | `+0.46 pp` | `72.55%` | — | `p = 0.234` (n.s.) |
| | **`RAG A5 (t=0.60)`** | **`68.51%`** | **`+1.24 pp`** | **`74.07%`** | **`0.92s`** | **`p = 0.0027`, 9× faster than CoT** |
| | `P1: Router → 0-shot/CoT` | `69.08%` | `+1.81 pp` | — | `3.63s` | Train-free router, `1` parse fail |
| | `P2: Router → 0-shot/RAG A5` | `67.88%` | `+0.61 pp` | — | `0.78s` | `p = 0.0428`, 10.6× faster than CoT |
| **`Gemma-E4B`** | `0-shot` | `59.14%` | — | — | `0.07s` | Baseline |
| | `RAG A2 (t=0.60)` | `60.06%` | `+0.92 pp` | `66.39%` | — | `p = 0.0138` |
| | `RAG A3 (t=0.60)` | `60.51%` | `+1.37 pp` | `66.73%` | — | `p = 0.0014` |
| | **`RAG A5 (t=0.60)`** | **`60.91%`** | **`+1.77 pp`** | **`67.09%`** | **`0.49s`** | **`p = 8.8e-5`, `+4.28 pp` on triggered** |
| | **`RAG A5 (t*=0.25)`** | **`61.35%`** | **`+2.21 pp`** | — | — | Calibrated lower cutoff |

- **Super-additive multi-source synergy:** Standalone `A2` and `A3` do not beat `0-shot` significantly on `Qwen3.5-9B`, whereas unified `A5` beats `0-shot`, `A2`, and `A3` (`p < 0.01`). When both sources appear in the same prompt (`BOTH_mixed`, `561` questions), accuracy peaks at **`77.36%`** (`Qwen3.5-9B`) and **`71.30%`** (`Gemma-E4B`).
- **Model-dependent abstention & routing headroom:** Optimal cutoff shifts downward for smaller readers (`t* = 0.60` on `9B` vs. `t* = 0.25` on `E4B`); `Oracle (0-shot + CoT + RAG A5)` reaches **`83.63%`**, motivating learned `Knowledge-Gap` routing in CAMEC.

## Pipeline Architecture

```mermaid
flowchart LR
    Q["Query (Free-text / MCQ)"] --> R["Complexity Router (Quyet-1.0-Medium)"]
    R -- "LOW" --> Z["Zero-shot Agent (E_0)"]
    R -- "MEDIUM / HIGH" --> CoT["CoT Expert (E_CoT)"]
    R -- "MEDIUM / HIGH" --> RET["Hybrid RAG (FAISS + BM25 + RRF + Rerank)"]
    RET -- "score >= 0.5" --> RAG["RAG Expert (E_RAG)"]
    RET -- "score < 0.5 (Abstain)" --> J["Judge Agent"]
    CoT --> J
    RAG --> J
    J -- "Early stop / Converged / max_rounds" --> OUT["Final Answer + Citations + Trace Log"]
    J -- "Asymmetric Round 2" --> CoT
    J -- "Asymmetric Round 2" --> RAG
    Z --> OUT
```

### Core Components

- **Complexity Router (`app/core/router.py`)** — Uses `Quyet-1.0-Medium` (`local` GGUF or `api` mode) to classify queries as `LOW`, `MEDIUM`, or `HIGH` from direct single-letter decision outputs with fallback to `MEDIUM` on error. `LOW` takes the fast path (`E_0`).
- **CoT Expert (`app/agents/cot_expert.py`)** — Clinical step-by-step Chain-of-Thought reasoning (`E_CoT`).
- **Hybrid RAG Expert (`app/agents/rag_expert.py`, `rag.py`)** — Retrieves from the Parent-Child Vietnamese medical KB (FAISS dense + BM25 + weighted RRF + Cross-Encoder reranker). Uses a rerank cutoff (`0.5` default) to abstain when retrieved evidence is noisy or off-topic, avoiding forced citations.
- **Multi-Agent Council & Judge (`app/core/orchestrator.py`, `app/agents/judge.py`)** — Runs `E_CoT` and `E_RAG` in parallel, then evaluates on 3 axes (`Correctness`, `Completeness`, `Safety`):
  - **Confidence-based Early Stopping**: stops after Round 1 when one expert scores `>= 8.5/10` and the opposing argument is refuted.
  - **Asymmetric Revision**: in Round 2+, freezes passing experts and only asks refuted/weak experts to revise.
- **FastAPI Serving & Web UI (`app/main.py`, `static/index.html`)** — Async backend with concurrency semaphore, real-time SSE streaming, dual trace persistence (SQLite WAL + JSONL), and a Vietnamese web UI supporting free-text, VM14K samples, custom MCQ (2–8 options), collapsible reasoning trace, and per-question LOG view/print/export.

### Key API Endpoints

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Web testing UI |
| `GET /api/health` | Hardware profile, router mode, retrieval & judge config |
| `GET /api/samples` | Curated free-text & VM14K MCQ samples |
| `POST /api/ask` | Synchronous execution returning full `ExecutionTrace` JSON |
| `POST /api/ask/stream` | SSE stream (`routed`, `retrieved`, `experts_round`, `judge_round`, `final`) |
| `GET /api/traces/{trace_id}` | Fetch stored trace JSON |
| `GET /api/traces/{trace_id}/log` | Download/view full structured Markdown trace log |

## Quick Start

```powershell
# 1. Install web dependencies
pip install -r requirements-web.txt

# 2. Configure API keys and endpoints
copy .env.example .env

# 3. Run FastAPI server (see instruction.md to start local Quyet GGUF router)
uvicorn app.main:app --host 127.0.0.1 --port 8000

# 4. Run tests
python -m unittest discover -s tests -v
```

- Full local setup guide (Windows 4 GB VRAM + Quyet GGUF): [instruction.md](instruction.md)
- Colab / Kaggle guide: [COLAB_KAGGLE.md](COLAB_KAGGLE.md)
- Runtime profile config: [configs/mas_web.yaml](configs/mas_web.yaml)
