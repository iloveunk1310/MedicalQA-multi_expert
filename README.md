# MedicalQA Multi-Expert (CAMEC)

Vietnamese Medical QA testbed and MVP web app combining **Complexity Routing**, **Chain-of-Thought (CoT)**, **Hybrid RAG with Rerank Abstain**, **Multi-Agent Judge Debate**, and **FastAPI SSE serving**.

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
