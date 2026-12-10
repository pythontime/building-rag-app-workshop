# Building Reliable RAG Applications: From PoC to Production

Materials for the O'Reilly live training course **[Building Reliable RAG Applications: From PoC to Production](https://learning.oreilly.com/live-events/building-reliable-rag-applications-from-poc-to-production/0642572012347/)**.

Everything runs locally with **zero external database setup** (in-memory Qdrant + cached OpenAI embeddings).

![Workshop Journey: From PoC to Production](imgs/workshop-journey.png)

---

## Quick Start

```bash
# 1. Install uv (macOS / Linux)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Clone & sync Python 3.11 environment
git clone https://github.com/Sarangk90/building-rag-app-workshop.git
cd building-rag-app-workshop
uv sync
```

Create `.env` in the repo root (full setup & Windows instructions in [`SETUP.md`](SETUP.md)):

```bash
OPENAI_API_KEY=your_openai_api_key_here
COHERE_API_KEY=your_cohere_api_key_here   # Optional (falls back to local CrossEncoder)
```

---

## Part 1 — Hands-On Notebooks (`notebooks/`)

```bash
uv run jupyter lab
```

| # | Notebook | Corpus | Key Outcome |
|---|---|---|---|
| **1** | [`01-naive-rag.ipynb`](notebooks/01-naive-rag.ipynb) | 2 Wikipedia articles | Build Naive RAG from scratch, chunk-size lab, 2D embedding plot, inline citations |
| **2** | [`02-naive-rag-challenges.ipynb`](notebooks/02-naive-rag-challenges.ipynb) | 66 docs (1,613 chunks) | Expose **4 failure modes** (Exact Term, Metadata Leak, Vocabulary Mismatch, Ranking) |
| **3** | [`03-advanced-rag.ipynb`](notebooks/03-advanced-rag.ipynb) | Same 66 docs + 24q eval | Hybrid RRF → Metadata Filter → Query Expansion → Rerank (`Hit@1: 33% → 83%`, `Hit@3: 62.5% → 96%`) |

---

## Part 2 — Production Capstone App (`app/`)

Takes Notebook 3 into a FastAPI service with **Guardrails, Agentic Routing & Retry, Langfuse + Local Observability, and Automated CI Evals** — see [`app/README.md`](app/README.md) and **[`EXERCISES.md`](EXERCISES.md)**.

![Production RAG Architecture](imgs/production-rag-architecture.png)

```bash
uv run uvicorn app.main:app --reload   # Chat + Live Trace Inspector -> http://127.0.0.1:8000
uv run pytest                          # Fast offline unit & API tests (<2s, zero API keys)
uv run python -m app.evals             # Live CI gate (Security, Routing, Hit@3)
```

![Production RAG Assistant and Live Span Waterfall UI](imgs/capstone-ui.png)

> **Embedding cache:** Notebooks 2–3 and `app/` share `data/.cache/` (~15s / ~$0.01 first run; ~2s on every re-run).

---

## Repository Map

```text
├── notebooks/      # 01-naive-rag, 02-naive-rag-challenges, 03-advanced-rag + rag_utils.py
├── app/            # FastAPI server (main, agent, retriever, security, observability, evals, static/)
├── tests/          # Offline pytest suite (unit + FastAPI TestClient)
├── data/           # 66 clean Wikipedia/Blog/arXiv/Report docs + 24q diagnostic benchmark
├── imgs/           # Architecture & progression diagrams
├── EXERCISES.md    # 9 guided take-home exercises (slide-ready link)
├── SETUP.md        # Environment & troubleshooting guide
└── pyproject.toml  # Python 3.11 dependencies, pytest & ruff config (uv)
```
