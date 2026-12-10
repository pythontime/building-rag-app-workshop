# Building Reliable RAG Applications Workshop

Materials for the O'Reilly live training course: **[Building Reliable RAG Applications: From PoC to Production](https://learning.oreilly.com/live-events/building-reliable-rag-applications-from-poc-to-production/0642572012347/)**.

The workshop follows a progressive, visual-first **3-notebook story** plus a **Production Capstone App (`app/`)** on the same Wikipedia + AI/Tech knowledge base — with **zero external database setup required** (everything runs self-contained with in-memory Qdrant).

---

## Quick Start

### 1. Install `uv` & Sync Dependencies

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and install Python 3.11 + dependencies
git clone https://github.com/Sarangk90/building-rag-app-workshop.git
cd building-rag-app-workshop
uv sync
```

### 2. Configure API Keys

Create a `.env` file in the project root (see [`SETUP.md`](SETUP.md) for details):

```bash
OPENAI_API_KEY=your_openai_api_key_here
COHERE_API_KEY=your_cohere_api_key_here   # Recommended for Stage 4 Reranking (local CrossEncoder fallback if omitted)
```

### 3. Launch JupyterLab

```bash
uv run jupyter lab
```

---

## Workshop Structure

### Part 1 — Hands-On Notebooks (`notebooks/`)

Open **`notebooks/`** in JupyterLab and run the 3 notebooks in order:

| # | Notebook | Corpus | What You'll Build & Learn |
|---|---|---|---|
| **1** | [`notebooks/01-naive-rag.ipynb`](notebooks/01-naive-rag.ipynb) | 2 Wikipedia articles | Build Naive RAG from scratch, visualize chunk overlap & 2D embedding space, run a chunk-size lab |
| **2** | [`notebooks/02-naive-rag-challenges.ipynb`](notebooks/02-naive-rag-challenges.ipynb) | 66 multi-source docs (1,613 chunks) | Scale the exact same Naive RAG pipeline and expose **4 real-world failure modes** + cosine similarity crowding |
| **3** | [`notebooks/03-advanced-rag.ipynb`](notebooks/03-advanced-rag.ipynb) | Same 66 docs & 24-query benchmark | Fix all 4 failure modes step-by-step — **Hybrid Search (Dense + BM25 + RRF)**, **Metadata Filtering**, **Query Expansion**, and **Reranking** (`Hit@1: 33% → 83%`, `Hit@3: 62.5% → 96%`) |

### Part 2 — Production Capstone App (`app/`)

Takes Notebook 3 out of Jupyter and into a **FastAPI production RAG service + live Trace Inspector UI** demonstrating **Security Guardrails, Agentic Routing & Self-Correction, Langfuse Observability, and Automated CI Evals** — plus 9 guided follow-up exercises in **[`EXERCISES.md`](EXERCISES.md)**.

```bash
# Start the Production RAG Assistant + Live Trace Inspector UI (http://127.0.0.1:8000)
uv run uvicorn app.main:app --reload

# Run fast offline unit & FastAPI tests (<2s, zero API keys)
uv run pytest

# Run the automated live CI/CD evaluation & red-team security gate
uv run python -m app.evals
```

> Notebooks 2 & 3 and `app/` share a local OpenAI embedding cache (`data/.cache/`): first run takes ~15s and ~$0.01; re-runs boot in ~2s.

---

## Repository Structure

```text
├── notebooks/
│   ├── 01-naive-rag.ipynb             # Build Naive RAG from scratch + chunk-size lab
│   ├── 02-naive-rag-challenges.ipynb  # Expose 4 failure modes + baseline
│   ├── 03-advanced-rag.ipynb          # Fix all 4 failures + visual scoreboard
│   └── rag_utils.py                   # Reusable helpers, caching & visualizations
├── app/                               # Production Capstone App (PoC -> Production)
│   ├── main.py                        # FastAPI server (/api/chat, /api/traces, /api/feedback, /docs)
│   ├── agent.py                       # Single-hop agentic router + self-correcting retrieval loop
│   ├── retriever.py                   # Production Hybrid + Filter + Expansion + Rerank retriever
│   ├── security.py                    # PII redaction + prompt-injection & output guardrails
│   ├── observability.py               # Native Langfuse v5 tracing + thread-safe local Span Waterfall
│   ├── evals.py                       # Automated CI/CD eval & red-team security gate
│   ├── static/                        # Modular Web UI (index.html, styles.css, app.js)
│   └── README.md                      # Capstone setup, codebase map & guardrail library guide
├── tests/                             # Fast offline pytest unit & FastAPI endpoint suite
├── data/
│   ├── wiki_articles/                 # 6 pre-cleaned Wikipedia articles (Notebook 1)
│   ├── extended_wiki_articles/        # 66 multi-source articles (Notebooks 2, 3 & app)
│   └── advanced_rag_eval.json         # 24-question multi-category diagnostic benchmark
├── imgs/                              # Architecture diagrams
├── EXERCISES.md                       # 9 guided take-home exercises (slide-ready link)
├── SETUP.md                           # Environment & troubleshooting guide
└── pyproject.toml                     # Python 3.11 dependencies & pytest/ruff config (uv)
```
