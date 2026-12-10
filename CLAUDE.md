# CLAUDE.md

Guidance for AI coding assistants working in this repository.

## Project Overview

Educational workshop repository for the O'Reilly live training course **"Building Reliable RAG Applications: From PoC to Production"**. All 3 notebooks follow a unified, progressive story on the same Wikipedia + AI/Tech corpus and run self-contained with in-memory Qdrant (`:memory:`).

## Repository Structure

```text
├── notebooks/
│   ├── 01-naive-rag.ipynb             # Naive RAG from scratch (2 Wikipedia articles) + chunk-size lab
│   ├── 02-naive-rag-challenges.ipynb  # Scale to 66 docs & expose 4 failure modes + baseline
│   ├── 03-advanced-rag.ipynb          # Fix all 4 failures: Hybrid + Filter + Expansion + Rerank
│   └── rag_utils.py                   # Corpus loader, caching, eval engine & visualizations
├── app/                               # Production Capstone FastAPI app (Security, Agent, Observability, Evals)
│   ├── main.py / static/index.html    # FastAPI endpoints + Live Trace Waterfall Web UI
│   ├── agent.py / retriever.py        # Agentic routing, self-correcting retry & Advanced RAG
│   ├── security.py / observability.py # PII redaction, injection guardrails & Langfuse v5 tracing
│   ├── evals.py / README.md           # Automated CI quality gate & 4 Capstone TODO exercises
├── data/
│   ├── wiki_articles/                 # 6 pre-cleaned Wikipedia articles (Notebook 1)
│   ├── extended_wiki_articles/        # 66 clean multi-source docs (+ metadata) for Notebooks 2, 3 & app
│   ├── advanced_rag_eval.json         # 24-question diagnostic benchmark (6 per failure mode)
│   └── .cache/                        # Gitignored local OpenAI embedding cache (~5.6 MB)
├── imgs/                              # Excalidraw-style architecture diagrams
├── pyproject.toml / uv.lock           # Python 3.11 dependencies managed by uv
└── README.md / SETUP.md               # Workshop documentation
```

## Development Commands

```bash
# Install dependencies
uv sync

# Launch JupyterLab for Notebooks 1–3
uv run jupyter lab

# Launch Production Capstone FastAPI app (http://127.0.0.1:8000)
uv run uvicorn app.main:app --reload

# Run CI/CD eval & security red-team suite
uv run python -m app.evals
```

## Key Design Conventions

- **Zero external Qdrant setup:** All notebooks use `QdrantClient(":memory:")` with OpenAI `text-embedding-3-small` + FastEmbed `Qdrant/bm25` + Cohere `rerank-english-v3.0` (with local fallbacks if API keys are missing).
- **Thin, readable notebook cells:** Keep boilerplate (caching, retry loops, HTML cards, matplotlib plotting) inside `notebooks/rag_utils.py` so notebook cells focus purely on RAG concepts.
- **Visual-first outputs:** Prefer HTML KPI/diagnosis cards and clean data-driven charts over long monospaced print dumps or walls of markdown text.
- **Idempotent scoreboards:** `scoreboard` in `03-advanced-rag.ipynb` is a `dict` keyed by stage name so re-running any cell updates in place cleanly.
- **Cross-agent memory & technical gotchas:** See [AGENTS.md](./AGENTS.md) for the full workshop vision, completed baseline, Git/1Password signing rules, and hard-won pitfalls (Qdrant `Prefetch` filtering, Langfuse v5 API, trace finalization ordering, pre-trace PII redaction, and Apple Silicon BLAS warnings).
