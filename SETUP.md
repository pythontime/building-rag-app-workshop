# Workshop Setup Guide

Getting ready for the workshop takes ~2 minutes. **No Docker or cloud database setup is required** — all 3 notebooks run self-contained with in-memory Qdrant (`:memory:`).

---

## 1. Install `uv` & Dependencies

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

From the repository root, install Python 3.11 and all required packages:

```bash
uv sync
```

---

## 2. Configure API Keys

Create a `.env` file in the project root:

```bash
OPENAI_API_KEY=your_openai_api_key_here

# Recommended for Notebook 3 Stage 4 (Reranking); falls back to a local CrossEncoder if omitted
COHERE_API_KEY=your_cohere_api_key_here
```

- **OpenAI API key:** Get one at [platform.openai.com](https://platform.openai.com/api-keys). Running all 3 notebooks costs ~$0.02 total.
- **Cohere API key (optional):** Free trial keys are available at [dashboard.cohere.com](https://dashboard.cohere.com/). If omitted, Notebook 3 automatically uses a local `CrossEncoder` fallback.

---

## 3. Start JupyterLab

```bash
uv run jupyter lab
```

Open **`notebooks/`** and run the notebooks in order:
1. `notebooks/01-naive-rag.ipynb` — Naive RAG from scratch (2 Wikipedia articles)
2. `notebooks/02-naive-rag-challenges.ipynb` — Scaling to 66 docs & 4 real failure modes
3. `notebooks/03-advanced-rag.ipynb` — Hybrid Search, Metadata Filtering, Query Expansion & Reranking

> **Embedding Cache:** Notebooks 2 & 3 share a local embedding cache at `data/.cache/advanced_rag_dense_embeddings.npz`. The first run takes ~15 seconds to embed all 1,613 chunks; every run after that finishes indexing in ~2 seconds.

---

## Troubleshooting

- **`OPENAI_API_KEY` not detected:** Make sure `.env` is in the project root (next to `README.md`) and restart the Jupyter kernel.
- **Cohere trial rate limit (429):** Free trial keys allow 10 calls/min. Notebook 3 automatically retries with backoff and displays progress; or unset `COHERE_API_KEY` to use the local CrossEncoder fallback instantly.
- **Missing packages:** Re-run `uv sync` from the project root and verify JupyterLab was started with `uv run jupyter lab`.
