# Workshop Setup Guide

Takes ~2 minutes. **No Docker or cloud database needed** — everything runs locally with in-memory Qdrant.

---

## 1. Install `uv` & Sync Python 3.11

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

From the repo root:

```bash
uv sync --group dev
```

---

## 2. Configure `.env`

Create `.env` in the repo root (next to `README.md`):

```bash
OPENAI_API_KEY=your_openai_api_key_here

# Optional: Reranking (falls back to local CrossEncoder if omitted)
COHERE_API_KEY=your_cohere_api_key_here

# Optional: Real Langfuse traces in `app/` (falls back to built-in UI Trace Waterfall)
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```

| Key | Where to Get It | Notes |
|---|---|---|
| `OPENAI_API_KEY` | [platform.openai.com/api-keys](https://platform.openai.com/api-keys) | All 3 notebooks cost ~$0.02 total |
| `COHERE_API_KEY` | [dashboard.cohere.com](https://dashboard.cohere.com/) | Free trial key works; if unset, downloads a ~90 MB local CrossEncoder (`ms-marco-MiniLM-L-6-v2`) from Hugging Face on first run (falls back to RRF order if offline) |
| `LANGFUSE_*` | [cloud.langfuse.com](https://cloud.langfuse.com/) | Free tier; built-in UI waterfall works without it |

---

## 3. Run Notebooks or Capstone App

```bash
uv run jupyter lab                     # Part 1: Notebooks 01 -> 02 -> 03
uv run uvicorn app.main:app --reload   # Part 2: Capstone UI -> http://127.0.0.1:8000
uv run pytest                          # Offline unit & API tests (<2s)
uv run python -m app.evals             # Live CI eval gate
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `OPENAI_API_KEY` not detected | Place `.env` in the repo root and restart the Jupyter kernel or `uvicorn`. |
| Cohere `429` rate limit | Free trial keys allow 10 req/min — Notebook 3 retries with backoff, or unset `COHERE_API_KEY` for instant local reranking. |
| Import / missing package errors | Re-run `uv sync --group dev` and launch via `uv run ...` (not global Python). |
