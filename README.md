# Building Reliable RAG Applications Workshop

Materials for the O'Reilly live training course: **[Building Reliable RAG Applications: From PoC to Production](https://learning.oreilly.com/live-events/building-reliable-rag-applications-from-poc-to-production/0642572012347/)**.

The workshop follows a progressive, visual-first **3-notebook story** on the same Wikipedia + AI/Tech knowledge base — with **zero external database setup required** (everything runs self-contained with in-memory Qdrant).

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

## Workshop Notebooks

Open the **`notebooks/`** folder and run the 3 notebooks in order:

| # | Notebook | Corpus | What You'll Build & Learn |
|---|---|---|---|
| **1** | [`notebooks/01-naive-rag.ipynb`](notebooks/01-naive-rag.ipynb) | 2 Wikipedia articles | Build Naive RAG from scratch: load, chunk, embed (`text-embedding-3-small`), index in Qdrant, retrieve, and generate grounded answers |
| **2** | [`notebooks/02-naive-rag-challenges.ipynb`](notebooks/02-naive-rag-challenges.ipynb) | 66 multi-source docs (1,613 chunks) | Scale the exact same Naive RAG pipeline and watch it fail across **4 real-world failure modes** (`Hit@1: 33%`, `Hit@3: 62.5%`) |
| **3** | [`notebooks/03-advanced-rag.ipynb`](notebooks/03-advanced-rag.ipynb) | Same 66 docs & 24-query benchmark | Fix all 4 failure modes step-by-step — **Hybrid Search (Dense + BM25 + RRF)**, **Metadata Filtering**, **Query Expansion**, and **Reranking** (`Hit@1: 33% → 83%`, `Hit@3: 62.5% → 96%`) |

> Notebooks 2 & 3 automatically cache OpenAI chunk embeddings locally in `data/.cache/` (first run takes ~15 seconds and ~$0.01; re-runs take ~2 seconds).

---

## Repository Structure

```text
├── notebooks/
│   ├── 01-naive-rag.ipynb             # Build Naive RAG from scratch
│   ├── 02-naive-rag-challenges.ipynb  # Expose 4 failure modes + baseline
│   ├── 03-advanced-rag.ipynb          # Fix all 4 failures + visual scoreboard
│   └── rag_utils.py                   # Reusable helpers, caching & visualizations
├── data/
│   ├── wiki_articles/                 # 6 pre-cleaned Wikipedia articles (Notebook 1)
│   ├── extended_wiki_articles/        # 66+ multi-source articles (Notebooks 2 & 3)
│   └── advanced_rag_eval.json         # 24-question multi-category diagnostic benchmark
├── imgs/                              # Architecture diagrams
├── SETUP.md                           # Environment & troubleshooting guide
└── pyproject.toml                     # Python 3.11 dependencies (uv)
```
