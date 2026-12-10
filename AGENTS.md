# AGENTS.md — Building Reliable RAG Applications: From PoC to Production

Cross-agent memory, architectural invariants, and hard-won technical lessons for the O'Reilly live training workshop repository.

## 1. What We Are Building (Workshop Vision)

A spotless, visual-first, zero-setup O'Reilly live training repository that takes attendees along a single progressive story on the **same 66-document Wikipedia + AI/Tech corpus** (Wikipedia + Lilian Weng blogs + Transformer / GPT-3 / GPT-4 / Llama 2 papers):

1. **`notebooks/01-naive-rag.ipynb`** — Build Naive RAG from scratch on 2 articles, visualize chunking windows & 2D embedding space, run an interactive *"Break It Yourself"* chunk-size experiment (`compare_chunk_sizes`), and produce grounded answers with inline `[Source Title]` citations.
2. **`notebooks/02-naive-rag-challenges.ipynb`** — Scale Naive RAG to 66 documents (1,613 chunks), visualize similarity crowding, and expose **4 concrete failure modes** (Exact-Term Miss, Metadata/Source Leak, Vocabulary Mismatch, Nuanced Ranking) with HTML diagnosis cards and a 24-question benchmark baseline (`data/advanced_rag_eval.json`).
3. **`notebooks/03-advanced-rag.ipynb`** — Fix all 4 failures one stage at a time with an idempotent live scoreboard: Hybrid Search (Dense + BM25 RRF) → Metadata Filtering → Query Expansion → Cross-Encoder Reranking, ending with a Production Triage decision guide.
4. **`app/` (Production Capstone App)** — Showcase the post-Advanced-RAG production pillars in a runnable FastAPI + Web UI chatbot that attendees can also extend as a take-home capstone (4 `# CAPSTONE TODO` exercises):
   - **Security & Guardrails** (`app/security.py`): pre-trace PII redaction, prompt-injection/jailbreak blocking, output secret-leak & citation checks.
   - **Agentic Routing & Self-Correction** (`app/agent.py`): skip retrieval for greetings/out-of-scope; auto-retry with query expansion on low rerank confidence or colloquial phrasing.
   - **Observability** (`app/observability.py`): native Langfuse v5 tracing + built-in local Span Waterfall UI (zero external account required).
   - **Automated CI/CD Evals** (`app/evals.py`): red-team security gate (100%), routing gate (≥75%), and retrieval Hit@3 gate (≥85%).

## 2. What Has Been Completed (Current Baseline)

- **Committed & signed on `main` (through `6410feb`):**
  - Unified all 3 notebooks + `notebooks/rag_utils.py` under `notebooks/`; removed legacy `naive-rag/`, `advanced-rag/`, `scifact/`, `scripts/`, `default.sqlite`, and obsolete eval JSONs.
  - Added Notebook 1 & 2 visuals (`plot_chunking_window`, `plot_embedding_space`, `plot_similarity_crowding`), `compare_chunk_sizes` lab, inline `[Source Title]` citations, Excalidraw-style diagram (`imgs/advanced-rag-pipeline.png`), and scrubbed all AI slop.
  - All 3 notebooks execute end-to-end with **0 errors and 0 stderr warnings**.
- **Built & verified in `app/` (FastAPI Capstone):**
  - Full backend (`main.py`, `agent.py`, `retriever.py`, `security.py`, `observability.py`, `config.py`, `evals.py`), single-file 2-column Web UI (`static/index.html`) with live Naive vs. Production toggle and 6 one-click demo chips, and capstone guide (`app/README.md`).
  - Dependencies managed via `uv` (`pyproject.toml` / `uv.lock`, Python 3.11) including `fastapi`, `uvicorn`, `langfuse==5.3.0`.
  - Verified 100% pass on `uv run python -m app.evals` (6/6 security, 4/4 routing, 8/8 Hit@3) and all FastAPI endpoints.

## 3. Non-Negotiable Workshop & UX Rules

- **Zero external setup for attendees:** Always use in-memory `QdrantClient(":memory:")`, reuse cached OpenAI embeddings at `data/.cache/advanced_rag_dense_embeddings.npz` (gitignored), and provide graceful fallbacks when `COHERE_API_KEY` or `LANGFUSE_*` keys are unset.
- **Thin, readable notebook cells:** Keep plumbing, retry loops, HTML cards (`display_challenge_card`, KPI tables), and matplotlib helpers inside `notebooks/rag_utils.py` — never paste giant boilerplate blocks into notebook cells or rely on collapsed code hacks.
- **Visual-first teaching, zero AI slop:** Prefer compact HTML cards, data-driven charts, and crisp engineer-to-engineer prose. Avoid walls of markdown, robotic buzzwords, long monospaced print dumps, or emoji clutter in code/logs.
- **Idempotent notebook state:** Keep `scoreboard` in `03-advanced-rag.ipynb` as a `dict` keyed by stage name so re-running cells out of order updates cleanly without duplicating rows.
- **Git & commit signing:** The maintainer signs commits via 1Password. Do **not** pass `--no-gpg-sign` unless explicitly requested, and do **not** push to remote unless explicitly asked.

## 4. Hard-Won Technical Gotchas (Do Not Re-Introduce)

1. **Qdrant `Prefetch` + `Filter`:** Passing `query_filter` only at the top level of `query_points(..., prefetch=[...])` does **not** filter prefetched dense/BM25 lists. Always pass `filter=flt` inside *each* `models.Prefetch(...)`.
2. **Langfuse v5 (`langfuse==5.3.0`) API:** Uses OpenTelemetry-based observations — `start_as_current_observation(name=..., as_type="guardrail"|"agent"|"retriever"|"generation"|"evaluator"|"span", input=...)`, `get_current_trace_id()`, `get_trace_url(trace_id=...)`, `create_score(...)`, and `flush()`.
3. **Trace & Span Finalization Ordering:** Never return `trace.record.to_dict()` from *inside* `with obs.start_trace(...)` or inner `with trace.span(...)` — exit all context managers first so `total_ms`, `cost_usd`, and the final span are populated (especially on early-exit blocked/out-of-scope routes). Append `SpanRecord` on span **entry** (not exit) so nested spans render in chronological start order.
4. **Pre-Trace PII Redaction:** Always redact PII *before* calling `obs.start_trace(query=...)` so raw emails, SSNs, or API keys never reach Langfuse or trace history.
5. **Self-Correction & Synonym Bridging:** When query expansion runs (`use_expansion=True`), pass expanded context (`f"{query} ({rewrites[0]})"`) to Cohere Rerank too (not just Qdrant hybrid search), and explicitly instruct the generator prompt to bridge everyday terms ↔ equivalent technical terms in context (e.g., *"input columns"* ↔ *"variables/dimensions"*) while refusing unsupported facts.
6. **Zero-Warning Matplotlib & Apple Silicon NumPy:** Use `plt.subplots(..., layout="constrained")` instead of `tight_layout()`, and compute cosine similarity / PCA in `np.float64` with `PCA(n_components=2, svd_solver="full")` + `np.sum((mat / norms) * q_vec, axis=1)` to avoid Apple Silicon BLAS `float32` `RuntimeWarning`s.
