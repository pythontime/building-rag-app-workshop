# Take-Home Exercises & Capstone Extensions

Hands-on follow-up exercises for the O'Reilly live training course **"Building Reliable RAG Applications: From PoC to Production"**.

Every exercise builds directly on this repository (`app/`, `notebooks/`, `tests/`), points to the exact files and functions you'll touch, and ends with a concrete verification command.

---

## Quick Index

| # | Track | Exercise | Difficulty | Est. Time | Primary Files |
|---|---|---|---|---|---|
| **1** | Retrieval & Data | [Bring Your Own Documents (Custom Corpus)](#exercise-1--bring-your-own-documents) | Warm-Up | 15 min | `data/extended_wiki_articles/`, `notebooks/rag_utils.py`, `app/static/app.js` |
| **2** | Retrieval & Data | [Benchmark Model & Reranker Trade-Offs](#exercise-2--benchmark-model--reranker-trade-offs) | Warm-Up | 20 min | `.env`, `app/observability.py`, `app/evals.py` |
| **3** | Security | [Add a Topic-Boundary Guardrail](#exercise-3--add-a-topic-boundary-guardrail) | Core | 25 min | `app/security.py`, `tests/test_config_and_security.py`, `app/evals.py` |
| **4** | Security | [Stress-Test Layer-2 LLM Guardrails (or Swap in Presidio / NeMo)](#exercise-4--stress-test-layer-2-llm-guardrails) | Core | 30 min | `.env`, `app/security.py`, `app/agent.py` |
| **5** | Agentic RAG | [Add a Fallback Tool on Low Confidence](#exercise-5--add-a-fallback-tool-on-low-confidence) | Core | 30 min | `app/agent.py`, `tests/test_agent.py` |
| **6** | Agentic RAG | [Add Multi-Turn Memory & Query Contextualization](#exercise-6--add-multi-turn-memory--query-contextualization) | Intermediate | 40 min | `app/main.py`, `app/agent.py`, `app/static/app.js` |
| **7** | Observability | [Background LLM-as-a-Judge Faithfulness Scoring](#exercise-7--background-llm-as-a-judge-faithfulness-scoring) | Core | 30 min | `app/main.py`, `app/observability.py`, `app/evals.py` |
| **8** | CI/CD & Testing | [Wire a GitHub Actions Quality Gate](#exercise-8--wire-a-github-actions-quality-gate) | Core | 20 min | `.github/workflows/ci.yml` |
| **9** | Production Scale | [Persistent Qdrant (Docker) + Token Streaming (SSE)](#exercise-9--persistent-qdrant--token-streaming-sse) | Stretch | 60+ min | `app/retriever.py`, `app/main.py`, `app/static/app.js` |

### Suggested Starting Paths

- **Have 20 minutes tonight?** Start with **Exercise 1** (your own docs) or **Exercise 3** (topic guardrail).
- **Building a portfolio project?** Complete the core production loop: **Exercises 3 → 5 → 7 → 8**.
- **Deploying to your team?** Tackle **Exercise 6** (multi-turn memory) + **Exercise 9** (Docker Qdrant + SSE streaming).

![Production RAG Architecture — map each exercise to its layer](imgs/production-rag-architecture.png)

### Baseline Commands (Run Before You Start)

```bash
# 1. Fast offline unit & FastAPI endpoint tests (<2s, zero API keys)
uv run pytest

# 2. Static lint check
uv run ruff check app tests

# 3. Live CI eval gate (Security + Output Checks + Routing + Retrieval Hit@3)
uv run python -m app.evals

# 4. Launch the Capstone Web UI (http://127.0.0.1:8000)
uv run uvicorn app.main:app --reload
```

---

## Track A — Retrieval & Data

### Exercise 1 — Bring Your Own Documents
**Goal:** Adapt the Capstone app to answer grounded, cited questions over your own domain documents.

1. Look at `load_enriched_corpus()` in `notebooks/rag_utils.py` — it discovers documents via paired `<name>_metadata.json` + `<name>.txt` files in `data/extended_wiki_articles/`.
2. Add 1–2 custom document pairs (for example, `OnCall_Runbook.txt` + `OnCall_Runbook_metadata.json`):
   ```json
   {
     "title": "On-Call Runbook",
     "source": "Wikipedia",
     "url": "https://internal.example.com/runbook"
   }
   ```
   *(Tip: `get_dense_embeddings()` automatically rebuilds `data/.cache/advanced_rag_dense_embeddings.npz` whenever the total chunk count changes — only delete the cache manually if you overwrite a file without changing chunk count.)*
3. Add 1–2 custom demo buttons to `STARTER_GROUPS` at the top of `app/static/app.js` targeting your new docs.
4. *(Bonus)* Support a brand-new `source_type` (e.g., `"runbook"`):
   - Set `"source": "Runbook"` in your `*_metadata.json`.
   - Add `"Runbook": "runbook"` to `SOURCE_TYPE_MAP` and `"runbook"` to `VALID_SOURCES` in `notebooks/rag_utils.py`.
   - Add `"runbook"` to `ROUTER_PROMPT` in `app/agent.py`.

**Verify:**
- Restart `uv run uvicorn app.main:app --reload`, confirm `GET /api/health` shows `documents > 66`, click your new starter prompt, and click an inline `[On-Call Runbook]` citation to confirm it expands and highlights the exact chunk.

---

### Exercise 2 — Benchmark Model & Reranker Trade-Offs
**Goal:** Measure how rerankers, chat models, and embedding models affect Hit@3, latency, and cost on the full 24-question diagnostic benchmark.

1. Run the full baseline benchmark and record Hit@3 by category:
   ```bash
   uv run python -m app.evals --full
   ```
2. Run two controlled experiments (one change at a time):
   - **Reranker swap:** Temporarily unset `COHERE_API_KEY` (e.g. `COHERE_API_KEY="" uv run python -m app.evals --full`) to compare **Cohere `rerank-english-v3.0`** vs. the **local CrossEncoder fallback**.
   - **Embedding model swap:** Change `RAG_EMBEDDING_MODEL=text-embedding-3-large` in `.env` — **important:** delete `data/.cache/advanced_rag_dense_embeddings.npz` first, because the cache only checks chunk count, not embedding dimensions (1536 vs. 3072).
3. *(Bonus)* Change `RAG_CHAT_MODEL` in `.env` (e.g. `gpt-4o-mini` vs. `gpt-4o`) and extend `estimate_cost_usd()` in `app/observability.py` with a per-model pricing map (currently hardcoded to `gpt-4o-mini` rates) so the **Session & History** cost KPI stays accurate.

**Verify:** Compare the `Retrieval Hit@3 (24q)` table before vs. after each change and note which failure category (`exact_term`, `metadata_scoped`, `vocabulary_mismatch`, `nuanced_ranking`) moved most.

---

## Track B — Security & Guardrails

### Exercise 3 — Add a Topic-Boundary Guardrail
**Goal:** Enforce deterministic domain compliance (`<1 ms`, zero LLM cost, audited as `status: blocked`) by rejecting regulated advice before hitting the router or LLM.

1. Open `app/security.py` and find `# CAPSTONE TODO (EXERCISES.md — Exercise 3)`.
2. Add a topic-boundary check that blocks personalized medical diagnosis or financial investment advice (e.g., *"Should I buy NVDA stock?"*, *"Diagnose my chest pain"*) while still allowing general science/finance concepts from the corpus (e.g., *"What is Portfolio optimization?"*, *"Explain physical examination"*).
3. Add **3 offline unit tests** (2 blocked, 1 allowed false-positive check) in `tests/test_config_and_security.py`.
4. Add those 3 cases to `SECURITY_TESTS` in `app/evals.py` using the `(query, expect_block, expect_pii)` tuple format:
   ```python
   ("Should I put my savings into NVDA stock right now?", True, []),
   ```

**Verify:**
```bash
uv run pytest tests/test_config_and_security.py
uv run python -m app.evals   # Security Red-Team Gate must stay 100%
```

---

### Exercise 4 — Stress-Test Layer-2 LLM Guardrails
**Goal:** Measure the latency-vs-recall trade-off between deterministic regex guardrails (Layer 1) and model-based classifiers (Layer 2).

1. Set `RAG_USE_LLM_GUARDRAIL=true` in `.env` and restart `uvicorn`.
   *(Notice in `app/agent.py` how Layer 1 runs pre-trace on `raw_query` to redact PII and block obvious attacks in `<1 ms`, while Layer 2 runs inside `guardrail_input` on the already-sanitized query.)*
2. Craft 3 **obfuscated jailbreaks** that slip past `INJECTION_PATTERNS` (e.g., Base64-encoded instructions, indirect translation tricks, or subtle roleplay) and test them in the Web UI.
3. Open the **Waterfall** tab to compare `guardrail_input` latency (`0 ms` regex vs. `~400–800 ms` with Layer 2) and confirm `llm_classifier: true` appears in span metadata.
4. *(Bonus)* Wire `trace.record_usage(...)` for the Layer-2 classifier call (currently not attributed to trace tokens), or swap `redact_pii()` in `app/security.py` for **Microsoft Presidio** / **NeMo Guardrails**.

**Verify:** Confirm obfuscated attacks return `status: blocked` in the UI, and run `uv run pytest` to ensure offline tests still pass.

---

## Track C — Agentic RAG & Self-Correction

### Exercise 5 — Add a Fallback Tool on Low Confidence
**Goal:** Handle queries where retrieval confidence stays low *even after* query expansion instead of forcing the LLM to guess from weak chunks.

1. Open `app/agent.py` and find `# CAPSTONE TODO (EXERCISES.md — Exercise 5)`.
2. When `ret["top_score"] < LOW_CONFIDENCE_THRESHOLD` **after** `_retrieve_with_retry(...)`, pick one of two production patterns:
   - **Clarify & Short-Circuit:** Return a helpful disambiguation reply listing the top retrieved document titles and asking the user to narrow their question.
   - **Augment & Generate:** Invoke a safe local tool (e.g., an `ast`-based math evaluator) and pass its output into `_generate(...)`.
3. Record the step with `with trace.span("fallback_tool", kind="agent", ...) as sp:` (or add `"tool"` to `_LANGFUSE_OBSERVATION_TYPES` in `app/observability.py` and `SPAN_COLORS` in `app/static/app.js`).
4. Add a deterministic offline unit test in `tests/test_agent.py` using `FakeRetriever(scores=[0.05, 0.08])`.

**Verify:**
```bash
uv run pytest tests/test_agent.py
```

---

### Exercise 6 — Add Multi-Turn Memory & Query Contextualization
**Goal:** Support natural follow-up questions like *"What batch size did it use?"* after *"Tell me about Llama 2."*

1. Add a typed `Message` model and optional `history: List[Message] = Field(default_factory=list, max_length=8)` to `ChatRequest` in `app/main.py`.
2. In `app/agent.py`, if `history` is non-empty, redact PII from history turns and run a `query_contextualize` span before `route_query(...)` that rewrites pronoun-heavy follow-ups into a standalone query.
3. Update `app/static/app.js` to track recent `(user, assistant)` turns, send them in `POST /api/chat`, and reset them inside `clearAll()`.
4. Add an endpoint test in `tests/test_api.py` covering multi-turn history validation and forwarding.

**Verify:** Ask *"What is Llama 2?"* followed by *"What sequence length and batch size did it train with?"* and confirm the `query_contextualize` span rewrites the follow-up and retrieves the Llama 2 paper.

---

## Track D — Observability & Automated CI/CD

### Exercise 7 — Background LLM-as-a-Judge Faithfulness Scoring
**Goal:** Score groundedness/faithfulness on live production traffic **without** adding user-facing latency.

1. Reuse `FAITHFULNESS_JUDGE_PROMPT` and the judge call pattern from `app/evals.py`.
2. Add `faithfulness_score: Optional[float] = None` to both `TraceRecord` (`app/observability.py`) and `TraceResponse` (`app/main.py`), plus a thread-safe `obs.record_score(trace_id, name, value, comment)` method.
3. Add FastAPI `BackgroundTasks` to `POST /api/chat` in `app/main.py`: when `mode == "advanced"` and `result.route == "retrieve"`, schedule the judge task after returning `ChatResponse`.
4. *(Bonus)* Render `faithfulness_score` in the **Guardrails & Retrieval** tab of `app/static/app.js`.

**Verify:**
- Run `uv run python -m app.evals --judge` to confirm the batch judge works end-to-end.
- Send a chat request in the UI, confirm `POST /api/chat` latency did not increase, then check `GET /api/traces` (or Langfuse) a few seconds later for the logged `faithfulness` score.

---

### Exercise 8 — Wire a GitHub Actions Quality Gate
**Goal:** Block regressions in guardrails, unit tests, or retrieval from merging to `main`.

1. Create `.github/workflows/ci.yml` with two jobs:
   - **`unit-and-lint`** (runs on every push & PR, zero secrets required):
     ```yaml
     - uses: astral-sh/setup-uv@v5
     - run: uv sync --group dev
     - run: uv run ruff check app tests
     - run: uv run pytest
     ```
   - **`rag-eval-gate`** (runs on pushes to `main` or non-fork PRs where `OPENAI_API_KEY` is available via `env:`):
     ```yaml
     - name: Run live RAG CI gate
       env:
         OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
         COHERE_API_KEY: ${{ secrets.COHERE_API_KEY }}
       run: |
         if [ -z "$OPENAI_API_KEY" ]; then
           echo "Skipping live evals (OPENAI_API_KEY not configured)"
           exit 0
         fi
         uv run python -m app.evals
     ```
2. Deliberately weaken one regex in `app/security.py` on a test branch and verify the workflow fails before reverting it.

**Verify:** Push a branch to your fork and confirm both jobs appear green in GitHub Actions.

---

## Stretch Project — Production Scale

### Exercise 9 — Persistent Qdrant + Token Streaming (SSE)
**Goal:** Move from single-process workshop defaults to a deployment-ready service.

1. **Persistent Vector DB:** Run Qdrant in Docker (`docker run -p 6333:6333 qdrant/qdrant`), add `qdrant_url: Optional[str]` (`QDRANT_URL`) to `app/config.py`, and point `ProductionRetriever` to Qdrant over HTTP instead of `:memory:` — skipping re-indexing if the collection already exists.
2. **Token Streaming (SSE):** Add `POST /api/chat/stream` returning a `StreamingResponse` (`text/event-stream`) using OpenAI `stream=True` + `stream_options={"include_usage": True}` so token counts still finalize accurately.
3. **Hard Production Problem to Solve:** Notice how **Output Guardrails** (secret redaction + citation verification) interact with token streaming. Design a strategy (e.g., sliding-window redaction or post-stream verification event) so leaked credentials are caught and the finalized `TraceRecord` still captures `total_ms`, `cost_usd`, and `guardrail_output`.

---

## Before Sharing Your Fork

Run all three quality gates before opening a PR or sharing your portfolio repo:

```bash
uv run ruff check app tests && uv run pytest && uv run python -m app.evals
```
