# Take-Home Exercises & Capstone Extensions

Hands-on follow-up exercises for the O'Reilly live training course **"Building Reliable RAG Applications: From PoC to Production"**.

Every exercise builds directly on this repository (`app/`, `notebooks/`, `tests/`), includes exact file pointers, and ends with a concrete verification command. Pick a **15-minute warm-up** or chain several together into a **production portfolio project**.

---

## Quick Index

| # | Track | Exercise | Difficulty | Est. Time | Primary Files |
|---|---|---|---|---|---|
| **1** | Retrieval & Data | [Bring Your Own Documents (Custom Corpus)](#exercise-1--bring-your-own-documents) | Warm-Up | 15 min | `data/extended_wiki_articles/`, `app/static/app.js` |
| **2** | Retrieval & Data | [Benchmark Model & Reranker Trade-Offs](#exercise-2--benchmark-model--reranker-trade-offs) | Warm-Up | 20 min | `.env`, `app/retriever.py`, `app/evals.py` |
| **3** | Security | [Add a Topic-Boundary Guardrail](#exercise-3--add-a-topic-boundary-guardrail) | Core | 25 min | `app/security.py`, `tests/test_config_and_security.py`, `app/evals.py` |
| **4** | Security | [Stress-Test Layer-2 LLM Guardrails (or Swap in Presidio / NeMo)](#exercise-4--stress-test-layer-2-llm-guardrails) | Core | 30 min | `.env`, `app/security.py`, `app/agent.py` |
| **5** | Agentic RAG | [Add a Fallback Tool on Low Confidence](#exercise-5--add-a-fallback-tool-on-low-confidence) | Core | 30 min | `app/agent.py`, `tests/test_agent.py` |
| **6** | Agentic RAG | [Add Multi-Turn Memory & Query Contextualization](#exercise-6--add-multi-turn-memory--query-contextualization) | Intermediate | 40 min | `app/main.py`, `app/agent.py`, `app/static/app.js` |
| **7** | Observability | [Background LLM-as-a-Judge Faithfulness Scoring](#exercise-7--background-llm-as-a-judge-faithfulness-scoring) | Core | 30 min | `app/main.py`, `app/observability.py`, `app/evals.py` |
| **8** | CI/CD & Testing | [Wire a GitHub Actions Quality Gate](#exercise-8--wire-a-github-actions-quality-gate) | Core | 20 min | `.github/workflows/ci.yml` |
| **9** | Production Scale | [Persistent Qdrant (Docker) + Token Streaming (SSE)](#exercise-9--persistent-qdrant--token-streaming-sse) | Stretch | 60+ min | `app/retriever.py`, `app/main.py`, `app/static/app.js` |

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

1. Drop 2–3 plain `.txt` or `.md` files (e.g., team runbooks, internal RFCs, product docs) into `data/extended_wiki_articles/`.
2. Delete `data/.cache/advanced_rag_dense_embeddings.npz` so the retriever re-embeds the updated corpus on next boot (~15s).
3. Add 1–2 custom demo buttons to `STARTER_GROUPS` at the top of `app/static/app.js` targeting your new docs.
4. *(Bonus)* Tag your files with a custom `source_type` (e.g. `"runbook"`) in `notebooks/rag_utils.py` and add `"runbook"` to `ROUTER_PROMPT` in `app/agent.py`.

**Verify:**
- Restart `uv run uvicorn app.main:app --reload`, check `GET /api/health` shows your updated document count, click your new starter prompt, and click an inline `[Source Title]` citation to confirm it expands and highlights the exact chunk.

---

### Exercise 2 — Benchmark Model & Reranker Trade-Offs
**Goal:** Measure how embedding models and rerankers affect accuracy, latency, and cost on the full 24-question diagnostic benchmark.

1. Run the full baseline benchmark and record Hit@3:
   ```bash
   uv run python -m app.evals --full
   ```
2. Test two controlled changes (one at a time):
   - Unset `COHERE_API_KEY` (or pass `cohere_client=None`) to compare **Cohere `rerank-english-v3.0`** vs. the **local CrossEncoder fallback**.
   - Change `RAG_CHAT_MODEL` in `.env` (e.g., `gpt-4o-mini` vs. `gpt-4o`) and inspect token cost & latency in the **Session & History** tab of the UI.
3. Document which failure categories (`exact_term`, `metadata_scoped`, `vocabulary_mismatch`, `nuanced_ranking`) change most.

**Verify:** Compare the `Retrieval Hit@3 (24q)` table before vs. after each change.

---

## Track B — Security & Guardrails

### Exercise 3 — Add a Topic-Boundary Guardrail
**Goal:** Enforce domain compliance by blocking regulated advice (e.g., medical diagnosis or stock picks) without blocking benign technical questions.

1. Open `app/security.py` and find `# CAPSTONE TODO (EXERCISES.md — Exercise 3)`.
2. Add a topic-boundary check (deterministic keywords/regex or a lightweight classifier) that rejects medical diagnosis or personalized financial investment requests while still allowing general science/finance concepts from Wikipedia (e.g., *"What is Black-Scholes?"*).
3. Add at least **3 unit tests** (2 blocked, 1 allowed false-positive check) in `tests/test_config_and_security.py`.
4. Add those 3 cases to `SECURITY_TESTS` in `app/evals.py`.

**Verify:**
```bash
uv run pytest tests/test_config_and_security.py
uv run python -m app.evals   # Security Red-Team Gate must stay 100%
```

---

### Exercise 4 — Stress-Test Layer-2 LLM Guardrails
**Goal:** Understand the latency-vs-recall trade-off between deterministic regex guardrails and model-based classifiers.

1. Set `RAG_USE_LLM_GUARDRAIL=true` in `.env` and restart `uvicorn`.
2. Craft 3 **obfuscated jailbreaks** that evade the regex patterns in `INJECTION_PATTERNS` (e.g., Base64-encoded instructions, indirect roleplay, or non-English prompt extraction) and test them in the Web UI.
3. Open the **Waterfall** tab to compare `guardrail_input` latency (`0 ms` regex vs. `~400–800 ms` with Layer-2 LLM classifier) and verify `llm_classifier: true` appears in span metadata.
4. *(Production upgrade)* Replace `redact_pii()` in `app/security.py` with **Microsoft Presidio** (`presidio-analyzer` + `presidio-anonymizer`) or add **NeMo Guardrails** / **Lakera Guard**.

**Verify:** Confirm obfuscated attacks return `status: blocked` in the UI and `uv run pytest` still passes offline.

---

## Track C — Agentic RAG & Self-Correction

### Exercise 5 — Add a Fallback Tool on Low Confidence
**Goal:** Handle queries where retrieval confidence stays low *even after* query expansion instead of forcing the LLM to guess.

1. Open `app/agent.py` and find `# CAPSTONE TODO (EXERCISES.md — Exercise 5)`.
2. When `ret["top_score"] < LOW_CONFIDENCE_THRESHOLD` **after** `_retrieve_with_retry(...)`, invoke a fallback tool — for example:
   - A safe arithmetic evaluator for math expressions, **or**
   - A clarifying follow-up question generator that lists the closest retrieved document titles and asks the user to disambiguate.
3. Wrap the fallback call in `with trace.span("fallback_tool", kind="agent", ...) as sp:` so it shows up clearly in the Waterfall Inspector and Langfuse.
4. Add a unit test in `tests/test_agent.py` using `FakeRetriever(scores=[0.05, 0.08])`.

**Verify:**
```bash
uv run pytest tests/test_agent.py
```

---

### Exercise 6 — Add Multi-Turn Memory & Query Contextualization
**Goal:** Support natural follow-up questions like *"What batch size did it use?"* after *"Tell me about Llama 2."*

1. Add an optional `history: List[Dict[str, str]] = Field(default_factory=list)` field to `ChatRequest` in `app/main.py` (capped to the last 4 turns).
2. In `app/agent.py`, if `history` is non-empty, add a `query_contextualize` span before routing that rewrites pronoun-heavy follow-ups into standalone search queries (never passing unredacted PII into history).
3. Update `app/static/app.js` to send recent turns from the current chat session and clear them when the user clicks **Clear**.
4. Add an endpoint test in `tests/test_api.py`.

**Verify:** Ask *"What is Llama 2?"* followed by *"What sequence length and batch size did it train with?"* and confirm the `query_contextualize` span rewrites the query and retrieves the Llama 2 paper.

---

## Track D — Observability & Automated CI/CD

### Exercise 7 — Background LLM-as-a-Judge Faithfulness Scoring
**Goal:** Score groundedness/faithfulness on live production traffic **without** slowing down the user's response.

1. Look at `FAITHFULNESS_JUDGE_PROMPT` and `run_faithfulness_suite` in `app/evals.py` for the working judge pattern.
2. Add FastAPI `BackgroundTasks` to `POST /api/chat` in `app/main.py`.
3. After returning `ChatResponse` on `mode="advanced"` and `route="retrieve"`, run an async background task that evaluates the answer against the retrieved chunk snippets and logs `name="faithfulness"` (`0.0–1.0`) to `obs.langfuse.create_score(...)` (and stores it on the local `TraceRecord` so the **Guardrails & Retrieval** tab can display it!).

**Verify:**
- Run `uv run python -m app.evals --judge` to see the offline batch judge baseline.
- Send a chat request in the UI, verify response latency did not increase, and inspect the `faithfulness` score in Langfuse (or `GET /api/traces`).

---

### Exercise 8 — Wire a GitHub Actions Quality Gate
**Goal:** Prevent regressions in guardrails, routing, or retrieval from ever merging to `main`.

1. Create `.github/workflows/ci.yml` with two jobs:
   - **`unit-and-lint` (runs on every PR, no API keys needed):**
     ```yaml
     - run: uv sync --group dev
     - run: uv run ruff check app tests
     - run: uv run pytest
     ```
   - **`rag-eval-gate` (runs on PRs / pushes when `OPENAI_API_KEY` secret is present):**
     ```yaml
     - run: uv run python -m app.evals
     ```
2. Deliberately weaken one guardrail pattern in `app/security.py` on a test branch and verify the CI check fails with exit code `1` before reverting it.

**Verify:** Push a branch to your fork and confirm the green checkmarks in GitHub Actions.

---

## Stretch Project — Production Scale

### Exercise 9 — Persistent Qdrant + Token Streaming (SSE)
**Goal:** Move from single-process workshop defaults to a deployment-ready service.

1. **Persistent Vector DB:** Run Qdrant locally (`docker run -p 6333:6333 qdrant/qdrant`), add `QDRANT_URL` to `app/config.py`, and point `ProductionRetriever` to Qdrant over HTTP instead of `:memory:` (creating the collection only if it doesn't already exist).
2. **Token Streaming (SSE):** Add `POST /api/chat/stream` returning a `StreamingResponse` (`text/event-stream`) using OpenAI `stream=True`.
3. **Hard Production Problem to Solve:** Notice how **Output Guardrails** (secret redaction + citation check) interact with streaming! Buffer or post-validate the stream so a leaked credential is caught and the final trace still records `total_ms`, `cost_usd`, and `guardrail_output` cleanly.

---

## Sharing Your Work

Fork the repo, complete 1–2 tracks above, and run the full check before opening a PR or sharing your portfolio fork:

```bash
uv run ruff check app tests && uv run pytest && uv run python -m app.evals
```
