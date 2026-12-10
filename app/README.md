# Production RAG Capstone App (`app/`)

This FastAPI application takes the Advanced RAG pipeline from **`notebooks/03-advanced-rag.ipynb`** and wraps it with the four production pillars covered in the second half of the workshop:

1. **Security & Guardrails (`app/security.py`)** — Pre-LLM PII redaction (emails, API keys, SSNs, phone numbers), prompt-injection / jailbreak blocking, and output secret-leak + citation checks.
2. **Agentic Routing & Self-Correction (`app/agent.py`)** — Routes greetings and out-of-scope queries away from Qdrant to save latency/cost, and automatically retries with Query Expansion when initial rerank confidence is low.
3. **Observability (`app/observability.py`)** — Native **Langfuse v5** traces (`as_type="guardrail"`, `"agent"`, `"retriever"`, `"generation"`) with token & cost tracking + user feedback scores, plus a built-in local **Span Waterfall Inspector** in the UI when Langfuse keys aren't configured.
4. **Automated CI Evals (`app/evals.py`)** — Single-command quality gate testing Security Red-Team block rate, Agent Routing accuracy, and Retrieval Hit@3.

---

## Quick Start

### 1. Start the Production Server

```bash
uv run uvicorn app.main:app --reload
```

Then open:
- **Chat + Live Trace Inspector UI:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Interactive OpenAPI / Swagger Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 2. Enable Real Langfuse Traces (Optional)

Sign up for a free account at [cloud.langfuse.com](https://cloud.langfuse.com/) (or run Langfuse locally with Docker) and add these to `.env`:

```bash
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```

Restart `uvicorn` — every chat request now logs nested spans to Langfuse and displays an **"Open in Langfuse ↗"** link in the UI's Trace Inspector.

### 3. Run the Automated CI Eval Gate

```bash
# Fast CI check (~10s: 6 security tests + 4 routing tests + 8 retrieval queries)
uv run python -m app.evals

# Full 24-question retrieval + security + routing benchmark
uv run python -m app.evals --full
```

---

## Take-Home Capstone Exercises

Pick any of these four exercises to extend the app on your own after the workshop:

### Exercise 1 — Security: Add a Topic-Boundary Guardrail
- Open `app/security.py` and locate `# CAPSTONE TODO (Exercise 1)`.
- Add a topic guardrail that blocks medical diagnosis or financial investment advice while still allowing general science/finance definitions from Wikipedia.
- Add 3 new adversarial test cases to `SECURITY_TESTS` in `app/evals.py` and verify `uv run python -m app.evals` passes at **100%**.

### Exercise 2 — Agentic RAG: Add a Fallback Tool on Low Confidence
- Open `app/agent.py` and locate `# CAPSTONE TODO (Exercise 2)`.
- When `ret["top_score"]` remains below `LOW_CONFIDENCE_THRESHOLD` *even after* the self-correcting retry, invoke a fallback tool (e.g., a safe Python calculator or a clarifying follow-up question) and record it as a `tool` span in `trace.span(...)`.

### Exercise 3 — Observability: LLM-as-a-Judge Faithfulness Score in Langfuse
- Open `app/observability.py` and `app/agent.py`.
- After generation, run an async background check with `gpt-4o-mini` scoring whether every claim in the answer is supported by the retrieved chunks (`0.0–1.0`), and log it to Langfuse via `langfuse.create_score(trace_id=..., name="faithfulness", value=...)`.

### Exercise 4 — CI/CD Quality Gate
- Create `.github/workflows/rag-evals.yml` that runs `uv run python -m app.evals` on every pull request and fails the build if Security Block Rate < 100% or Retrieval Hit@3 < 85%.
