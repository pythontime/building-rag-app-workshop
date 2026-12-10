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

### 3. Run Unit Tests, Linter & Automated CI Eval Gate

```bash
# Fast offline unit & FastAPI endpoint tests (<2s, zero API keys required)
uv run pytest

# Static lint & import hygiene check
uv run ruff check app tests

# Fast live CI eval gate (~10s: input & output guardrails + routing + 8 retrieval queries)
uv run python -m app.evals

# Full 24-question retrieval + security + routing benchmark
uv run python -m app.evals --full

# Include LLM-as-a-Judge faithfulness check (also logs scores to Langfuse)
uv run python -m app.evals --judge
```

### 4. Codebase Map (Where to Hack & Extend)

| File | Responsibility |
|---|---|
| `app/main.py` | FastAPI endpoints, typed `AppState` lifespan, `Depends(get_app_state)`, `/static` mount |
| `app/agent.py` | Prompt constants, single-hop `agent_router`, Naive vs. Production pipelines, self-correcting retry |
| `app/retriever.py` | In-memory Qdrant index (dense + BM25 RRF), metadata filters, query expansion, Cohere rerank |
| `app/security.py` | Pre-trace PII redaction, prompt-injection guardrails, output secret & citation checks |
| `app/observability.py` | Parent-child local span waterfall, `maybe_span` helper, Langfuse v5 tracing & scoring |
| `app/evals.py` | Automated CI gates (Input Security, Output Guardrails, Routing, Hit@3, optional `--judge`) |
| `app/static/index.html` | Semantic 2-column layout (Chat + Observability Inspector) |
| `app/static/styles.css` | Design tokens, WCAG AA contrast, waterfall & tree-indent styles |
| `app/static/app.js` | Data-driven `STARTER_GROUPS`, delegated event handlers, 3-tab inspector & PoC comparison |
| `tests/` | Fast offline `pytest` unit & FastAPI endpoint suite (zero API keys required) |

### 5. Production Guardrail Libraries (Drop-In Replacements)

This Capstone keeps guardrails zero-dependency and readable (`app/security.py`) so attendees can inspect every line during live training. In production, swap the two tiers for dedicated libraries as traffic and compliance grow:

| Layer in `app/security.py` | Workshop Implementation | Production Library Options |
|---|---|---|
| **PII Redaction (Pre-Trace)** | Fast deterministic regex (`redact_pii`) | Microsoft Presidio, AWS Comprehend PII, Private AI |
| **Prompt Injection & Jailbreak** | Fast regex + optional LLM classifier (`use_llm_classifier=True`) | NVIDIA **NeMo Guardrails**, **Guardrails AI**, Lakera Guard, Llama Guard 3 |
| **Output Secret & Grounding Check** | Secret pattern redaction + inline citation check | NeMo Output Rails, Patronus Lynx / LLM-as-a-Judge faithfulness |

---

## Take-Home Capstone Exercises

See **[`EXERCISES.md`](../EXERCISES.md)** for the full 9-exercise guide (covering custom documents, model/reranker benchmarking, topic-boundary & Layer-2 LLM guardrails, low-confidence fallback tools, multi-turn memory, background faithfulness scoring, GitHub Actions CI, and streaming + Docker Qdrant).

Quick links to the in-code `# CAPSTONE TODO` markers:
- **Security (`app/security.py`)** — `# CAPSTONE TODO (EXERCISES.md — Exercise 3)`: Add a topic-boundary guardrail + unit/eval tests.
- **Agentic RAG (`app/agent.py`)** — `# CAPSTONE TODO (EXERCISES.md — Exercise 5)`: Add a fallback tool when rerank confidence stays low after retry.
