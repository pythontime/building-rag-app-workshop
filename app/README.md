# Production RAG Capstone App (`app/`)

Wraps the Advanced RAG retriever from `notebooks/03-advanced-rag.ipynb` in a production FastAPI service: **Input/Output Guardrails**, **Single-Hop Agentic Routing & Retry**, **Langfuse v5 + Local Span Waterfall**, and **Automated CI Evals**.

![Production RAG Architecture](../imgs/production-rag-architecture.png)

---

## Quick Start

```bash
uv run uvicorn app.main:app --reload
```

- **Web UI (Chat + Live Trace Inspector):** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **OpenAPI / Swagger Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

![Production RAG Assistant UI](../imgs/capstone-ui.png)

### Optional: Real Langfuse v5 Traces

Add to `.env` and restart `uvicorn` (omit to use the built-in local Span Waterfall):

```bash
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```

### Tests, Linting & CI Eval Gates

```bash
uv run pytest                     # Offline unit & FastAPI tests (<2s, zero API keys)
uv run ruff check app tests       # Lint & import hygiene
uv run python -m app.evals        # Fast live CI gate (Security + Output + Routing + 8q Hit@3)
uv run python -m app.evals --full # Full 24-question retrieval benchmark
uv run python -m app.evals --judge # Add LLM-as-a-Judge faithfulness scoring
```

---

## Codebase Map

| File | Responsibility |
|---|---|
| `app/main.py` | FastAPI endpoints, typed OpenAPI schemas, `AppState` DI, `/static` mount |
| `app/agent.py` | Prompt constants, single-hop `route_query`, Naive vs. Production flows, retry loop |
| `app/retriever.py` | In-memory Qdrant (Dense + BM25 RRF), metadata filters, expansion, Cohere rerank |
| `app/security.py` | Pre-trace PII redaction, injection guardrails, output secret & citation checks |
| `app/observability.py` | Thread-safe bounded trace store, nested spans, Langfuse v5 export & feedback |
| `app/config.py` | Dynamic `Settings` loaded from `.env` (including `RAG_USE_LLM_GUARDRAIL`) |
| `app/evals.py` | Automated CI quality gates (Input/Output Security, Routing, Hit@3, `--judge`) |
| `app/static/` | Modular Web UI (`index.html`, `styles.css`, data-driven `STARTER_GROUPS` in `app.js`) |
| `tests/` | Offline `pytest` unit & `TestClient` suite |

---

## Production Guardrail Drop-In Replacements

`app/security.py` stays zero-dependency so every rule is readable during training. Swap layers as traffic and compliance scale:

| Layer in `app/security.py` | Workshop Implementation | Production Library Options |
|---|---|---|
| **PII Redaction (Pre-Trace)** | Compiled regex (`redact_pii`) | Microsoft Presidio, AWS Comprehend PII, Private AI |
| **Prompt Injection & Jailbreak** | Fast regex + opt-in LLM classifier (`RAG_USE_LLM_GUARDRAIL=true`) | NVIDIA **NeMo Guardrails**, **Guardrails AI**, Lakera Guard, Llama Guard 3 |
| **Output Secret & Grounding Check** | Credential redaction + inline citation check | NeMo Output Rails, Patronus Lynx / LLM-as-a-Judge |

---

## Take-Home Exercises

See **[`EXERCISES.md`](../EXERCISES.md)** for all 9 guided exercises, including the two in-code markers:
- `app/security.py` — `# CAPSTONE TODO (EXERCISES.md — Exercise 3)` (Topic-boundary guardrail)
- `app/agent.py` — `# CAPSTONE TODO (EXERCISES.md — Exercise 5)` (Low-confidence fallback tool)
