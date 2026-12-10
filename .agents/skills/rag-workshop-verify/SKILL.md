---
name: rag-workshop-verify
description: >-
  Run end-to-end verification for the RAG workshop notebooks and Production FastAPI Capstone app.
  Use after editing any notebook in notebooks/, rag_utils.py, or any module in app/ to verify
  zero notebook errors/warnings, 100% CI eval gates, and live FastAPI endpoint behavior.
---

# RAG Workshop Verification Runbook

Follow these steps after modifying notebooks or `app/` code.

## 1. Verify Notebooks (0 Errors, 0 Stderr Warnings)

Execute modified notebooks headlessly (requires network for OpenAI/Cohere APIs) and inspect both cell errors and `stderr` outputs:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01-naive-rag.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02-naive-rag-challenges.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/03-advanced-rag.ipynb
```

Confirm 0 error outputs and 0 `stderr` warning streams across all cells:

```bash
uv run python -c "
import json, glob
for path in sorted(glob.glob('notebooks/0*.ipynb')):
    nb = json.load(open(path))
    errs = [o for c in nb['cells'] for o in c.get('outputs', []) if o.get('output_type') == 'error']
    warns = [o for c in nb['cells'] for o in c.get('outputs', []) if o.get('name') == 'stderr']
    print(f'{path}: errors={len(errs)}, stderr={len(warns)}')
    assert not errs and not warns
"
```

## 2. Verify Production Capstone CI Quality Gate

```bash
uv run python -m app.evals
```

Expected: `OVERALL CI GATE: PASSED` (Security Red-Team 6/6, Agent Routing 4/4, Retrieval Hit@3 8/8).

## 3. Verify FastAPI Endpoints End-to-End

Smoke-test `/`, `/api/health`, `/api/chat` (`naive` vs `advanced`, prompt injection block with `spans == ['guardrail_input']`, PII redaction before tracing, out-of-scope routing, self-correcting retry on colloquial `qe02`), `/api/traces`, and `/api/feedback` via `fastapi.testclient.TestClient(app)`. Confirm `trace.total_ms` and `trace.spans` are populated on every route including blocked requests.
