"""Offline unit tests for ObservabilityManager, nested spans, eviction, and errors."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.config import Settings
from app.observability import ObservabilityManager, estimate_cost_usd, maybe_span


def _local_obs(max_traces: int = 10) -> ObservabilityManager:
    settings = Settings(langfuse_public_key="", langfuse_secret_key="")
    return ObservabilityManager(settings, max_traces=max_traces)


def test_trace_records_nested_spans_and_token_cost():
    obs = _local_obs()

    with obs.start_trace("what is attention?", mode="advanced") as trace:
        with trace.span("outer_agent", kind="agent") as outer:
            outer.metadata = {"step": 1}
            with trace.span("inner_retriever", kind="retriever") as inner:
                inner.metadata = {"hits": 3}
        trace.record_usage(SimpleNamespace(prompt_tokens=1000, completion_tokens=500))

    traces = obs.list_traces()
    assert len(traces) == 1
    rec = traces[0]
    assert rec["status"] == "ok"
    assert rec["prompt_tokens"] == 1000
    assert rec["completion_tokens"] == 500
    assert rec["cost_usd"] == estimate_cost_usd(1000, 500)
    assert [s["name"] for s in rec["spans"]] == ["outer_agent", "inner_retriever"]
    assert rec["spans"][0]["depth"] == 0
    assert rec["spans"][0]["parent"] is None
    assert rec["spans"][1]["depth"] == 1
    assert rec["spans"][1]["parent"] == "outer_agent"


def test_trace_marks_error_status_on_unhandled_exception():
    obs = _local_obs()

    with pytest.raises(RuntimeError, match="boom"):
        with obs.start_trace("failing query", mode="advanced") as trace:
            with trace.span("llm_generate", kind="generation"):
                raise RuntimeError("boom")

    traces = obs.list_traces()
    assert len(traces) == 1
    assert traces[0]["status"] == "error"
    assert traces[0]["spans"][0]["status"] == "error"
    assert traces[0]["spans"][0]["metadata"]["error"] == "boom"


def test_observability_evicts_oldest_traces_without_leaking_ids():
    obs = _local_obs(max_traces=3)
    ids = []
    for idx in range(5):
        with obs.start_trace(f"q{idx}", mode="advanced") as tr:
            ids.append(tr.record.trace_id)

    listed = obs.list_traces(limit=10)
    assert len(listed) == 3
    assert [t["query"] for t in listed] == ["q4", "q3", "q2"]

    # Evicted trace IDs must not remain in internal lookup map
    assert obs.record_feedback(ids[0], 1.0) is False
    assert obs.record_feedback(ids[1], 1.0) is False
    assert obs.record_feedback(ids[4], 1.0) is True
    assert obs.list_traces()[0]["feedback_score"] == 1.0

    cleared = obs.clear_traces()
    assert cleared == 3
    assert obs.list_traces() == []


def test_maybe_span_is_noop_when_trace_is_none():
    with maybe_span(None, "qdrant_dense_search", kind="retriever") as sp:
        sp.metadata = {"returned": 2}
    assert sp.name == "qdrant_dense_search"
    assert sp.metadata == {"returned": 2}
