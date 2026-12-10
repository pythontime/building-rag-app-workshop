"""
Dual-mode Observability & Tracing:
  1. Real Langfuse v5 SDK (when LANGFUSE_PUBLIC_KEY & LANGFUSE_SECRET_KEY are configured)
  2. Built-in local Span Waterfall collector (always active so the Web UI works with zero setup)
"""

from __future__ import annotations

import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Deque, Dict, Iterator, List, Optional

from app.config import Settings

# Approximate gpt-4o-mini pricing ($ per 1M tokens) for live cost telemetry
_COST_PER_1M_IN = 0.15
_COST_PER_1M_OUT = 0.60


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    return round(
        (prompt_tokens / 1_000_000) * _COST_PER_1M_IN
        + (completion_tokens / 1_000_000) * _COST_PER_1M_OUT,
        6,
    )


@dataclass
class SpanRecord:
    name: str
    kind: str  # guardrail | agent | retriever | generation | span
    start_ms: float
    duration_ms: float = 0.0
    status: str = "ok"  # ok | blocked | warn | error
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TraceRecord:
    trace_id: str
    timestamp: str
    query: str
    mode: str
    status: str = "ok"  # ok | blocked | error
    route: str = "retrieve"
    total_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    langfuse_url: Optional[str] = None
    feedback_score: Optional[float] = None
    spans: List[SpanRecord] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ActiveTrace:
    """Context handle for recording nested spans inside one request."""

    def __init__(self, record: TraceRecord, t0: float, langfuse_client: Any = None):
        self.record = record
        self._t0 = t0
        self._lf = langfuse_client
        self._output: Optional[Dict[str, Any]] = None

    def set_output(self, output: Dict[str, Any]) -> None:
        """Attach final response payload so Langfuse root trace displays Output cleanly."""
        self._output = output

    @contextmanager
    def span(
        self,
        name: str,
        kind: str = "span",
        input_data: Any = None,
        model: Optional[str] = None,
    ) -> Iterator[SpanRecord]:
        start_ms = round((time.perf_counter() - self._t0) * 1000, 1)
        rec = SpanRecord(name=name, kind=kind, start_ms=start_ms)
        self.record.spans.append(rec)

        lf_ctx = None
        lf_obs = None
        if self._lf is not None:
            try:
                as_type = kind if kind in {"guardrail", "agent", "retriever", "generation", "evaluator", "span"} else "span"
                kwargs: Dict[str, Any] = {"name": name, "as_type": as_type, "input": input_data}
                if model and as_type == "generation":
                    kwargs["model"] = model
                lf_ctx = self._lf.start_as_current_observation(**kwargs)
                lf_obs = lf_ctx.__enter__()
            except Exception:
                lf_ctx, lf_obs = None, None

        t_span = time.perf_counter()
        try:
            yield rec
        except Exception as exc:
            rec.status = "error"
            rec.metadata["error"] = str(exc)
            raise
        finally:
            rec.duration_ms = round((time.perf_counter() - t_span) * 1000, 1)
            if lf_ctx is not None:
                try:
                    if lf_obs is not None:
                        update_kwargs: Dict[str, Any] = {"output": rec.metadata}
                        if rec.status in {"blocked", "warn"}:
                            update_kwargs["level"] = "WARNING"
                        elif rec.status == "error":
                            update_kwargs["level"] = "ERROR"
                        if kind == "generation" and "usage" in rec.metadata:
                            update_kwargs["usage_details"] = rec.metadata["usage"]
                        lf_obs.update(**update_kwargs)
                    lf_ctx.__exit__(None, None, None)
                except Exception:
                    pass


class ObservabilityManager:
    """Manages Langfuse v5 export + an in-memory ring buffer for the live Trace Inspector."""

    def __init__(self, settings: Settings, max_traces: int = 100):
        self._traces: Deque[TraceRecord] = deque(maxlen=max_traces)
        self._by_id: Dict[str, TraceRecord] = {}
        self.langfuse = None
        self.langfuse_connected = False

        if settings.langfuse_enabled:
            try:
                from langfuse import Langfuse

                lf = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
                if lf.auth_check():
                    self.langfuse = lf
                    self.langfuse_connected = True
                    print(f"Langfuse connected ({settings.langfuse_host})")
                else:
                    print("Langfuse auth_check failed — using built-in local Trace Waterfall.")
            except Exception as exc:
                print(f"Langfuse unavailable ({type(exc).__name__}) — using built-in local Trace Waterfall.")
        else:
            print("Langfuse keys not set — using built-in local Trace Waterfall (set LANGFUSE_* in .env to enable).")

    @contextmanager
    def start_trace(self, query: str, mode: str = "advanced") -> Iterator[ActiveTrace]:
        t0 = time.perf_counter()
        trace_id = uuid.uuid4().hex[:16]
        record = TraceRecord(
            trace_id=trace_id,
            timestamp=datetime.now(timezone.utc).strftime("%H:%M:%S"),
            query=query,
            mode=mode,
        )

        lf_root_ctx = None
        lf_root_obs = None
        if self.langfuse is not None:
            try:
                lf_root_ctx = self.langfuse.start_as_current_observation(
                    name=f"rag_chat_{mode}",
                    as_type="agent",
                    input={"query": query, "mode": mode},
                )
                lf_root_obs = lf_root_ctx.__enter__()
                lf_tid = self.langfuse.get_current_trace_id()
                if lf_tid:
                    record.trace_id = lf_tid
                    record.langfuse_url = self.langfuse.get_trace_url(trace_id=lf_tid)
            except Exception:
                lf_root_ctx, lf_root_obs = None, None

        active = ActiveTrace(record, t0, langfuse_client=self.langfuse)
        try:
            yield active
        finally:
            record.total_ms = round((time.perf_counter() - t0) * 1000, 1)
            record.cost_usd = estimate_cost_usd(record.prompt_tokens, record.completion_tokens)
            self._traces.appendleft(record)
            self._by_id[record.trace_id] = record
            if lf_root_ctx is not None:
                try:
                    if lf_root_obs is not None:
                        root_update: Dict[str, Any] = {
                            "output": active._output or {"route": record.route, "status": record.status},
                            "metadata": {
                                "mode": record.mode,
                                "route": record.route,
                                "total_ms": record.total_ms,
                                "cost_usd": record.cost_usd,
                            },
                        }
                        if record.status == "blocked":
                            root_update["level"] = "WARNING"
                        elif record.status == "error":
                            root_update["level"] = "ERROR"
                        lf_root_obs.update(**root_update)
                    lf_root_ctx.__exit__(None, None, None)
                    self.langfuse.flush()
                except Exception:
                    pass

    def list_traces(self, limit: int = 25) -> List[Dict[str, Any]]:
        return [t.to_dict() for t in list(self._traces)[:limit]]

    def record_feedback(self, trace_id: str, score: float, comment: str = "") -> bool:
        """Record user thumbs-up (1.0) / thumbs-down (0.0) locally and in Langfuse."""
        rec = self._by_id.get(trace_id)
        if rec is None:
            return False
        rec.feedback_score = score
        if self.langfuse is not None:
            try:
                self.langfuse.create_score(
                    trace_id=trace_id,
                    name="user_feedback",
                    value=score,
                    comment=comment or None,
                )
                self.langfuse.flush()
            except Exception:
                pass
        return True
