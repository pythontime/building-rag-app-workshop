"""
Dual-mode Observability & Tracing:
  1. Real Langfuse v5 SDK (when LANGFUSE_PUBLIC_KEY & LANGFUSE_SECRET_KEY are configured)
  2. Built-in thread-safe local Span Waterfall collector (always active with zero setup)
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

from app.config import Settings

logger = logging.getLogger(__name__)

# Approximate gpt-4o-mini pricing ($ per 1M tokens) for live cost telemetry
_COST_PER_1M_IN = 0.15
_COST_PER_1M_OUT = 0.60
_LANGFUSE_OBSERVATION_TYPES = {"guardrail", "agent", "retriever", "generation", "evaluator", "span"}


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
    depth: int = 0
    parent: Optional[str] = None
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
    """Context handle for recording nested spans and token usage inside one request."""

    def __init__(self, record: TraceRecord, t0: float, langfuse_client: Any = None):
        self.record = record
        self._t0 = t0
        self._lf = langfuse_client
        self._output: Optional[Dict[str, Any]] = None
        self._span_stack: List[str] = []

    def set_output(self, output: Dict[str, Any]) -> None:
        """Attach final response payload so Langfuse root trace displays Output cleanly."""
        self._output = output

    def record_usage(self, usage: Any) -> None:
        """Accumulate OpenAI prompt/completion token counts onto the active trace."""
        if usage is None:
            return
        self.record.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
        self.record.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

    @contextmanager
    def span(
        self,
        name: str,
        kind: str = "span",
        input_data: Any = None,
        model: Optional[str] = None,
    ) -> Iterator[SpanRecord]:
        start_ms = round((time.perf_counter() - self._t0) * 1000, 1)
        depth = len(self._span_stack)
        parent = self._span_stack[-1] if self._span_stack else None
        rec = SpanRecord(name=name, kind=kind, start_ms=start_ms, depth=depth, parent=parent)
        self.record.spans.append(rec)
        self._span_stack.append(name)

        lf_ctx, lf_obs = self._enter_langfuse_span(name, kind, input_data, model)
        t_span = time.perf_counter()
        try:
            yield rec
        except Exception as exc:
            rec.status = "error"
            rec.metadata["error"] = str(exc)
            raise
        finally:
            rec.duration_ms = round((time.perf_counter() - t_span) * 1000, 1)
            if self._span_stack:
                self._span_stack.pop()
            self._exit_langfuse_span(lf_ctx, lf_obs, rec, kind)

    def _enter_langfuse_span(
        self,
        name: str,
        kind: str,
        input_data: Any,
        model: Optional[str],
    ) -> tuple[Any, Any]:
        if self._lf is None:
            return None, None
        try:
            as_type = kind if kind in _LANGFUSE_OBSERVATION_TYPES else "span"
            kwargs: Dict[str, Any] = {"name": name, "as_type": as_type, "input": input_data}
            if model and as_type == "generation":
                kwargs["model"] = model
            lf_ctx = self._lf.start_as_current_observation(**kwargs)
            return lf_ctx, lf_ctx.__enter__()
        except Exception as exc:
            logger.debug("Langfuse span start skipped (%s): %s", name, exc)
            return None, None

    @staticmethod
    def _exit_langfuse_span(lf_ctx: Any, lf_obs: Any, rec: SpanRecord, kind: str) -> None:
        if lf_ctx is None:
            return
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
        except Exception as exc:
            logger.debug("Langfuse span exit skipped (%s): %s", rec.name, exc)


@contextmanager
def maybe_span(
    trace: Optional[ActiveTrace],
    name: str,
    kind: str = "span",
    input_data: Any = None,
    model: Optional[str] = None,
) -> Iterator[SpanRecord]:
    """Open a real trace span when tracing is active, or yield a no-op SpanRecord otherwise."""
    if trace is None:
        yield SpanRecord(name=name, kind=kind, start_ms=0.0)
        return
    with trace.span(name, kind=kind, input_data=input_data, model=model) as sp:
        yield sp


class ObservabilityManager:
    """Manages Langfuse v5 export + a thread-safe, bounded in-memory trace store."""

    def __init__(self, settings: Settings, max_traces: int = 100):
        self._max_traces = max(1, max_traces)
        self._lock = threading.Lock()
        self._store: OrderedDict[str, TraceRecord] = OrderedDict()
        self.langfuse: Any = None
        self.langfuse_connected = False
        self._init_langfuse(settings)

    def _init_langfuse(self, settings: Settings) -> None:
        if not settings.langfuse_enabled:
            logger.info("Langfuse keys not set — using built-in local Trace Waterfall.")
            return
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
                logger.info("Langfuse connected (%s)", settings.langfuse_host)
            else:
                logger.warning("Langfuse auth_check failed — falling back to local Trace Waterfall.")
        except Exception as exc:
            logger.warning("Langfuse unavailable (%s) — falling back to local Trace Waterfall.", type(exc).__name__)

    @contextmanager
    def start_trace(self, query: str, mode: str = "advanced") -> Iterator[ActiveTrace]:
        t0 = time.perf_counter()
        record = TraceRecord(
            trace_id=uuid.uuid4().hex[:16],
            timestamp=datetime.now(timezone.utc).strftime("%H:%M:%S"),
            query=query,
            mode=mode,
        )

        lf_root_ctx, lf_root_obs = self._enter_langfuse_root(record, query, mode)
        active = ActiveTrace(record, t0, langfuse_client=self.langfuse)
        try:
            yield active
        except Exception:
            record.status = "error"
            raise
        finally:
            record.total_ms = round((time.perf_counter() - t0) * 1000, 1)
            record.cost_usd = estimate_cost_usd(record.prompt_tokens, record.completion_tokens)
            self._save_trace(record)
            self._exit_langfuse_root(lf_root_ctx, lf_root_obs, active, record)

    def _save_trace(self, record: TraceRecord) -> None:
        with self._lock:
            self._store[record.trace_id] = record
            self._store.move_to_end(record.trace_id)
            while len(self._store) > self._max_traces:
                self._store.popitem(last=False)

    def _enter_langfuse_root(self, record: TraceRecord, query: str, mode: str) -> tuple[Any, Any]:
        if self.langfuse is None:
            return None, None
        try:
            lf_ctx = self.langfuse.start_as_current_observation(
                name=f"rag_chat_{mode}",
                as_type="agent",
                input={"query": query, "mode": mode},
            )
            lf_obs = lf_ctx.__enter__()
            lf_tid = self.langfuse.get_current_trace_id()
            if lf_tid:
                record.trace_id = lf_tid
                record.langfuse_url = self.langfuse.get_trace_url(trace_id=lf_tid)
            return lf_ctx, lf_obs
        except Exception as exc:
            logger.debug("Langfuse root trace skipped: %s", exc)
            return None, None

    def _exit_langfuse_root(
        self,
        lf_ctx: Any,
        lf_obs: Any,
        active: ActiveTrace,
        record: TraceRecord,
    ) -> None:
        if lf_ctx is None or self.langfuse is None:
            return
        try:
            if lf_obs is not None:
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
                lf_obs.update(**root_update)
            lf_ctx.__exit__(None, None, None)
            self.langfuse.flush()
        except Exception as exc:
            logger.debug("Langfuse root trace flush skipped: %s", exc)

    def list_traces(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._lock:
            newest_first = list(reversed(self._store.values()))
        return [t.to_dict() for t in newest_first[:limit]]

    def clear_traces(self) -> int:
        with self._lock:
            count = len(self._store)
            self._store.clear()
        return count

    def record_feedback(self, trace_id: str, score: float, comment: str = "") -> bool:
        """Record user thumbs-up (1.0) / thumbs-down (0.0) locally and in Langfuse."""
        with self._lock:
            rec = self._store.get(trace_id)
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
            except Exception as exc:
                logger.debug("Langfuse feedback score skipped: %s", exc)
        return True
