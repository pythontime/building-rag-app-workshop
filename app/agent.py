"""
Agentic RAG Orchestrator:
  1. Input Security Guardrail (PII redaction + prompt-injection defense)
  2. Single-Hop Agentic Router (route + metadata filter + expansion signal)
  3. Advanced Retrieval + Self-Correcting Retry on low rerank confidence
  4. Grounded Generation with inline [Source Title] citations
  5. Output Guardrail (secret-leak + citation verification)
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from app.config import Settings
from app.observability import ActiveTrace, ObservabilityManager
from app.retriever import ProductionRetriever, RetrievalResult
from app.security import (
    InputGuardrailResult,
    OutputGuardrailResult,
    check_input_guardrails,
    check_output_guardrails,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt Templates (edit these to experiment with routing & grounding!)
# ---------------------------------------------------------------------------

ROUTER_PROMPT = """You are a fast single-hop router & query planner for a technical AI, ML, Computer Science, Math, Science & Finance knowledge base (Wikipedia + Lilian Weng blogs + Transformer/GPT-3/GPT-4/Llama 2 papers).
Classify the user message and extract optional retrieval hints in ONE JSON response:
- "route":
    - "greeting": simple greeting or asking what this assistant can do.
    - "out_of_scope": clearly unrelated to AI/ML/CS/Math/Science/Finance (e.g. sports scores, weather, cooking recipes, celebrity gossip).
    - "retrieve": any technical, conceptual, historical, or factual question that could be answered from the knowledge base.
- "reason": brief 1-sentence reason for the route.
- "source_type": one of ["wikipedia", "blog", "arxiv", "report"] ONLY if explicitly requested (ignore exclusions like "not Wikipedia"); otherwise null.
- "domain": one of ["ai_ml", "computer_science", "math_engineering", "science_finance"] ONLY if the user explicitly asks to restrict to a domain (e.g. "in computer science systems, not ML"); otherwise MUST be null.
- "needs_expansion": true ONLY if the user uses everyday/colloquial phrasing (e.g. "too many input columns", "memorizing instead of learning") instead of canonical technical terms so query expansion should rescue recall if needed; otherwise false.

Return strict JSON:
{"route": "greeting"|"out_of_scope"|"retrieve", "reason": "...", "source_type": null|string, "domain": null|string, "needs_expansion": true|false}"""

NAIVE_ANSWER_PROMPT = (
    "You are a helpful AI assistant. Use the context below to help answer the user's question.\n\n"
    "Context:\n{context}\n\nQuestion: {query}\nAnswer:"
)

PRODUCTION_ANSWER_PROMPT = (
    "Answer the user question using ONLY the facts in the provided context. "
    "You may bridge everyday phrasing in the question to equivalent technical terms in the context "
    "(for example, 'input columns' corresponds to 'variables/dimensions' or 'features'). "
    "Cite the source title in square brackets like [Title] after every factual claim. "
    "If the context genuinely does not address the question, say 'I do not know based on the provided context.'\n\n"
    "Context:\n{context}\n\nQuestion: {query}\nAnswer:"
)

GREETING_REPLY = (
    "Hello! I'm the Production RAG Assistant for the O'Reilly workshop knowledge base "
    "(66 documents covering AI/ML, Transformers, GPT-3/4, Llama 2, Computer Science, and Math). "
    "Ask me a technical question!"
)

OUT_OF_SCOPE_REPLY = (
    "I can only answer questions grounded in the workshop's technical knowledge base "
    "(AI/ML, Computer Science, Math, Science & Finance). This question is outside my scope, "
    "so I skipped retrieval to save latency and avoid hallucinating."
)

LOW_CONFIDENCE_THRESHOLD = 0.25
VALID_ROUTES = {"greeting", "out_of_scope", "retrieve"}


@dataclass
class ChatResult:
    answer: str
    mode: str
    route: str
    blocked: bool = False
    blocked_reason: Optional[str] = None
    pii_redacted: List[str] = field(default_factory=list)
    output_warnings: List[str] = field(default_factory=list)
    extracted_filter: Dict[str, Any] = field(default_factory=dict)
    query_rewrites: List[str] = field(default_factory=list)
    retried: bool = False
    sources: List[Dict[str, Any]] = field(default_factory=list)
    trace: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RAGAgent:
    """Production RAG Agent with Security, Routing, Self-Correction, and Full Tracing."""

    def __init__(
        self,
        settings: Settings,
        retriever: ProductionRetriever,
        obs: ObservabilityManager,
    ):
        self.settings = settings
        self.retriever = retriever
        self.obs = obs
        self.openai = retriever.openai_client

    # ------------------------------------------------------------------
    # Public Entrypoints
    # ------------------------------------------------------------------

    def run(self, raw_query: str, mode: str = "advanced", top_k: int = 3) -> ChatResult:
        """
        Execute a full RAG turn.
          - mode="naive": skips guardrails, router, hybrid, filter, expansion & rerank (PoC baseline)
          - mode="advanced": full production stack (Security -> Router -> Retrieval -> Generate -> Output Guard)
        """
        # Redact PII *before* starting the trace so raw PII never reaches Langfuse or logs
        pre_check = check_input_guardrails(raw_query, openai_client=None, use_llm_classifier=False)
        trace_query = pre_check.sanitized_query if mode == "advanced" else raw_query

        with self.obs.start_trace(query=trace_query, mode=mode) as trace:
            if mode == "naive":
                result = self._run_naive(raw_query, top_k, trace)
            else:
                result = self._run_production(pre_check, top_k, trace)

            trace.set_output(
                {
                    "answer": result.answer[:500],
                    "route": result.route,
                    "blocked": result.blocked,
                    "sources": [s["title"] for s in result.sources],
                }
            )
            trace_record = trace.record

        # Attach trace AFTER `start_trace` exits so total_ms, cost_usd, and all spans are finalized
        result.trace = trace_record.to_dict()
        return result

    def route_query(self, query: str, trace: ActiveTrace) -> Dict[str, Any]:
        """Classify intent (greeting / out_of_scope / retrieve) + metadata hints in one LLM hop."""
        default_decision: Dict[str, Any] = {
            "route": "retrieve",
            "reason": "offline default",
            "source_type": None,
            "domain": None,
            "needs_expansion": False,
        }
        with trace.span("agent_router", kind="agent", input_data={"query": query}) as sp:
            if self.openai is None:
                if query.lower().strip() in {"hi", "hello", "hey"}:
                    decision = {**default_decision, "route": "greeting", "reason": "greeting"}
                else:
                    decision = default_decision
            else:
                try:
                    resp = self.openai.chat.completions.create(
                        model=self.settings.chat_model,
                        temperature=0,
                        timeout=20.0,
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": ROUTER_PROMPT},
                            {"role": "user", "content": query},
                        ],
                    )
                    trace.record_usage(resp.usage)
                    parsed = json.loads(resp.choices[0].message.content or "{}")
                    decision = parsed if isinstance(parsed, dict) else {**default_decision, "reason": "json_fallback"}
                except Exception as exc:
                    logger.warning("Router LLM call failed safely (%s): %s", type(exc).__name__, exc)
                    decision = {**default_decision, "reason": "router_error_fallback"}

            route = str(decision.get("route", "retrieve"))
            if route not in VALID_ROUTES:
                route = "retrieve"
            decision["route"] = route

            sp.metadata = {
                "route": route,
                "reason": str(decision.get("reason", "")),
                "filter": {"source_type": decision.get("source_type"), "domain": decision.get("domain")},
                "needs_expansion": bool(decision.get("needs_expansion", False)),
            }
            return decision

    # ------------------------------------------------------------------
    # Mode Orchestration
    # ------------------------------------------------------------------

    def _run_naive(self, raw_query: str, top_k: int, trace: ActiveTrace) -> ChatResult:
        """Baseline PoC pipeline: dense search + basic prompt (no guardrails or citations)."""
        trace.record.route = "naive_retrieve"
        chunks = self.retriever.naive_dense(raw_query, limit=top_k, trace=trace)
        answer = self._generate(raw_query, chunks, trace, mode="naive")
        return ChatResult(
            answer=answer,
            mode="naive",
            route="naive_retrieve",
            sources=self._compact_sources(chunks),
        )

    def _run_production(self, pre_check: InputGuardrailResult, top_k: int, trace: ActiveTrace) -> ChatResult:
        """Full production pipeline with layered security, routing, self-correction, and citations."""
        # Step 1: Input Guardrail (Layer 1 deterministic + optional Layer 2 LLM classifier)
        sec = self._run_input_guardrail(pre_check, trace)
        if not sec.allowed:
            return ChatResult(
                answer=f"Request blocked for security reasons. {sec.blocked_reason}",
                mode="advanced",
                route="blocked",
                blocked=True,
                blocked_reason=sec.blocked_reason,
                pii_redacted=sec.pii_redacted,
            )

        query = sec.sanitized_query

        # Step 2: Single-Hop Agentic Router (route + metadata filter + expansion signal)
        routing = self.route_query(query, trace)
        route = routing["route"]
        trace.record.route = route

        if route == "greeting":
            return ChatResult(answer=GREETING_REPLY, mode="advanced", route="greeting", pii_redacted=sec.pii_redacted)
        if route == "out_of_scope":
            return ChatResult(answer=OUT_OF_SCOPE_REPLY, mode="advanced", route="out_of_scope", pii_redacted=sec.pii_redacted)

        # Step 3: Advanced Retrieval + Self-Correcting Retry
        planned_filter = {"source_type": routing.get("source_type"), "domain": routing.get("domain")}
        needs_expansion = bool(routing.get("needs_expansion", False))
        ret, retried = self._retrieve_with_retry(query, planned_filter, needs_expansion, top_k, trace)

        # CAPSTONE TODO (EXERCISES.md — Exercise 5): If `ret["top_score"]` is STILL below threshold after retry,
        # add a fallback tool call here (e.g., web search or calculator) before generation!

        # Step 4: Grounded Generation with inline [Source Title] citations
        raw_answer = self._generate(query, ret["chunks"], trace, mode="advanced")

        # Step 5: Output Guardrail (secret-leak + citation verification)
        out_sec = self._run_output_guardrail(raw_answer, trace)

        return ChatResult(
            answer=out_sec.answer,
            mode="advanced",
            route="retrieve",
            pii_redacted=sec.pii_redacted,
            output_warnings=out_sec.warnings,
            extracted_filter=ret["filter"],
            query_rewrites=ret["rewrites"],
            retried=retried,
            sources=self._compact_sources(ret["chunks"]),
        )

    # ------------------------------------------------------------------
    # Pipeline Stages
    # ------------------------------------------------------------------

    def _run_input_guardrail(self, pre_check: InputGuardrailResult, trace: ActiveTrace) -> InputGuardrailResult:
        with trace.span("guardrail_input", kind="guardrail", input_data={"query": pre_check.sanitized_query}) as sp:
            sec = pre_check
            if sec.allowed and self.settings.use_llm_guardrail and self.openai is not None:
                llm_check = check_input_guardrails(
                    sec.sanitized_query,
                    openai_client=self.openai,
                    use_llm_classifier=True,
                    chat_model=self.settings.chat_model,
                )
                if not llm_check.allowed:
                    sec = InputGuardrailResult(
                        allowed=False,
                        sanitized_query=sec.sanitized_query,
                        pii_redacted=sec.pii_redacted,
                        blocked_reason=llm_check.blocked_reason,
                        flags=list(dict.fromkeys(sec.flags + llm_check.flags)),
                    )

            sp.metadata = {
                "allowed": sec.allowed,
                "pii_redacted": sec.pii_redacted,
                "flags": sec.flags,
                "llm_classifier": bool(self.settings.use_llm_guardrail and self.openai is not None),
            }
            if not sec.allowed:
                sp.status = "blocked"
                trace.record.status = "blocked"
                trace.record.route = "blocked"
            elif sec.pii_redacted:
                sp.status = "warn"
            return sec

    def _retrieve_with_retry(
        self,
        query: str,
        planned_filter: Dict[str, Any],
        needs_expansion: bool,
        top_k: int,
        trace: ActiveTrace,
    ) -> Tuple[RetrievalResult, bool]:
        ret = self.retriever.retrieve_advanced(
            query,
            trace=trace,
            top_k=top_k,
            use_expansion=False,
            parsed_filter=planned_filter,
        )
        low_confidence = ret["top_score"] < LOW_CONFIDENCE_THRESHOLD
        if not (low_confidence or needs_expansion):
            return ret, False

        retry_reason = "low_confidence" if low_confidence else "colloquial_query_flagged_by_router"
        initial_score = round(ret["top_score"], 4)
        with trace.span(
            "agent_self_correct_retry",
            kind="agent",
            input_data={"initial_top_score": initial_score, "reason": retry_reason},
        ) as sp:
            ret = self.retriever.retrieve_advanced(
                query,
                trace=trace,
                top_k=top_k,
                use_expansion=True,
                parsed_filter=planned_filter,
            )
            sp.metadata = {
                "reason": retry_reason,
                "initial_top_score": initial_score,
                "rewrites": ret["rewrites"],
                "new_top_score": round(ret["top_score"], 4),
            }
        return ret, True

    def _generate(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        trace: ActiveTrace,
        mode: str = "advanced",
    ) -> str:
        is_naive = mode == "naive"
        context = (
            "\n\n".join(c["text"] for c in chunks)
            if is_naive
            else "\n\n".join(f"[{c['title']}] {c['text']}" for c in chunks)
        )
        template = NAIVE_ANSWER_PROMPT if is_naive else PRODUCTION_ANSWER_PROMPT
        prompt = template.format(context=context, query=query)

        with trace.span(
            "llm_generate",
            kind="generation",
            input_data={"question": query, "num_chunks": len(chunks), "mode": mode},
            model=self.settings.chat_model,
        ) as sp:
            if self.openai is None:
                top = chunks[0] if chunks else {"title": "None", "text": "No context."}
                prefix = "[Offline Mode] " if is_naive else f"[Offline Mode] Top chunk from [{top['title']}]: "
                sp.metadata = {"offline": True}
                return f"{prefix}{top['text'][:260]}..."

            resp = self.openai.chat.completions.create(
                model=self.settings.chat_model,
                temperature=0,
                timeout=30.0,
                messages=[{"role": "user", "content": prompt}],
            )
            answer = resp.choices[0].message.content or ""
            trace.record_usage(resp.usage)
            if resp.usage:
                sp.metadata = {
                    "usage": {
                        "input": resp.usage.prompt_tokens,
                        "output": resp.usage.completion_tokens,
                    },
                    "answer_preview": answer[:140],
                }
            return answer

    @staticmethod
    def _run_output_guardrail(raw_answer: str, trace: ActiveTrace) -> OutputGuardrailResult:
        with trace.span("guardrail_output", kind="guardrail", input_data={"answer_len": len(raw_answer)}) as sp:
            out_sec = check_output_guardrails(raw_answer, used_retrieval=True)
            sp.metadata = {
                "safe": out_sec.safe,
                "has_citations": out_sec.has_citations,
                "warnings": out_sec.warnings,
            }
            if out_sec.warnings:
                sp.status = "warn"
            return out_sec

    @staticmethod
    def _compact_sources(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            {
                "title": c.get("title", "Unknown"),
                "source_type": c.get("source_type", "wikipedia"),
                "domain": c.get("domain", "other"),
                "chunk_index": c.get("chunk_index", 0),
                "score": round(float(c.get("score", 0.0)), 4),
                "snippet": c.get("text", "")[:240],
            }
            for c in chunks
        ]
