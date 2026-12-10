"""
Agentic RAG Orchestrator:
  1. Input Security Guardrail (PII redaction + prompt-injection defense)
  2. Agentic Router (greeting / out_of_scope / retrieve) — avoids wasted DB calls
  3. Advanced Retrieval + Self-Correcting Retry on low rerank confidence
  4. Grounded Generation with inline [Source Title] citations
  5. Output Guardrail (secret-leak + citation verification)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from app.config import Settings
from app.observability import ActiveTrace, ObservabilityManager
from app.retriever import ProductionRetriever
from app.security import check_input_guardrails, check_output_guardrails

ROUTER_PROMPT = """You are a fast router for a technical AI, ML, Computer Science, Math, Science & Finance knowledge base (Wikipedia + Lilian Weng blogs + Transformer/GPT-3/GPT-4/Llama 2 papers).
Classify the user message into one route:
- "greeting": simple greeting or asking what this assistant can do.
- "out_of_scope": clearly unrelated to AI/ML/CS/Math/Science/Finance (e.g. sports scores, weather, cooking recipes, celebrity gossip).
- "retrieve": any technical, conceptual, historical, or factual question that could be answered from the knowledge base.
Return strict JSON: {"route": "greeting"|"out_of_scope"|"retrieve", "reason": "brief reason"}."""

LOW_CONFIDENCE_THRESHOLD = 0.25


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

    def _route_query(self, query: str, trace: ActiveTrace) -> Dict[str, str]:
        with trace.span("agent_router", kind="agent", input_data={"query": query}) as sp:
            if self.openai is None:
                q_low = query.lower().strip()
                if q_low in {"hi", "hello", "hey"}:
                    decision = {"route": "greeting", "reason": "greeting"}
                else:
                    decision = {"route": "retrieve", "reason": "offline default"}
            else:
                resp = self.openai.chat.completions.create(
                    model=self.settings.chat_model,
                    temperature=0,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": ROUTER_PROMPT},
                        {"role": "user", "content": query},
                    ],
                )
                if resp.usage:
                    trace.record.prompt_tokens += resp.usage.prompt_tokens
                    trace.record.completion_tokens += resp.usage.completion_tokens
                try:
                    decision = json.loads(resp.choices[0].message.content or "{}")
                except json.JSONDecodeError:
                    decision = {"route": "retrieve", "reason": "json_fallback"}
            sp.metadata = decision
            return decision

    def _generate(self, query: str, chunks: List[Dict[str, Any]], trace: ActiveTrace) -> str:
        context = "\n\n".join(f"[{c['title']}] {c['text']}" for c in chunks)
        prompt = (
            "Answer the user question using ONLY the facts in the provided context. "
            "You may bridge everyday phrasing in the question to equivalent technical terms in the context "
            "(for example, 'input columns' corresponds to 'variables/dimensions' or 'features'). "
            "Cite the source title in square brackets like [Title] after every factual claim. "
            "If the context genuinely does not address the question, say 'I do not know based on the provided context.'\n\n"
            f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
        )
        with trace.span(
            "llm_generate",
            kind="generation",
            input_data={"question": query, "num_chunks": len(chunks)},
            model=self.settings.chat_model,
        ) as sp:
            if self.openai is None:
                top = chunks[0] if chunks else {"title": "None", "text": "No context."}
                answer = f"[Offline Mode] Top chunk from [{top['title']}]: {top['text'][:260]}..."
                sp.metadata = {"offline": True}
                return answer

            resp = self.openai.chat.completions.create(
                model=self.settings.chat_model,
                temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
            answer = resp.choices[0].message.content or ""
            if resp.usage:
                trace.record.prompt_tokens += resp.usage.prompt_tokens
                trace.record.completion_tokens += resp.usage.completion_tokens
                sp.metadata = {
                    "usage": {
                        "input": resp.usage.prompt_tokens,
                        "output": resp.usage.completion_tokens,
                    },
                    "answer_preview": answer[:140],
                }
            return answer

    def run(self, raw_query: str, mode: str = "advanced", top_k: int = 3) -> ChatResult:
        """
        Execute a full RAG turn.
          - mode="naive": skips guardrails, agent router, hybrid, filter, expansion & rerank (PoC baseline)
          - mode="advanced": full production stack (Security + Agent Router + Advanced RAG + Output Guardrail)
        """
        # Redact PII *before* creating the trace so PII never reaches Langfuse or logs
        pre_check = check_input_guardrails(raw_query, openai_client=None, use_llm_classifier=False)
        trace_query = pre_check.sanitized_query if mode == "advanced" else raw_query

        result: Optional[ChatResult] = None
        trace_ref: Optional[ActiveTrace] = None

        with self.obs.start_trace(query=trace_query, mode=mode) as trace:
            trace_ref = trace
            # ------------------------------------------------------------------
            # MODE: NAIVE PoC (for live side-by-side comparison in the browser!)
            # ------------------------------------------------------------------
            if mode == "naive":
                trace.record.route = "naive_retrieve"
                chunks = self.retriever.naive_dense(raw_query, limit=top_k, trace=trace)
                answer = self._generate(raw_query, chunks, trace)
                result = ChatResult(
                    answer=answer,
                    mode=mode,
                    route="naive_retrieve",
                    sources=self._compact_sources(chunks),
                )
            else:
                # ------------------------------------------------------------------
                # STEP 1: INPUT SECURITY GUARDRAIL (PII + Prompt Injection)
                # ------------------------------------------------------------------
                sec = pre_check
                with trace.span("guardrail_input", kind="guardrail", input_data={"query": trace_query}) as sp:
                    sp.metadata = {
                        "allowed": sec.allowed,
                        "pii_redacted": sec.pii_redacted,
                        "flags": sec.flags,
                    }
                    if not sec.allowed:
                        sp.status = "blocked"
                        trace.record.status = "blocked"
                        trace.record.route = "blocked"
                    elif sec.pii_redacted:
                        sp.status = "warn"

                if not sec.allowed:
                    result = ChatResult(
                        answer=f"Request blocked for security reasons. {sec.blocked_reason}",
                        mode=mode,
                        route="blocked",
                        blocked=True,
                        blocked_reason=sec.blocked_reason,
                        pii_redacted=sec.pii_redacted,
                    )
                else:
                    query = sec.sanitized_query

                    # ------------------------------------------------------------------
                    # STEP 2: AGENTIC ROUTER (skip retrieval for greetings / out-of-scope)
                    # ------------------------------------------------------------------
                    routing = self._route_query(query, trace)
                    route = routing.get("route", "retrieve")
                    trace.record.route = route

                    if route == "greeting":
                        result = ChatResult(
                            answer=(
                                "Hello! I'm the Production RAG Assistant for the O'Reilly workshop knowledge base "
                                "(66 documents covering AI/ML, Transformers, GPT-3/4, Llama 2, Computer Science, and Math). "
                                "Ask me a technical question!"
                            ),
                            mode=mode,
                            route="greeting",
                            pii_redacted=sec.pii_redacted,
                        )
                    elif route == "out_of_scope":
                        result = ChatResult(
                            answer=(
                                "I can only answer questions grounded in the workshop's technical knowledge base "
                                "(AI/ML, Computer Science, Math, Science & Finance). This question is outside my scope, "
                                "so I skipped retrieval to save latency and avoid hallucinating."
                            ),
                            mode=mode,
                            route="out_of_scope",
                            pii_redacted=sec.pii_redacted,
                        )
                    else:
                        # ------------------------------------------------------------------
                        # STEP 3: ADVANCED RETRIEVAL (+ Self-Correcting Retry on low score)
                        # ------------------------------------------------------------------
                        ret = self.retriever.retrieve_advanced(query, trace=trace, top_k=top_k, use_expansion=False)
                        retried = False

                        # Self-correcting agentic loop: if initial Hybrid+Filter+Rerank confidence is low,
                        # automatically trigger Query Expansion to boost recall!
                        if ret["top_score"] < LOW_CONFIDENCE_THRESHOLD or self._looks_colloquial(query):
                            with trace.span(
                                "agent_self_correct_retry",
                                kind="agent",
                                input_data={"initial_top_score": round(ret["top_score"], 4)},
                            ) as sp:
                                retried = True
                                ret = self.retriever.retrieve_advanced(query, trace=trace, top_k=top_k, use_expansion=True)
                                sp.metadata = {
                                    "reason": "low_confidence_or_colloquial",
                                    "rewrites": ret["rewrites"],
                                    "new_top_score": round(ret["top_score"], 4),
                                }

                        # CAPSTONE TODO (Exercise 2): If `ret["top_score"]` is STILL below threshold after retry,
                        # add a fallback tool call here (e.g., web search or calculator) before generation!

                        chunks = ret["chunks"]

                        # ------------------------------------------------------------------
                        # STEP 4: GROUNDED GENERATION WITH INLINE CITATIONS
                        # ------------------------------------------------------------------
                        raw_answer = self._generate(query, chunks, trace)

                        # ------------------------------------------------------------------
                        # STEP 5: OUTPUT GUARDRAIL (Secret Leak + Citation Verification)
                        # ------------------------------------------------------------------
                        with trace.span("guardrail_output", kind="guardrail", input_data={"answer_len": len(raw_answer)}) as sp:
                            out_sec = check_output_guardrails(raw_answer, used_retrieval=True)
                            sp.metadata = {
                                "safe": out_sec.safe,
                                "has_citations": out_sec.has_citations,
                                "warnings": out_sec.warnings,
                            }
                            if out_sec.warnings:
                                sp.status = "warn"

                        result = ChatResult(
                            answer=out_sec.answer,
                            mode=mode,
                            route="retrieve",
                            pii_redacted=sec.pii_redacted,
                            output_warnings=out_sec.warnings,
                            extracted_filter=ret["filter"],
                            query_rewrites=ret["rewrites"],
                            retried=retried,
                            sources=self._compact_sources(chunks),
                        )

            if result is not None:
                trace.set_output(
                    {
                        "answer": result.answer[:500],
                        "route": result.route,
                        "blocked": result.blocked,
                        "sources": [s["title"] for s in result.sources],
                    }
                )

        assert result is not None and trace_ref is not None
        # Attached AFTER `start_trace` exits so total_ms, cost_usd, and all spans are finalized!
        result.trace = trace_ref.record.to_dict()
        return result

    @staticmethod
    def _looks_colloquial(query: str) -> bool:
        """Heuristic: long plain-English 'how/why/rule of thumb' questions benefit from expansion."""
        q = query.lower()
        return any(phrase in q for phrase in ("too many", "rule of thumb", "expensive", "memorizing", "plain english"))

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
