"""
Production Advanced RAG Retriever:
Reuses the exact 66-document Wikipedia + Research corpus and cached embeddings
from the workshop notebooks, adding full span-level observability.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any, Dict, List, Optional, Tuple, TypedDict

from qdrant_client import models

from app.config import PROJECT_ROOT, Settings
from app.observability import ActiveTrace, maybe_span

logger = logging.getLogger(__name__)

# Import shared corpus loader, caching & RRF helpers from notebooks/rag_utils.py
_NB_DIR = str(PROJECT_ROOT / "notebooks")
if _NB_DIR not in sys.path:
    sys.path.insert(0, _NB_DIR)

import rag_utils as rag  # noqa: E402

FILTER_PROMPT = """Extract optional metadata filters for searching a technical knowledge base.
- source_type: one of ["wikipedia", "blog", "arxiv", "report"] ONLY if requested (ignore exclusions like "not Wikipedia").
- domain: one of ["ai_ml", "computer_science", "math_engineering", "science_finance"] ONLY if explicitly restricted.
Return JSON: {"source_type": null or string, "domain": null or string}."""

EXPANSION_PROMPT = """Generate 2 concise alternative search queries for Wikipedia, AI blogs, and arXiv papers.
Bridge colloquial descriptions to canonical technical terms where helpful.
Return JSON: {"queries": ["query 1", "query 2"]}."""


class RetrievalResult(TypedDict):
    chunks: List[Dict[str, Any]]
    filter: Dict[str, Any]
    rewrites: List[str]
    top_score: float


class ProductionRetriever:
    """In-memory Qdrant Hybrid Retriever (Dense + BM25 + Metadata Filter + Expansion + Rerank)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.openai_client, self.cohere_client, self.local_reranker = rag.init_clients(require_cohere=True)

        self.chunks = rag.load_enriched_corpus(settings.data_dir, chunk_size=300, overlap=50)
        self.qdrant, self.bm25_model, self.collection, self.embed_dense = rag.build_inmemory_qdrant(
            chunks=self.chunks,
            openai_client=self.openai_client,
            embedding_model=settings.embedding_model,
            cache_path=settings.cache_path,
            use_local_dense=(self.openai_client is None),
        )
        self.embed_bm25 = rag.make_bm25_encoder(self.bm25_model)
        self.num_docs = len({c["title"] for c in self.chunks})
        self.num_chunks = len(self.chunks)

    def _llm_json(self, prompt: str, trace: Optional[ActiveTrace] = None) -> Dict[str, Any]:
        """Run a deterministic JSON-mode LLM call and attribute token usage to the active trace."""
        if self.openai_client is None:
            return {}
        try:
            resp = self.openai_client.chat.completions.create(
                model=self.settings.chat_model,
                temperature=0,
                timeout=20.0,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}],
            )
            if trace is not None:
                trace.record_usage(resp.usage)
            parsed = json.loads(resp.choices[0].message.content or "{}")
            return parsed if isinstance(parsed, dict) else {}
        except Exception as exc:
            logger.warning("LLM JSON helper failed safely (%s): %s", type(exc).__name__, exc)
            return {}

    def naive_dense(self, query: str, limit: int = 3, trace: Optional[ActiveTrace] = None) -> List[Dict[str, Any]]:
        """PoC baseline: dense vector search only (no BM25, filters, expansion, or reranking)."""
        with maybe_span(trace, "qdrant_dense_search", kind="retriever", input_data={"query": query, "limit": limit}) as sp:
            pts = self.qdrant.query_points(
                self.collection,
                query=self.embed_dense(query),
                using="dense",
                with_payload=True,
                limit=limit,
            ).points
            results = rag.format_points(pts)
            sp.metadata = {"returned": len(results), "top1_title": results[0]["title"] if results else None}
            return results

    def extract_filter(
        self,
        query: str,
        trace: Optional[ActiveTrace] = None,
    ) -> Tuple[Dict[str, Any], Optional[models.Filter]]:
        """Extract structured metadata filters (used standalone when no router pre-parsed them)."""
        with maybe_span(trace, "metadata_filter_extract", kind="retriever", input_data={"query": query}) as sp:
            parsed = (
                rag.rule_based_filter(query)
                if self.openai_client is None
                else self._llm_json(f"{FILTER_PROMPT}\nQuestion: {query}", trace=trace)
            )
            qdrant_filter = rag.build_qdrant_filter(parsed)
            sp.metadata = {"filter": parsed, "applied": qdrant_filter is not None}
            return parsed, qdrant_filter

    def expand_query(self, query: str, trace: Optional[ActiveTrace] = None, n: int = 2) -> List[str]:
        """Generate technical synonym rewrites to recover recall on colloquial phrasing."""
        with maybe_span(trace, "query_expansion", kind="retriever", input_data={"query": query}) as sp:
            parsed = self._llm_json(f"{EXPANSION_PROMPT}\nQuestion: {query}", trace=trace)
            raw_queries = parsed.get("queries")
            rewrites = (
                [str(q).strip() for q in raw_queries if isinstance(q, str) and q.strip()][:n]
                if isinstance(raw_queries, list)
                else []
            )
            sp.metadata = {"rewrites": rewrites}
            return rewrites

    def hybrid_search(
        self,
        query: str,
        query_filter: Optional[models.Filter] = None,
        limit: int = 15,
        prefetch_limit: int = 25,
    ) -> List[Dict[str, Any]]:
        """Run Qdrant Dense + BM25 RRF fusion with filter pushed inside each Prefetch."""
        pts = self.qdrant.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(query=self.embed_dense(query), using="dense", filter=query_filter, limit=prefetch_limit),
                models.Prefetch(query=self.embed_bm25(query), using="bm25", filter=query_filter, limit=prefetch_limit),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            with_payload=True,
            limit=limit,
        ).points
        return rag.format_points(pts)

    def retrieve_advanced(
        self,
        query: str,
        trace: Optional[ActiveTrace] = None,
        top_k: int = 3,
        candidate_k: int = 15,
        use_expansion: bool = True,
        parsed_filter: Optional[Dict[str, Any]] = None,
    ) -> RetrievalResult:
        """Run full Advanced RAG retrieval (Filter -> Optional Expansion -> Hybrid RRF -> Rerank)."""
        if parsed_filter is not None:
            qdrant_filter = rag.build_qdrant_filter(parsed_filter)
        else:
            parsed_filter, qdrant_filter = self.extract_filter(query, trace=trace)

        rewrites = self.expand_query(query, trace=trace) if use_expansion else []
        all_queries = [query] + rewrites

        with maybe_span(
            trace,
            "qdrant_hybrid_rrf",
            kind="retriever",
            input_data={"queries": all_queries, "filter": parsed_filter},
        ) as sp:
            ranked_lists = [self.hybrid_search(q, query_filter=qdrant_filter, limit=candidate_k) for q in all_queries]
            candidates = (
                rag.fuse_rrf(ranked_lists, weights=[1.15] + [1.0] * (len(all_queries) - 1), top_k=candidate_k)
                if len(ranked_lists) > 1
                else ranked_lists[0]
            )
            sp.metadata = {
                "candidates": len(candidates),
                "top1_before_rerank": candidates[0]["title"] if candidates else None,
            }

        rerank_query = f"{query} ({rewrites[0]})" if rewrites else query
        with maybe_span(
            trace,
            "rerank_cross_encoder",
            kind="retriever",
            input_data={"candidates": len(candidates), "top_k": top_k, "rerank_query": rerank_query},
        ) as sp:
            reranked = rag.rerank_documents(
                rerank_query,
                candidates,
                self.cohere_client,
                self.local_reranker,
                top_k=top_k,
                model=self.settings.rerank_model,
            )
            provider = (
                "cohere"
                if self.cohere_client is not None
                else "local_cross_encoder"
                if self.local_reranker is not None
                else "rrf_only"
            )
            sp.metadata = {
                "provider": provider,
                "top1_title": reranked[0]["title"] if reranked else None,
                "top1_score": round(float(reranked[0]["score"]), 4) if reranked else 0.0,
            }

        return RetrievalResult(
            chunks=reranked,
            filter=parsed_filter,
            rewrites=rewrites,
            top_score=float(reranked[0]["score"]) if reranked else 0.0,
        )
