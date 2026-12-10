"""
Reusable corpus loader, in-memory Qdrant indexer, and deterministic retrieval
benchmarking utilities for the Advanced RAG workshop notebook.

Keeps the notebook focused on Advanced RAG concepts rather than boilerplate.
"""

from __future__ import annotations

import functools
import html
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from dotenv import find_dotenv, load_dotenv
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from fastembed import SparseTextEmbedding, TextEmbedding
from openai import OpenAI
from qdrant_client import QdrantClient, models
from tqdm import tqdm

# Articles in extended_wiki_articles that are fuzzy-match artifacts or exact duplicates
SKIP_TITLES = {
    "Biology",                    # Actually fetched Geology
    "Layer",                      # Actually fetched Lawyer
    "Weight",                     # Actually fetched Height
    "Rise: The Vieneo Province",  # Unrelated MMO game fuzzy match
    "MORE (application)",         # 1986 Mac app fuzzy match
    "Optimization (mathematics)", # Exact duplicate of Mathematical optimization
    "Node",                       # Disambiguation page; Node (computer science) kept
}

# Clean domain taxonomy for metadata filtering demonstrations
DOMAIN_MAP: Dict[str, str] = {
    # AI & Machine Learning
    "Artificial intelligence": "ai_ml",
    "Artificial neural network": "ai_ml",
    "BERT (language model)": "ai_ml",
    "Bayesian network": "ai_ml",
    "Cluster analysis": "ai_ml",
    "Decision tree learning": "ai_ml",
    "Deep learning": "ai_ml",
    "Dimensionality reduction": "ai_ml",
    "Ensemble learning": "ai_ml",
    "Evolutionary computation": "ai_ml",
    "Feature recognition": "ai_ml",
    "Feature selection": "ai_ml",
    "Fuzzy logic": "ai_ml",
    "Generative pre-trained transformer": "ai_ml",
    "History of artificial intelligence": "ai_ml",
    "Knowledge representation and reasoning": "ai_ml",
    "Overfitting": "ai_ml",
    "Support vector machine": "ai_ml",
    "Transfer learning": "ai_ml",
    "Transformer (machine learning model)": "ai_ml",
    # Blogs, arXiv papers, and technical reports (all AI/ML)
    "Contrastive Representation Learning": "ai_ml",
    "Flow-based Deep Generative Models": "ai_ml",
    "LLM Powered Autonomous Agents": "ai_ml",
    "Learning with not Enough Data Part 3: Active Learning": "ai_ml",
    "The Transformer Family Version 2.0": "ai_ml",
    "What are Diffusion Models?": "ai_ml",
    "Attention Is All You Need (arXiv:1706.03762)": "ai_ml",
    "Language Models are Few-Shot Learners (arXiv:2005.14165)": "ai_ml",
    "Llama 2: Open Foundation and Fine-Tuned Chat Models (arXiv:2307.09288)": "ai_ml",
    "GPT-4 Technical Report": "ai_ml",
    # Computer Science & Systems
    "Algorithm": "computer_science",
    "Computer network": "computer_science",
    "Computer science": "computer_science",
    "Cryptography": "computer_science",
    "Data structure": "computer_science",
    "Database management system": "computer_science",
    "Human–computer interaction": "computer_science",
    "Kernel (computing)": "computer_science",
    "Node (computer science)": "computer_science",
    "Operating system": "computer_science",
    "Software": "computer_science",
    "Software engineering": "computer_science",
    "Tree (data structure)": "computer_science",
    # Mathematics & Engineering
    "Control theory": "math_engineering",
    "Cybernetics": "math_engineering",
    "Electrical engineering": "math_engineering",
    "Engineering": "math_engineering",
    "Graph theory": "math_engineering",
    "Information theory": "math_engineering",
    "John von Neumann": "math_engineering",
    "Linear algebra": "math_engineering",
    "Mathematical optimization": "math_engineering",
    "Mathematics": "math_engineering",
    "Signal processing": "math_engineering",
    "Statistical mechanics": "math_engineering",
    "Statistics": "math_engineering",
    # Life Sciences, Cognitive Science & Finance
    "Bioinformatics": "science_finance",
    "Class (biology)": "science_finance",
    "Cognitive science": "science_finance",
    "Computational biology": "science_finance",
    "Evolution": "science_finance",
    "Neuroscience": "science_finance",
    "Physical examination": "science_finance",
    "Portfolio (finance)": "science_finance",
    "Psychology": "science_finance",
    "Quantitative analysis (finance)": "science_finance",
}

SOURCE_TYPE_MAP: Dict[str, str] = {
    "Wikipedia": "wikipedia",
    "Lilian Weng's Blog": "blog",
    "arXiv": "arxiv",
    "Web": "report",
}

CATEGORY_LABELS: Dict[str, str] = {
    "exact_term": "Exact Term / Acronym",
    "metadata_scoped": "Metadata-Scoped",
    "vocabulary_mismatch": "Vocabulary Mismatch",
    "nuanced_ranking": "Needle in Long Doc",
}


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
    """Split text into overlapping word-based chunks (matching Notebooks 1 & 2)."""
    words = text.split()
    step = chunk_size - overlap
    return [
        " ".join(words[i : i + chunk_size])
        for i in range(0, len(words), step)
        if words[i : i + chunk_size]
    ]


def load_enriched_corpus(
    data_dir: str | Path = "../data/extended_wiki_articles",
    chunk_size: int = 300,
    overlap: int = 50,
) -> List[Dict[str, Any]]:
    """
    Load the 66 clean Wikipedia + Blog + arXiv + Report documents and chunk them
    with structured metadata (`title`, `source_type`, `domain`, `url`).
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Corpus directory not found: {data_path.resolve()}")

    chunks: List[Dict[str, Any]] = []
    chunk_id = 0

    for meta_file in sorted(data_path.glob("*_metadata.json")):
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        title = meta.get("title", "")
        if title in SKIP_TITLES:
            continue

        txt_file = Path(str(meta_file).replace("_metadata.json", ".txt"))
        if not txt_file.exists():
            continue

        raw_source = meta.get("source", "Wikipedia")
        source_type = SOURCE_TYPE_MAP.get(raw_source, "wikipedia")
        domain = DOMAIN_MAP.get(title, "other")
        url = meta.get("url", "")
        text = txt_file.read_text(encoding="utf-8")
        doc_chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)

        for idx, ch in enumerate(doc_chunks):
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "title": title,
                    "source_type": source_type,
                    "domain": domain,
                    "url": url,
                    "chunk_index": idx,
                    "total_chunks": len(doc_chunks),
                    "text": ch,
                }
            )
            chunk_id += 1

    return chunks


def get_dense_embeddings(
    chunks: List[Dict[str, Any]],
    openai_client: OpenAI,
    model: str = "text-embedding-3-small",
    cache_path: str | Path = "../data/.cache/advanced_rag_dense_embeddings.npz",
    batch_size: int = 100,
) -> np.ndarray:
    """
    Compute OpenAI dense embeddings in batches with transparent local disk caching
    so live workshop re-runs finish in <1 second.
    """
    cache_file = Path(cache_path)
    if cache_file.exists():
        cached = np.load(cache_file)
        if cached["embeddings"].shape[0] == len(chunks):
            print(f"Loaded cached OpenAI embeddings ({len(chunks):,} chunks) from {cache_file}")
            return cached["embeddings"]

    print(f"Computing OpenAI `{model}` embeddings for {len(chunks):,} chunks...")
    all_embeddings: List[List[float]] = []
    for i in tqdm(range(0, len(chunks), batch_size), desc="OpenAI Dense Embeddings", file=sys.stdout):
        batch_texts = [c["text"].replace("\n", " ") for c in chunks[i : i + batch_size]]
        resp = openai_client.embeddings.create(input=batch_texts, model=model)
        all_embeddings.extend([d.embedding for d in resp.data])

    arr = np.asarray(all_embeddings, dtype=np.float32)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_file, embeddings=arr)
    print(f"Cached dense embeddings to {cache_file}")
    return arr


def build_inmemory_qdrant(
    chunks: List[Dict[str, Any]],
    openai_client: Optional[OpenAI] = None,
    collection_name: str = "workshop_advanced_rag",
    embedding_model: str = "text-embedding-3-small",
    cache_path: str | Path = "../data/.cache/advanced_rag_dense_embeddings.npz",
    use_local_dense: bool = False,
) -> Tuple[QdrantClient, SparseTextEmbedding, str, Callable[[str], List[float]]]:
    """
    Build a self-contained in-memory Qdrant collection with BOTH:
      - `dense`: OpenAI `text-embedding-3-small` (default) or local FastEmbed
      - `bm25`:  FastEmbed `Qdrant/bm25` sparse vectors (with IDF modifier)

    Returns:
      (qdrant_client, bm25_model, collection_name, embed_query_dense_fn)
    """
    t0 = time.time()
    if use_local_dense or openai_client is None:
        local_model_name = "sentence-transformers/all-MiniLM-L6-v2"
        local_cache = Path(str(cache_path).replace(".npz", "_local.npz"))
        local_dense_model = TextEmbedding(local_model_name)
        if local_cache.exists() and np.load(local_cache)["embeddings"].shape[0] == len(chunks):
            dense_vectors = np.load(local_cache)["embeddings"]
            print(f"⚡ Loaded cached local FastEmbed embeddings ({len(chunks)} chunks)")
        else:
            print(f"🧠 Computing local FastEmbed `{local_model_name}` embeddings for {len(chunks)} chunks...")
            dense_vectors = np.asarray(
                list(local_dense_model.passage_embed([c["text"] for c in chunks])),
                dtype=np.float32,
            )
            local_cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(local_cache, embeddings=dense_vectors)

        def embed_query_dense(query: str) -> List[float]:
            return next(local_dense_model.query_embed(query)).tolist()
    else:
        dense_vectors = get_dense_embeddings(
            chunks, openai_client, model=embedding_model, cache_path=cache_path
        )
        _query_cache: Dict[str, List[float]] = {}

        def embed_query_dense(query: str) -> List[float]:
            if query not in _query_cache:
                resp = openai_client.embeddings.create(input=query, model=embedding_model)
                _query_cache[query] = resp.data[0].embedding
            return _query_cache[query]

    bm25_model = SparseTextEmbedding("Qdrant/bm25")
    texts = [c["text"] for c in chunks]
    sparse_vectors = list(bm25_model.passage_embed(texts))

    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": models.VectorParams(
                size=int(dense_vectors.shape[1]),
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )

    points = [
        models.PointStruct(
            id=chunk["chunk_id"],
            vector={
                "dense": dense_vectors[i].tolist(),
                "bm25": models.SparseVector(**sparse_vectors[i].as_object()),
            },
            payload=chunk,
        )
        for i, chunk in enumerate(chunks)
    ]

    # Upload in batches to keep memory spikes low
    batch_size = 200
    for i in range(0, len(points), batch_size):
        client.upsert(collection_name=collection_name, points=points[i : i + batch_size])

    elapsed = time.time() - t0
    print(f"Indexed {len(chunks):,} chunks (dense + BM25) into in-memory Qdrant in {elapsed:.1f}s")
    return client, bm25_model, collection_name, embed_query_dense


def load_eval_dataset(
    path: str | Path = "../data/advanced_rag_eval.json",
) -> List[Dict[str, Any]]:
    """Load the curated multi-category Advanced RAG evaluation benchmark."""
    eval_path = Path(path)
    if not eval_path.exists():
        raise FileNotFoundError(f"Eval dataset not found: {eval_path.resolve()}")
    return json.loads(eval_path.read_text(encoding="utf-8"))


def is_relevant_chunk(payload: Dict[str, Any], item: Dict[str, Any]) -> bool:
    """
    Transparent, deterministic relevance check:
    1. Document title matches one of `expected_titles`
    2. If `expected_source_type` is specified, source_type matches
    3. At least `min_keyword_matches` (default: all) of `expected_keywords`
       appear in the chunk text (case-insensitive).
    """
    expected_titles = item.get("expected_titles", [])
    if expected_titles and payload.get("title") not in expected_titles:
        return False

    expected_src = item.get("expected_source_type")
    if expected_src and payload.get("source_type") != expected_src:
        return False

    text_lower = payload.get("text", "").lower()
    keywords = item.get("expected_keywords", [])
    if not keywords:
        return True

    min_matches = item.get("min_keyword_matches", len(keywords))
    matches = sum(1 for kw in keywords if kw.lower() in text_lower)
    return matches >= min_matches


def display_search_results(
    question: str,
    results: List[Dict[str, Any]],
    item: Optional[Dict[str, Any]] = None,
    top_n: int = 3,
) -> None:
    """Pretty-print top retrieved chunks with metadata tags and hit/miss badges."""
    print(f"🔍 Query: {question}")
    if item:
        print(
            f"🎯 Target: {item['expected_titles']} | "
            f"Keywords: {item.get('expected_keywords', [])}"
        )
    print("-" * 88)
    for rank, r in enumerate(results[:top_n], 1):
        badge = ""
        if item is not None:
            badge = " ✅ HIT" if is_relevant_chunk(r, item) else " ❌"
        score = r.get("score")
        score_str = f"score={score:.3f}" if isinstance(score, (int, float)) else ""
        src = r.get("source_type", "?")
        dom = r.get("domain", "?")
        title = r.get("title", "Unknown")
        snippet = r.get("text", "")[:210].replace("\n", " ")
        print(f"  #{rank}{badge}  [{src} | {dom}] {title} ({score_str})")
        print(f"       \"{snippet}...\"")
    print()


def evaluate_pipeline(
    name: str,
    search_fn: Callable[[str], List[Dict[str, Any]]],
    eval_dataset: List[Dict[str, Any]],
    show_misses: bool = False,
    show_progress: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate a retrieval function on all benchmark questions and compute:
      - Hit@1, Hit@3, Hit@5
      - MRR@5
      - Per-category Hit@3 breakdown
    """
    hit1_scores: List[float] = []
    hit3_scores: List[float] = []
    hit5_scores: List[float] = []
    mrr5_scores: List[float] = []
    latencies_ms: List[float] = []
    cat_hits3: Dict[str, List[float]] = {}
    misses: List[Dict[str, Any]] = []

    iterator = tqdm(eval_dataset, desc=name, leave=False, file=sys.stdout) if show_progress else eval_dataset
    for item in iterator:
        t0 = time.perf_counter()
        results = search_fn(item["question"])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        first_hit_rank: Optional[int] = None
        for rank, payload in enumerate(results[:5], 1):
            if is_relevant_chunk(payload, item):
                first_hit_rank = rank
                break

        h1 = 1.0 if first_hit_rank == 1 else 0.0
        h3 = 1.0 if (first_hit_rank is not None and first_hit_rank <= 3) else 0.0
        h5 = 1.0 if (first_hit_rank is not None and first_hit_rank <= 5) else 0.0
        mrr = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0

        hit1_scores.append(h1)
        hit3_scores.append(h3)
        hit5_scores.append(h5)
        mrr5_scores.append(mrr)

        cat = item["category"]
        cat_hits3.setdefault(cat, []).append(h3)

        if h3 == 0.0:
            misses.append(
                {
                    "id": item["id"],
                    "category": cat,
                    "question": item["question"],
                    "top1_title": results[0]["title"] if results else "None",
                    "expected_titles": item["expected_titles"],
                }
            )

    summary = {
        "Stage": name,
        "Hit@1": float(np.mean(hit1_scores)),
        "Hit@3": float(np.mean(hit3_scores)),
        "Hit@5": float(np.mean(hit5_scores)),
        "MRR@5": float(np.mean(mrr5_scores)),
        "Latency (ms)": float(np.mean(latencies_ms)),
        "by_category": {k: float(np.mean(v)) for k, v in cat_hits3.items()},
        "misses": misses,
    }

    if _in_notebook():
        _render_stage_html(summary, show_misses=show_misses)
    else:
        print(
            f"📊 {name:34s} | Hit@1: {summary['Hit@1']*100:5.1f}% | "
            f"Hit@3: {summary['Hit@3']*100:5.1f}% | Hit@5: {summary['Hit@5']*100:5.1f}% | "
            f"MRR@5: {summary['MRR@5']:.3f}"
        )
        cat_str = "   By category (Hit@3): " + "  |  ".join(
            f"{CATEGORY_LABELS.get(c, c)}: {v*100:4.0f}%"
            for c, v in summary["by_category"].items()
        )
        print(cat_str)

        if show_misses and misses:
            print(f"   Missed in top-3 ({len(misses)}):")
            for m in misses[:5]:
                print(
                    f"     - [{m['category']}] {m['question'][:65]}... "
                    f"(got: {m['top1_title']} | wanted: {m['expected_titles'][0]})"
                )

    return summary


def _in_notebook() -> bool:
    """Return True when executing inside IPython / Jupyter."""
    try:
        from IPython import get_ipython

        return get_ipython() is not None
    except Exception:
        return False


def _score_color(pct: float) -> Tuple[str, str]:
    """Return (bar/text hex, soft bg hex) for a 0-100 score."""
    if pct >= 80:
        return "#16A34A", "#DCFCE7"
    if pct >= 60:
        return "#D97706", "#FEF3C7"
    return "#DC2626", "#FEE2E2"


def _render_stage_html(summary: Dict[str, Any], show_misses: bool = True) -> None:
    """Render a clean, projector-friendly HTML dashboard card in Jupyter."""
    from IPython.display import HTML, display

    stage = html.escape(summary["Stage"])
    kpis = [
        ("Hit@1", f"{summary['Hit@1']*100:.1f}%", summary["Hit@1"] * 100),
        ("Hit@3", f"{summary['Hit@3']*100:.1f}%", summary["Hit@3"] * 100),
        ("Hit@5", f"{summary['Hit@5']*100:.1f}%", summary["Hit@5"] * 100),
        ("MRR@5", f"{summary['MRR@5']:.3f}", summary["MRR@5"] * 100),
    ]

    kpi_html = "".join(
        f"""
        <div style="flex:1;min-width:110px;background:#F8FAFC;border:1px solid #E2E8F0;
                    border-radius:8px;padding:10px 12px;text-align:center;">
          <div style="font-size:11px;font-weight:600;color:#64748B;text-transform:uppercase;
                      letter-spacing:0.4px;">{label}</div>
          <div style="font-size:20px;font-weight:700;color:{_score_color(pct)[0]};
                      margin-top:2px;">{val}</div>
        </div>
        """
        for label, val, pct in kpis
    )

    cat_rows = ""
    for c_key, val in summary["by_category"].items():
        pct = val * 100
        fg, bg = _score_color(pct)
        label = html.escape(CATEGORY_LABELS.get(c_key, c_key))
        cat_rows += f"""
        <div style="display:flex;align-items:center;gap:10px;margin:5px 0;">
          <div style="width:165px;font-size:12.5px;font-weight:600;color:#334155;flex-shrink:0;">{label}</div>
          <div style="flex:1;height:10px;background:#E2E8F0;border-radius:999px;overflow:hidden;">
            <div style="width:{pct:.0f}%;height:100%;background:{fg};border-radius:999px;"></div>
          </div>
          <span style="width:46px;text-align:right;font-size:12px;font-weight:700;color:{fg};
                       background:{bg};padding:2px 7px;border-radius:999px;">{pct:.0f}%</span>
        </div>
        """

    misses = summary.get("misses", [])
    misses_html = ""
    if show_misses and misses:
        rows = ""
        for m in misses:
            cat_label = html.escape(CATEGORY_LABELS.get(m["category"], m["category"]))
            q_txt = html.escape(_short_title(m["question"], 78))
            got_txt = html.escape(_short_title(m["top1_title"], 32))
            want_txt = html.escape(_short_title(m["expected_titles"][0], 32))
            rows += f"""
            <tr style="border-top:1px solid #F1F5F9;">
              <td style="padding:6px 8px;white-space:nowrap;font-size:11.5px;color:#475569;font-weight:600;">{cat_label}</td>
              <td style="padding:6px 8px;font-size:12px;color:#0F172A;">{q_txt}</td>
              <td style="padding:6px 8px;font-size:11.5px;color:#B91C1C;white-space:nowrap;">{got_txt}</td>
              <td style="padding:6px 8px;font-size:11.5px;color:#15803D;white-space:nowrap;font-weight:600;">{want_txt}</td>
            </tr>
            """
        misses_html = f"""
        <details style="margin-top:10px;border-top:1px solid #E2E8F0;padding-top:8px;">
          <summary style="cursor:pointer;font-size:12.5px;font-weight:600;color:#475569;user-select:none;">
            Missed in Top-3 ({len(misses)} of 24) — click to inspect
          </summary>
          <table style="width:100%;border-collapse:collapse;margin-top:8px;text-align:left;">
            <thead>
              <tr style="background:#F8FAFC;font-size:11px;color:#64748B;text-transform:uppercase;">
                <th style="padding:6px 8px;">Category</th>
                <th style="padding:6px 8px;">Question</th>
                <th style="padding:6px 8px;">Top-1 Got</th>
                <th style="padding:6px 8px;">Expected</th>
              </tr>
            </thead>
            <tbody>{rows}</tbody>
          </table>
        </details>
        """

    card = f"""
    <div style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
                background:#FFFFFF;border:1px solid #CBD5E1;border-radius:10px;
                padding:14px 16px;margin:6px 0;max-width:960px;color:#0F172A;">
      <div style="font-size:14.5px;font-weight:700;color:#0F172A;margin-bottom:10px;">
        📊 {stage}
      </div>
      <div style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:12px;">
        {kpi_html}
      </div>
      <div style="font-size:11.5px;font-weight:700;color:#64748B;text-transform:uppercase;
                  letter-spacing:0.4px;margin-bottom:4px;">Hit@3 by Failure Category</div>
      {cat_rows}
      {misses_html}
    </div>
    """
    display(HTML(card))


def _highlight_citations(text: str) -> str:
    """Escape HTML and style inline `[Source Title]` citations as crisp pills."""
    escaped = html.escape(text)
    return re.sub(
        r"\[([^\]]{2,80})\]",
        r'<span style="background:#DCFCE7;color:#166534;border:1px solid #86EFAC;'
        r'font-size:11.5px;font-weight:600;padding:1px 6px;border-radius:4px;margin-left:2px;">[\1]</span>',
        escaped,
    )


def display_answer_comparison(
    question: str,
    ground_truth: str,
    naive_answer: str,
    advanced_answer: str,
) -> None:
    """Render a crisp side-by-side HTML comparison card for Naive vs Advanced RAG answers."""
    if not _in_notebook():
        print(f"Question: {question}\nGround Truth: {ground_truth}\nNaive: {naive_answer}\nAdvanced: {advanced_answer}")
        return

    from IPython.display import HTML, display

    card = f"""
    <div style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
                background:#FFFFFF;border:1px solid #CBD5E1;border-radius:10px;
                padding:16px 18px;max-width:960px;color:#0F172A;">
      <div style="font-size:14px;font-weight:700;color:#0F172A;margin-bottom:4px;">
        ❓ {html.escape(question)}
      </div>
      <div style="font-size:12.5px;color:#475569;margin-bottom:14px;">
        <strong>Ground Truth:</strong> {html.escape(ground_truth)}
      </div>
      <div style="display:flex;gap:14px;flex-wrap:wrap;">
        <div style="flex:1;min-width:260px;background:#FEF2F2;border:1px solid #FECACA;
                    border-radius:8px;padding:12px 14px;">
          <div style="font-size:12px;font-weight:700;color:#B91C1C;text-transform:uppercase;
                      margin-bottom:6px;">❌ Naive RAG (Dense Only)</div>
          <div style="font-size:13.5px;color:#1E293B;line-height:1.5;">{_highlight_citations(naive_answer)}</div>
        </div>
        <div style="flex:1;min-width:260px;background:#F0FDF4;border:1px solid #BBF7D0;
                    border-radius:8px;padding:12px 14px;">
          <div style="font-size:12px;font-weight:700;color:#15803D;text-transform:uppercase;
                      margin-bottom:6px;">✅ Full Advanced RAG (with Inline Citations)</div>
          <div style="font-size:13.5px;color:#1E293B;line-height:1.5;">{_highlight_citations(advanced_answer)}</div>
        </div>
      </div>
    </div>
    """
    display(HTML(card))


def _normalize_scoreboard(results_input: Any) -> List[Dict[str, Any]]:
    """Accept either a dict `{stage: summary}` (idempotent) or a list of summaries."""
    return list(results_input.values()) if isinstance(results_input, dict) else list(results_input)


def scoreboard_dataframe(results_list: Any) -> pd.DataFrame:
    """Convert accumulated stage results into a clean presentation DataFrame."""
    rows = []
    for r in _normalize_scoreboard(results_list):
        row = {
            "Stage": r["Stage"],
            "Hit@1": f"{r['Hit@1']*100:.1f}%",
            "Hit@3": f"{r['Hit@3']*100:.1f}%",
            "Hit@5": f"{r['Hit@5']*100:.1f}%",
            "MRR@5": f"{r['MRR@5']:.3f}",
        }
        for cat_key, cat_label in CATEGORY_LABELS.items():
            if cat_key in r["by_category"]:
                row[cat_label] = f"{r['by_category'][cat_key]*100:.0f}%"
        rows.append(row)
    return pd.DataFrame(rows)


def plot_scoreboard(results_list: Any) -> None:
    """
    Plot a clean, presentation-ready two-panel visual comparing all RAG stages:
      - Left: Simple line chart tracking Hit@3, Hit@1, and MRR@5 across stages
      - Right: Per-category Hit@3 heatmap showing which technique fixed which failure mode
    """
    results_list = _normalize_scoreboard(results_list)
    stages = [r["Stage"] for r in results_list]
    short_stages = [
        s.replace("0. ", "").replace("1. ", "").replace("2. ", "").replace("3. ", "").replace("4. ", "")
        .replace(" (BM25+RRF)", "\n(BM25+RRF)")
        .replace(" (Full)", "\n(Full)")
        .replace("Metadata ", "Metadata\n")
        .replace("Query ", "Query\n")
        .replace("Naive ", "Naive\n")
        for s in stages
    ]
    x = np.arange(len(stages))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel 1: Clean line chart (easy to read at a glance!)
    hit3 = [r["Hit@3"] * 100 for r in results_list]
    hit1 = [r["Hit@1"] * 100 for r in results_list]
    mrr5 = [r["MRR@5"] * 100 for r in results_list]

    ax1.plot(x, hit3, marker="o", markersize=8, linewidth=3.0, color="#16A34A", label="Hit@3  (Answer in Top 3)")
    ax1.plot(x, mrr5, marker="s", markersize=6.5, linewidth=2.0, linestyle="--", color="#F59E0B", label="MRR@5  (Rank Quality ×100)")
    ax1.plot(x, hit1, marker="o", markersize=8, linewidth=3.0, color="#2563EB", label="Hit@1  (Answer Ranked #1)")
    ax1.fill_between(x, hit1, alpha=0.07, color="#2563EB")

    # Direct clean value labels above/below points (no clutter)
    for i in range(len(x)):
        ax1.annotate(
            f"{hit3[i]:.0f}%", (x[i], hit3[i]),
            textcoords="offset points", xytext=(0, 10),
            ha="center", fontsize=9, fontweight="bold", color="#15803D",
        )
        ax1.annotate(
            f"{hit1[i]:.0f}%", (x[i], hit1[i]),
            textcoords="offset points", xytext=(0, -16),
            ha="center", fontsize=9, fontweight="bold", color="#1D4ED8",
        )

    # Highlight total Hit@1 gain on the right
    delta_h1 = hit1[-1] - hit1[0]
    ax1.annotate(
        f"+{delta_h1:.0f} pts",
        xy=(x[-1], hit1[-1]),
        xytext=(x[-1] + 0.14, hit1[-1] - 4),
        fontsize=9, fontweight="bold", color="#1D4ED8",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#2563EB"),
    )

    ax1.set_title("Retrieval Accuracy Progression Across Stages", fontsize=12, fontweight="bold", color="#0F172A", pad=10)
    ax1.set_ylabel("Score (%)", fontsize=10, color="#334155")
    ax1.set_ylim(10, 112)
    ax1.set_xlim(-0.3, len(x) - 0.35)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_stages, fontsize=9, color="#1E293B")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.8)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 2: Category breakdown heatmap (Hit@3 %)
    cats = list(CATEGORY_LABELS.keys())
    cat_labels = [CATEGORY_LABELS[c].replace(" / ", "\n/ ").replace(" in ", "\nin ") for c in cats]
    matrix = np.array(
        [[r["by_category"].get(c, 0.0) * 100 for c in cats] for r in results_list]
    )

    im = ax2.imshow(matrix, cmap="YlGn", vmin=20, vmax=100, aspect="auto")
    ax2.set_title("Hit@3 (%) by Failure Category — What Each Step Fixes", fontsize=12, fontweight="bold", color="#0F172A", pad=10)
    ax2.set_xticks(np.arange(len(cat_labels)))
    ax2.set_xticklabels(cat_labels, fontsize=9, color="#1E293B")
    ax2.set_yticks(np.arange(len(stages)))
    ax2.set_yticklabels(stages, fontsize=9, color="#1E293B")

    for i in range(len(stages)):
        for j in range(len(cats)):
            val = matrix[i, j]
            text_color = "white" if val >= 72 else "#0F172A"
            ax2.text(
                j,
                i,
                f"{val:.0f}%",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10,
                fontweight="bold",
            )

    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Hit@3 (%)")
    plt.tight_layout()
    plt.show()


# ==============================================================================
# NOTEBOOK PLUMBING HELPERS (keeps workshop cells short and focused on concepts)
# ==============================================================================

VALID_SOURCES = {"wikipedia", "blog", "arxiv", "report"}
VALID_DOMAINS = {"ai_ml", "computer_science", "math_engineering", "science_finance"}


def init_clients(require_cohere: bool = True) -> Tuple[Optional[OpenAI], Any, Any]:
    """
    Load `.env` and initialize OpenAI (+ optional Cohere) clients with automatic
    local fallbacks so workshop notebooks never crash if an API key is missing.

    Returns:
      (openai_client, cohere_client, local_reranker)
    """
    load_dotenv(find_dotenv())

    openai_client = None
    if os.getenv("OPENAI_API_KEY"):
        try:
            _client = OpenAI()
            _client.embeddings.create(input="ping", model="text-embedding-3-small")
            openai_client = _client
            print("OpenAI connected (text-embedding-3-small + gpt-4o-mini)")
        except Exception as e:
            print(f"OpenAI unavailable ({type(e).__name__}) — using local FastEmbed fallback.")
    else:
        print("OPENAI_API_KEY not set — using local FastEmbed fallback.")

    cohere_client = None
    local_reranker = None
    if require_cohere:
        if os.getenv("COHERE_API_KEY"):
            try:
                import cohere

                _co = cohere.Client(os.getenv("COHERE_API_KEY"))
                _co.rerank(query="test", documents=["test document"], model="rerank-english-v3.0", top_n=1)
                cohere_client = _co
                print("Cohere Rerank connected (rerank-english-v3.0)")
            except Exception as e:
                print(f"Cohere Rerank unavailable ({type(e).__name__}) — loading local CrossEncoder.")
        else:
            print("COHERE_API_KEY not set — loading local CrossEncoder.")

        if cohere_client is None:
            try:
                from sentence_transformers import CrossEncoder

                local_reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            except Exception as e:
                print(
                    f"Local CrossEncoder unavailable ({type(e).__name__}) — "
                    "continuing with Hybrid RRF ordering (no reranker)."
                )
                local_reranker = None

    return openai_client, cohere_client, local_reranker


def corpus_summary_table(chunks: List[Dict[str, Any]]) -> pd.DataFrame:
    """Return a crosstab DataFrame of chunk counts by source_type and domain."""
    df = pd.DataFrame(chunks)
    print(f"📚 Total documents: {df['title'].nunique()}  |  Total chunks: {len(df):,}\n")
    return pd.crosstab(df["source_type"], df["domain"], margins=True)


def format_points(points: Any) -> List[Dict[str, Any]]:
    """Convert Qdrant ScoredPoint results into flat dicts containing payload + score."""
    return [{**p.payload, "score": p.score} for p in points]


def make_bm25_encoder(bm25_model: SparseTextEmbedding) -> Callable[[str], models.SparseVector]:
    """Wrap FastEmbed BM25 into a clean `query -> models.SparseVector` callable."""
    def embed_query_bm25(query: str) -> models.SparseVector:
        return models.SparseVector(**next(bm25_model.query_embed(query)).as_object())

    return embed_query_bm25


def memoize_by_query(fn: Callable) -> Callable:
    """Cache function output by its first argument (`query`) to avoid duplicate LLM calls."""
    cache: Dict[str, Any] = {}

    @functools.wraps(fn)
    def wrapper(query: str, *args: Any, **kwargs: Any) -> Any:
        if query not in cache:
            cache[query] = fn(query, *args, **kwargs)
        return cache[query]

    return wrapper


def rule_based_filter(query: str) -> Dict[str, Optional[str]]:
    """Lightweight fallback filter parser when OpenAI is unavailable."""
    q_clean = re.sub(r"\(not [^)]+\)", "", query.lower())
    source_type, domain = None, None
    if "arxiv" in q_clean or "research paper" in q_clean:
        source_type = "arxiv"
    elif "technical report" in q_clean or "gpt-4 report" in q_clean:
        source_type = "report"
    elif "lilian weng" in q_clean or "blog" in q_clean:
        source_type = "blog"
    elif "wikipedia" in q_clean:
        source_type = "wikipedia"

    if "computer science" in q_clean:
        domain = "computer_science"
    elif "finance" in q_clean or "biological" in q_clean:
        domain = "science_finance"
    return {"source_type": source_type, "domain": domain}


def build_qdrant_filter(parsed: Dict[str, Optional[str]]) -> Optional[models.Filter]:
    """Convert a `{source_type, domain}` dict into a Qdrant `models.Filter` (or None)."""
    conditions = []
    if parsed.get("source_type") in VALID_SOURCES:
        conditions.append(
            models.FieldCondition(key="source_type", match=models.MatchValue(value=parsed["source_type"]))
        )
    if parsed.get("domain") in VALID_DOMAINS:
        conditions.append(
            models.FieldCondition(key="domain", match=models.MatchValue(value=parsed["domain"]))
        )
    return models.Filter(must=conditions) if conditions else None


def fuse_rrf(
    ranked_lists: List[List[Dict[str, Any]]],
    weights: Optional[List[float]] = None,
    top_k: int = 5,
    k: float = 60.0,
) -> List[Dict[str, Any]]:
    """Fuse multiple ranked chunk lists using weighted Reciprocal Rank Fusion (RRF)."""
    if weights is None:
        weights = [1.0] * len(ranked_lists)

    scores: Dict[int, float] = {}
    payloads: Dict[int, Dict[str, Any]] = {}
    for results, weight in zip(ranked_lists, weights):
        for rank, doc in enumerate(results, 1):
            cid = doc["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank)
            payloads[cid] = doc

    top_ids = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [{**payloads[cid], "score": scores[cid]} for cid in top_ids]


def rerank_documents(
    query: str,
    candidates: List[Dict[str, Any]],
    cohere_client: Any = None,
    local_reranker: Any = None,
    top_k: int = 5,
    model: str = "rerank-english-v3.0",
) -> List[Dict[str, Any]]:
    """
    Rerank candidate chunks using Cohere Rerank (with 429 retry backoff) or
    fall back automatically to a local CrossEncoder.
    """
    if not candidates:
        return []
    docs = [c["text"] for c in candidates]

    if cohere_client is not None:
        for attempt in range(4):
            try:
                resp = cohere_client.rerank(
                    query=query,
                    documents=docs,
                    model=model,
                    top_n=min(top_k, len(docs)),
                )
                return [{**candidates[r.index], "score": r.relevance_score} for r in resp.results]
            except Exception as e:
                if "429" in str(e) or "rate" in str(e).lower():
                    wait_s = 5 * (attempt + 1)
                    print(f"⏳ Cohere trial rate limit (429) — retrying in {wait_s}s...")
                    time.sleep(wait_s)
                else:
                    raise

    if local_reranker is not None:
        raw_scores = local_reranker.predict([(query, doc) for doc in docs])
        # Convert unbounded MS-MARCO logits to (0, 1) probabilities matching Cohere's scale
        probs = [float(1.0 / (1.0 + np.exp(-np.clip(float(s), -30.0, 30.0)))) for s in raw_scores]
        ranked = sorted(zip(candidates, probs), key=lambda x: x[1], reverse=True)[:top_k]
        return [{**doc, "score": s} for doc, s in ranked]

    return candidates[:top_k]


def generate_rag_answer(
    question: str,
    chunks: List[Dict[str, Any]],
    openai_client: Optional[OpenAI] = None,
    model: str = "gpt-4o-mini",
) -> str:
    """Generate a grounded RAG answer using the retrieved chunks (or print Top-1 offline)."""
    if not chunks:
        return "No relevant context retrieved."
    if openai_client is None:
        top = chunks[0]
        return f"[Top-1 Retrieved Chunk — {top['title']} ({top['source_type']})]:\n{top['text'][:350]}..."

    context = "\n\n".join(f"[{c['title']}] {c['text']}" for c in chunks)
    prompt = (
        "Answer the user question using ONLY the provided context. "
        "Cite the source title in square brackets like [Title] after each factual claim. "
        "If the context does not contain the answer, say 'I do not know based on the provided context.'\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    resp = openai_client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content


# ==============================================================================
# LIVE DATA-DRIVEN VISUALIZATIONS (replaces dense text & terminal dumps)
# ==============================================================================

_SOURCE_COLORS = {
    "wikipedia": "#3B82F6",  # blue
    "arxiv": "#8B5CF6",      # purple
    "blog": "#F59E0B",       # amber
    "report": "#EC4899",     # pink
}

_DOMAIN_COLORS = {
    "ai_ml": "#2563EB",
    "computer_science": "#10B981",
    "math_engineering": "#F59E0B",
    "science_finance": "#8B5CF6",
}

_DOMAIN_LABELS = {
    "ai_ml": "AI / ML",
    "computer_science": "Computer Science",
    "math_engineering": "Math & Engineering",
    "science_finance": "Science & Finance",
}


def _short_title(title: str, max_len: int = 30) -> str:
    return title if len(title) <= max_len else title[: max_len - 1] + "…"


def _draw_rank_card(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    rank: int,
    doc: Dict[str, Any],
    is_hit: bool,
    show_score: bool = True,
) -> None:
    """Draw a crisp rounded rank card inside a matplotlib axes."""
    fc = "#DCFCE7" if is_hit else "#F8FAFC"
    ec = "#16A34A" if is_hit else "#CBD5E1"
    lw = 2.0 if is_hit else 1.0

    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(box)

    src = doc.get("source_type", "?")
    src_color = _SOURCE_COLORS.get(src, "#64748B")
    badge = "HIT" if is_hit else f"#{rank}"
    badge_bg = "#16A34A" if is_hit else "#64748B"

    # Rank/HIT pill on left
    ax.text(
        x + 0.012, y + h * 0.52, f"#{rank}" + (" ✓" if is_hit else ""),
        fontsize=8.5, fontweight="bold", color="white",
        va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=badge_bg, edgecolor="none"),
    )

    # Title
    title_str = _short_title(doc.get("title", "Unknown"), 27)
    ax.text(
        x + 0.075, y + h * 0.68, title_str,
        fontsize=8.8, fontweight="bold" if is_hit else "normal",
        color="#0F172A", va="center", ha="left",
    )

    # Source tag + optional score on bottom line
    meta_str = f"{src}  ·  chunk #{doc.get('chunk_index', 0)}"
    if show_score and isinstance(doc.get("score"), (int, float)):
        meta_str += f"  ·  {doc['score']:.3f}"
    ax.text(
        x + 0.075, y + h * 0.28, meta_str,
        fontsize=7.5, color=src_color if not is_hit else "#15803D",
        va="center", ha="left",
    )


def plot_corpus_composition(chunks: List[Dict[str, Any]]) -> None:
    """Horizontal stacked bar chart of corpus chunks by source_type × domain."""
    df = pd.DataFrame(chunks)
    ct = pd.crosstab(df["source_type"], df["domain"])
    order = [s for s in ["wikipedia", "arxiv", "blog", "report"] if s in ct.index]
    ct = ct.loc[order]
    doc_counts = df.groupby("source_type")["title"].nunique().to_dict()

    fig, ax = plt.subplots(figsize=(11, 3.6))
    fig.patch.set_facecolor("white")

    y = np.arange(len(ct))
    left = np.zeros(len(ct))
    for dom in ["ai_ml", "math_engineering", "computer_science", "science_finance"]:
        if dom not in ct.columns:
            continue
        vals = ct[dom].values
        ax.barh(
            y, vals, left=left, height=0.58,
            color=_DOMAIN_COLORS[dom], label=_DOMAIN_LABELS[dom], edgecolor="white", linewidth=0.8,
        )
        for idx, v in enumerate(vals):
            if v >= 95:
                ax.text(
                    left[idx] + v / 2, y[idx], f"{v}",
                    ha="center", va="center", color="white", fontsize=8.5, fontweight="bold",
                )
        left += vals

    for idx, src in enumerate(ct.index):
        tot = int(left[idx])
        ndocs = doc_counts.get(src, 0)
        doc_word = "doc" if ndocs == 1 else "docs"
        ax.text(
            tot + 18, y[idx], f"{tot:,} chunks ({ndocs} {doc_word})",
            va="center", ha="left", fontsize=9, fontweight="bold", color="#1E293B",
        )

    pretty_y = {
        "wikipedia": "Wikipedia",
        "arxiv": "arXiv Papers",
        "blog": "Lilian Weng Blogs",
        "report": "GPT-4 Report",
    }
    ax.set_yticks(y)
    ax.set_yticklabels([pretty_y.get(s, s) for s in ct.index], fontsize=10, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, left.max() * 1.28)
    ax.set_xlabel("Number of 300-word Chunks", fontsize=9.5, color="#475569")
    ax.set_title(
        f"Workshop Knowledge Base: {df['title'].nunique()} Documents ({len(df):,} Chunks) Across Sources & Domains",
        fontsize=11.5, fontweight="bold", color="#0F172A", pad=10,
    )
    ax.legend(title="Domain", loc="lower right", frameon=True, fontsize=8.5, title_fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_rrf_fusion(
    query: str,
    dense_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
    hybrid_results: List[Dict[str, Any]],
    item: Dict[str, Any],
    top_n: int = 4,
) -> None:
    """3-column rank diagram: Dense | BM25 -> Hybrid RRF Merged."""
    fig, ax = plt.subplots(figsize=(14.2, 4.5))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    q_short = query if len(query) <= 95 else query[:94] + "…"
    ax.text(0.5, 0.96, f"Hybrid Search + RRF  |  \"{q_short}\"", ha="center", va="top",
            fontsize=11, fontweight="bold", color="#0F172A")

    cols = [
        ("Dense Search (Semantic)", 0.018, dense_results[:top_n], "#EFF6FF", "#2563EB"),
        ("BM25 Search (Keywords)", 0.348, bm25_results[:top_n], "#FFFBEB", "#D97706"),
        ("Hybrid RRF (Merged)", 0.692, hybrid_results[:top_n], "#F0FDF4", "#16A34A"),
    ]
    col_w = 0.288
    card_h = 0.145
    gap = 0.025
    start_y = 0.67

    hit_coords: Dict[int, Tuple[float, float]] = {}
    for c_idx, (header, x0, docs, hdr_bg, hdr_fg) in enumerate(cols):
        ax.text(
            x0 + col_w / 2, 0.855, header,
            ha="center", va="center", fontsize=9.8, fontweight="bold", color=hdr_fg,
            bbox=dict(boxstyle="round,pad=0.32", facecolor=hdr_bg, edgecolor=hdr_fg, linewidth=1.2),
        )
        for r_idx, doc in enumerate(docs):
            y0 = start_y - r_idx * (card_h + gap)
            hit = is_relevant_chunk(doc, item)
            _draw_rank_card(ax, x0, y0, col_w, card_h, r_idx + 1, doc, hit)
            if hit and c_idx not in hit_coords:
                hit_coords[c_idx] = (x0, y0 + card_h / 2)

    # Plus & arrow symbols between columns
    ax.text(0.325, 0.45, "+", fontsize=20, fontweight="bold", color="#64748B", ha="center", va="center")
    ax.annotate(
        "", xy=(0.688, 0.45), xytext=(0.648, 0.45),
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.4", color="#16A34A", lw=2.5),
    )

    # Highlight connecting arrow from BM25 hit to Hybrid hit if present
    if 1 in hit_coords and 2 in hit_coords:
        bx, by = hit_coords[1]
        hx, hy = hit_coords[2]
        ax.annotate(
            "", xy=(hx - 0.005, hy), xytext=(bx + col_w + 0.005, by),
            arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.35",
                            color="#16A34A", lw=2.2, linestyle="--", connectionstyle="arc3,rad=0.12"),
        )

    plt.tight_layout()
    plt.show()


def plot_filter_funnel(
    chunks: List[Dict[str, Any]],
    query: str,
    before_results: List[Dict[str, Any]],
    after_results: List[Dict[str, Any]],
    item: Dict[str, Any],
    filter_key: str = "source_type",
    filter_value: str = "arxiv",
) -> None:
    """Two-panel visual: search-space reduction bar (left) + Before vs After cards (right)."""
    total = len(chunks)
    kept = sum(1 for c in chunks if c.get(filter_key) == filter_value)
    pct_removed = (1 - kept / total) * 100

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 4.1),
        gridspec_kw={"width_ratios": [1.0, 1.85], "wspace": 0.14},
        layout="constrained",
    )
    fig.patch.set_facecolor("white")

    # Left panel: search-space funnel bar
    bars = ax1.barh(
        ["All Indexed\nChunks", f"Filtered:\n{filter_key}='{filter_value}'"],
        [total, kept],
        color=["#CBD5E1", "#8B5CF6"],
        height=0.48,
    )
    ax1.invert_yaxis()
    ax1.set_xlim(0, total * 1.25)
    ax1.set_title("Search Space Pre-Filtering", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax1.text(total + 25, 0, f"{total:,}", va="center", fontweight="bold", fontsize=9.5, color="#475569")
    ax1.text(kept + 25, 1, f"{kept:,}  (-{pct_removed:.0f}% noise)", va="center", fontweight="bold", fontsize=9.5, color="#6D28D9")
    ax1.spines[["top", "right", "bottom"]].set_visible(False)
    ax1.set_xticks([])

    # Right panel: Before vs After top-3 cards
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.0)
    ax2.axis("off")
    q_short = query if len(query) <= 78 else query[:77] + "…"
    ax2.text(0.5, 0.97, f"\"{q_short}\"", ha="center", va="top", fontsize=9.5, style="italic", color="#334155")

    ax2.text(0.23, 0.83, "Before Filter (Hybrid)", ha="center", va="center", fontsize=9.5, fontweight="bold",
             color="#B91C1C", bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEF2F2", edgecolor="#DC2626"))
    ax2.text(0.76, 0.83, f"After Filter ({filter_key}='{filter_value}')", ha="center", va="center", fontsize=9.5, fontweight="bold",
             color="#15803D", bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDF4", edgecolor="#16A34A"))

    for r_idx, doc in enumerate(before_results[:3]):
        _draw_rank_card(ax2, 0.018, 0.56 - r_idx * 0.24, 0.44, 0.19, r_idx + 1, doc, is_relevant_chunk(doc, item))
    for r_idx, doc in enumerate(after_results[:3]):
        _draw_rank_card(ax2, 0.53, 0.56 - r_idx * 0.24, 0.445, 0.19, r_idx + 1, doc, is_relevant_chunk(doc, item))

    ax2.annotate(
        "", xy=(0.515, 0.40), xytext=(0.472, 0.40),
        arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.35", color="#16A34A", lw=2.2),
    )

    plt.show()


def plot_query_expansion(
    query: str,
    rewrites: List[str],
    before_results: List[Dict[str, Any]],
    after_results: List[Dict[str, Any]],
    item: Dict[str, Any],
) -> None:
    """Visual fan-out: plain-English query -> LLM rewrites -> Before vs After top-3."""
    fig, ax = plt.subplots(figsize=(14, 4.7))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Top row: Original Query -> LLM Rewrites
    q_short = query if len(query) <= 68 else query[:67] + "…"
    ax.text(
        0.02, 0.86, f"User Query (Colloquial):\n\"{q_short}\"",
        fontsize=9, fontweight="bold", color="#1E3A8A", va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#EFF6FF", edgecolor="#2563EB", linewidth=1.3),
    )
    ax.annotate(
        "", xy=(0.50, 0.86), xytext=(0.44, 0.86),
        arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.35", color="#7C3AED", lw=2.2),
    )
    rw_lines = "\n".join(f"{i}. {_short_title(r, 56)}" for i, r in enumerate(rewrites[:2], 1))
    ax.text(
        0.51, 0.86, f"LLM Technical Rewrites (gpt-4o-mini):\n{rw_lines}",
        fontsize=8.8, color="#4C1D95", va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F5F3FF", edgecolor="#7C3AED", linewidth=1.3),
    )

    # Bottom row: Before vs After cards
    ax.text(0.24, 0.65, "Before Expansion (Top-3)", ha="center", va="center", fontsize=9.5, fontweight="bold",
            color="#B91C1C", bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#DC2626"))
    ax.text(0.75, 0.65, "After Multi-Query Expansion + RRF (Top-3)", ha="center", va="center", fontsize=9.5, fontweight="bold",
            color="#15803D", bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDF4", edgecolor="#16A34A"))

    for r_idx, doc in enumerate(before_results[:3]):
        _draw_rank_card(ax, 0.02, 0.42 - r_idx * 0.19, 0.44, 0.155, r_idx + 1, doc, is_relevant_chunk(doc, item))
    for r_idx, doc in enumerate(after_results[:3]):
        _draw_rank_card(ax, 0.53, 0.42 - r_idx * 0.19, 0.45, 0.155, r_idx + 1, doc, is_relevant_chunk(doc, item))

    ax.annotate(
        "", xy=(0.515, 0.30), xytext=(0.472, 0.30),
        arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.35", color="#16A34A", lw=2.2),
    )
    plt.tight_layout()
    plt.show()


def plot_rerank_shift(
    query: str,
    before_candidates: List[Dict[str, Any]],
    after_reranked: List[Dict[str, Any]],
    item: Dict[str, Any],
    max_before: int = 8,
    max_after: int = 5,
) -> None:
    """Rank-shift slopegraph showing RRF candidate ranks (left) vs Cohere Rerank ranks (right)."""
    before_list = before_candidates[:max_before]
    after_list = after_reranked[:max_after]
    after_rank_by_id = {d["chunk_id"]: idx + 1 for idx, d in enumerate(after_list)}
    before_rank_by_id = {d["chunk_id"]: idx + 1 for idx, d in enumerate(before_list)}

    # Ensure the winning hit from after_list is visible on the left even if ranked > max_before
    for d in after_list:
        if is_relevant_chunk(d, item) and d["chunk_id"] not in before_rank_by_id:
            orig_rank = next((i + 1 for i, c in enumerate(before_candidates) if c["chunk_id"] == d["chunk_id"]), None)
            if orig_rank is not None:
                before_list = before_list[:-1] + [d]
                before_rank_by_id[d["chunk_id"]] = orig_rank

    fig, ax = plt.subplots(figsize=(13.5, 4.8))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    q_short = query if len(query) <= 88 else query[:87] + "…"
    ax.text(0.5, 0.97, f"Cross-Encoder Rerank Shift  |  \"{q_short}\"",
            ha="center", va="top", fontsize=11, fontweight="bold", color="#0F172A")

    ax.text(0.18, 0.87, "Before Rerank (RRF Candidates)", ha="center", va="center", fontsize=9.5, fontweight="bold",
            color="#475569", bbox=dict(boxstyle="round,pad=0.28", facecolor="#F1F5F9", edgecolor="#94A3B8"))
    ax.text(0.81, 0.87, "After Cohere Rerank (Top-5)", ha="center", va="center", fontsize=9.5, fontweight="bold",
            color="#15803D", bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDF4", edgecolor="#16A34A"))

    left_y = np.linspace(0.75, 0.08, len(before_list))
    right_y = np.linspace(0.75, 0.25, len(after_list))

    left_pos = {}
    for idx, doc in enumerate(before_list):
        cid = doc["chunk_id"]
        rk = before_rank_by_id[cid]
        hit = is_relevant_chunk(doc, item)
        y = left_y[idx]
        left_pos[cid] = y
        fc = "#DCFCE7" if hit else "#F8FAFC"
        ec = "#16A34A" if hit else "#CBD5E1"
        label = f"#{rk}  {_short_title(doc['title'], 24)} (ch.{doc['chunk_index']})" + ("  ✓" if hit else "")
        ax.text(
            0.34, y, label, ha="right", va="center",
            fontsize=8.5, fontweight="bold" if hit else "normal",
            color="#15803D" if hit else "#334155",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=fc, edgecolor=ec, linewidth=1.8 if hit else 0.9),
        )

    right_pos = {}
    for idx, doc in enumerate(after_list):
        cid = doc["chunk_id"]
        hit = is_relevant_chunk(doc, item)
        y = right_y[idx]
        right_pos[cid] = y
        fc = "#DCFCE7" if hit else "#F8FAFC"
        ec = "#16A34A" if hit else "#CBD5E1"
        sc = doc.get("score", 0.0)
        label = f"#{idx+1}  {_short_title(doc['title'], 24)} (score={sc:.3f})" + ("  ✓ HIT" if hit else "")
        ax.text(
            0.64, y, label, ha="left", va="center",
            fontsize=8.8, fontweight="bold" if hit else "normal",
            color="#15803D" if hit else "#334155",
            bbox=dict(boxstyle="round,pad=0.30", facecolor=fc, edgecolor=ec, linewidth=2.0 if hit else 0.9),
        )

    # Connecting slope lines
    for doc in after_list:
        cid = doc["chunk_id"]
        if cid in left_pos:
            hit = is_relevant_chunk(doc, item)
            ax.annotate(
                "", xy=(0.632, right_pos[cid]), xytext=(0.352, left_pos[cid]),
                arrowprops=dict(
                    arrowstyle="->,head_width=0.28,head_length=0.35" if hit else "-",
                    color="#16A34A" if hit else "#CBD5E1",
                    lw=2.8 if hit else 1.2,
                    alpha=1.0 if hit else 0.7,
                ),
            )
            if hit:
                old_rk = before_rank_by_id[cid]
                new_rk = after_rank_by_id[cid]
                mid_y = (left_pos[cid] + right_pos[cid]) / 2 + 0.04
                ax.text(
                    0.49, mid_y, f"Rank #{old_rk} → #{new_rk}!",
                    ha="center", va="center", fontsize=9, fontweight="bold", color="#15803D",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#DCFCE7", edgecolor="#16A34A"),
                )

    plt.tight_layout()
    plt.show()



def display_challenge_card(
    challenge_title: str,
    query: str,
    retrieved_chunks: List[Dict[str, Any]],
    item: Optional[Dict[str, Any]],
    answer: str,
    why_failed: str = "",
    next_fix: str = "",
    buried_rank: Optional[int] = None,
) -> None:
    """
    Render a crisp, visual Naive RAG failure card in JupyterLab showing:
      - User query + Expected Answer
      - Top-3 retrieved chunks (with source pills & ✓ / ✗ badges)
      - Generated Naive RAG answer
      - Why Naive RAG struggled -> Which Advanced RAG technique fixes it
    """
    if not _in_notebook():
        print(f"=== {challenge_title} ===\nQ: {query}\nAnswer: {answer}\nFix: {next_fix}\n")
        return

    from IPython.display import HTML, display

    chunk_rows = ""
    any_hit = False
    for rank, doc in enumerate(retrieved_chunks[:3], 1):
        hit = is_relevant_chunk(doc, item) if item is not None else True
        if hit:
            any_hit = True
        bg = "#F0FDF4" if hit else "#F8FAFC"
        border = "#86EFAC" if hit else "#E2E8F0"
        badge_bg = "#16A34A" if hit else "#DC2626"
        badge_txt = f"#{rank} ✓" if hit else f"#{rank} ✗"
        src = doc.get("source_type", "?")
        src_color = _SOURCE_COLORS.get(src, "#64748B")
        score = doc.get("score")
        score_str = f" · score {score:.3f}" if isinstance(score, (int, float)) else ""
        snippet = html.escape(_short_title(doc.get("text", "").replace("\n", " "), 120))
        chunk_rows += f"""
        <div style="background:{bg};border:1px solid {border};border-radius:7px;
                    padding:8px 10px;margin:5px 0;">
          <div style="display:flex;align-items:center;gap:8px;margin-bottom:3px;flex-wrap:wrap;">
            <span style="background:{badge_bg};color:white;font-size:11px;font-weight:700;
                         padding:1px 7px;border-radius:999px;">{badge_txt}</span>
            <strong style="font-size:12.5px;color:#0F172A;">{html.escape(_short_title(doc.get('title', 'Unknown'), 44))}</strong>
            <span style="font-size:11px;font-weight:600;color:{src_color};">[{src} · chunk #{doc.get('chunk_index', 0)}{score_str}]</span>
          </div>
          <div style="font-size:11.8px;color:#475569;line-height:1.35;">"{snippet}"</div>
        </div>
        """

    buried_note = ""
    if not any_hit and buried_rank is not None:
        buried_note = (
            f'<div style="font-size:11.8px;color:#B45309;background:#FFFBEB;'
            f'border:1px solid #FDE68A;border-radius:6px;padding:6px 10px;margin-top:6px;">'
            f'🔎 The true answer chunk WAS in the database — buried way down at <strong>rank #{buried_rank}</strong> (outside Top-3)!</div>'
        )
    elif not any_hit and item is not None:
        buried_note = (
            '<div style="font-size:11.8px;color:#B91C1C;background:#FEF2F2;'
            'border:1px solid #FECACA;border-radius:6px;padding:6px 10px;margin-top:6px;">'
            '🔎 The true answer chunk wasn\'t even in the Top-20 dense results!</div>'
        )

    ans_bg = "#F0FDF4" if any_hit else "#FEF2F2"
    ans_border = "#BBF7D0" if any_hit else "#FECACA"
    ans_hdr_color = "#15803D" if any_hit else "#B91C1C"
    ans_hdr = "✅ Naive RAG Answer" if any_hit else "❌ Naive RAG Answer (Failed)"

    gt_line = ""
    if item and item.get("reference_answer"):
        gt_line = f"""
        <div style="font-size:12px;color:#475569;margin-top:3px;">
          <strong>Expected Answer:</strong> {html.escape(item['reference_answer'])}
        </div>
        """

    footer = ""
    if why_failed or next_fix:
        footer = f"""
        <div style="margin-top:12px;padding-top:10px;border-top:1px solid #E2E8F0;
                    display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
          <div style="font-size:12.5px;color:#334155;"><strong>Why it broke:</strong> {html.escape(why_failed)}</div>
          <span style="background:#EFF6FF;color:#1D4ED8;border:1px solid #BFDBFE;
                       font-size:12px;font-weight:700;padding:4px 10px;border-radius:999px;">
            → Fix in Notebook 3: {html.escape(next_fix)}
          </span>
        </div>
        """

    card = f"""
    <div style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
                background:#FFFFFF;border:1px solid #CBD5E1;border-radius:10px;
                padding:15px 17px;margin:6px 0;max-width:960px;color:#0F172A;">
      <div style="font-size:14.5px;font-weight:700;color:#0F172A;margin-bottom:4px;">
        {html.escape(challenge_title)}
      </div>
      <div style="font-size:13px;color:#1E293B;background:#F1F5F9;border-radius:6px;
                  padding:7px 10px;margin-bottom:8px;">
        <strong>Query:</strong> "{html.escape(query)}"
        {gt_line}
      </div>
      <div style="font-size:11.5px;font-weight:700;color:#64748B;text-transform:uppercase;
                  letter-spacing:0.4px;margin-bottom:4px;">Top-3 Chunks Retrieved by Naive Dense Search</div>
      {chunk_rows}
      {buried_note}
      <div style="background:{ans_bg};border:1px solid {ans_border};border-radius:7px;
                  padding:10px 12px;margin-top:10px;">
        <div style="font-size:11.5px;font-weight:700;color:{ans_hdr_color};
                    text-transform:uppercase;margin-bottom:4px;">{ans_hdr}</div>
        <div style="font-size:13px;color:#1E293B;line-height:1.45;">{html.escape(answer)}</div>
      </div>
      {footer}
    </div>
    """
    display(HTML(card))


def find_true_rank(results: List[Dict[str, Any]], item: Dict[str, Any]) -> Optional[int]:
    """Return 1-indexed rank of first relevant chunk in `results` (or None)."""
    for idx, doc in enumerate(results, 1):
        if is_relevant_chunk(doc, item):
            return idx
    return None


def plot_naive_failure_summary(stage0: Dict[str, Any], target_pct: float = 90.0) -> None:
    """Clean horizontal bar chart showing where Naive RAG falls short vs a production target."""
    cats = list(CATEGORY_LABELS.keys())
    labels = [CATEGORY_LABELS[c] for c in cats]
    vals = [stage0["by_category"].get(c, 0.0) * 100 for c in cats]
    colors = [_score_color(v)[0] for v in vals]

    fig, ax = plt.subplots(figsize=(10.5, 3.6), layout="constrained")
    fig.patch.set_facecolor("white")

    y = np.arange(len(cats))
    ax.barh(y, vals, height=0.55, color=colors, edgecolor="white")
    ax.axvline(target_pct, color="#2563EB", linestyle="--", linewidth=1.8, label=f"Production Target ({target_pct:.0f}%)")

    for i, v in enumerate(vals):
        ax.text(v + 2.0, y[i], f"{v:.0f}%", va="center", ha="left", fontsize=10, fontweight="bold", color=colors[i])

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10, fontweight="bold", color="#1E293B")
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Naive RAG Hit@3 (%)", fontsize=9.5, color="#475569")
    ax.set_title(
        f"Where Naive RAG Breaks on 66 Docs  (Overall Hit@1: {stage0['Hit@1']*100:.1f}%  |  Hit@3: {stage0['Hit@3']*100:.1f}%)",
        fontsize=11.5, fontweight="bold", color="#0F172A",
    )
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    plt.show()

_CATEGORY_DIAGNOSIS: Dict[str, Tuple[str, str, str]] = {
    "exact_term": (
        "Challenge 1 — Exact Names, Acronyms & Numbers",
        "Dense embeddings compress rare names and exact identifiers into generic topic vectors.",
        "Hybrid Search (Dense + BM25 + RRF)",
    ),
    "metadata_scoped": (
        "Challenge 2 — Cross-Source & Cross-Domain Collisions",
        "Vector search ignores source/domain constraints and lets overlapping articles crowd out Top-3.",
        "Metadata Filtering",
    ),
    "vocabulary_mismatch": (
        "Challenge 3 — Vocabulary Mismatch",
        "Plain-English phrasing misses the canonical terminology used inside the knowledge base.",
        "Query Expansion",
    ),
    "nuanced_ranking": (
        "Challenge 4 — Needle in a Long Document",
        "Bi-encoder similarity retrieves broad chunks from the same topic instead of the exact answering chunk.",
        "Cross-Encoder Reranking",
    ),
}


def run_challenge_demo(
    item: Dict[str, Any],
    search_fn: Callable[..., List[Dict[str, Any]]],
    openai_client: Optional[OpenAI] = None,
    title: Optional[str] = None,
) -> None:
    """
    Run Naive RAG on a single benchmark item and render its visual diagnosis card.
    Keeps workshop notebook cells to 1-2 clean lines without staged boilerplate.
    """
    query = item["question"]
    top20 = search_fn(query, limit=20)
    top3 = top20[:3]
    answer = generate_rag_answer(query, top3, openai_client)

    cat = item.get("category", "")
    default_title, why_failed, next_fix = _CATEGORY_DIAGNOSIS.get(cat, ("Query Check", "", ""))
    card_title = title or default_title
    hit_in_top3 = any(is_relevant_chunk(doc, item) for doc in top3)

    display_challenge_card(
        challenge_title=card_title,
        query=query,
        retrieved_chunks=top3,
        item=item,
        answer=answer,
        why_failed="" if hit_in_top3 else why_failed,
        next_fix="" if hit_in_top3 else next_fix,
        buried_rank=find_true_rank(top20, item),
    )

# ==============================================================================
# NOTEBOOK 1 (NAIVE RAG) HELPERS — keep ingestion/retrieval transparent, outputs crisp
# ==============================================================================


def load_wiki_articles(
    data_dir: str | Path = "../data/wiki_articles",
    titles: Optional[List[str]] = None,
) -> List[Dict[str, str]]:
    """Load pre-cleaned Wikipedia text articles from `data/wiki_articles/`."""
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Wiki articles directory not found: {data_path.resolve()}")

    wanted = set(titles) if titles else None
    articles = []
    for txt_file in sorted(data_path.glob("*.txt")):
        title = txt_file.stem.replace("_", " ")
        if wanted and title not in wanted:
            continue
        articles.append(
            {
                "title": title,
                "url": f"https://en.wikipedia.org/wiki/{txt_file.stem}",
                "content": txt_file.read_text(encoding="utf-8"),
            }
        )
    return articles


def display_retrieved_chunks(query: str, chunks: List[Dict[str, Any]]) -> None:
    """Render retrieved Naive RAG chunks as clean, readable HTML cards in JupyterLab."""
    if not _in_notebook():
        print(f"Query: {query}")
        for i, c in enumerate(chunks, 1):
            print(f"  #{i} [{c.get('title')}] {c.get('text', '')[:160]}...")
        return

    from IPython.display import HTML, display

    rows = ""
    for rank, c in enumerate(chunks, 1):
        title = html.escape(c.get("title", "Unknown"))
        score = c.get("score")
        score_str = f" · cosine similarity {score:.3f}" if isinstance(score, (int, float)) else ""
        ch_idx = c.get("chunk_index")
        idx_str = f" · chunk #{ch_idx}" if ch_idx is not None else ""
        snippet = html.escape(_short_title(c.get("text", "").replace("\n", " "), 240))
        rows += f"""
        <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:7px;
                    padding:9px 11px;margin:6px 0;">
          <div style="display:flex;align-items:center;gap:8px;margin-bottom:4px;">
            <span style="background:#2563EB;color:white;font-size:11px;font-weight:700;
                         padding:1px 7px;border-radius:999px;">#{rank}</span>
            <strong style="font-size:12.5px;color:#0F172A;">{title}</strong>
            <span style="font-size:11px;color:#64748B;">{idx_str}{score_str}</span>
          </div>
          <div style="font-size:12px;color:#334155;line-height:1.4;">"{snippet}"</div>
        </div>
        """

    card = f"""
    <div style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
                background:#FFFFFF;border:1px solid #CBD5E1;border-radius:10px;
                padding:14px 16px;margin:6px 0;max-width:960px;color:#0F172A;">
      <div style="font-size:13px;color:#1E293B;background:#EFF6FF;border:1px solid #BFDBFE;
                  border-radius:6px;padding:7px 10px;margin-bottom:8px;">
        <strong>🔍 Query:</strong> "{html.escape(query)}"
      </div>
      <div style="font-size:11.5px;font-weight:700;color:#64748B;text-transform:uppercase;
                  letter-spacing:0.4px;margin-bottom:4px;">Top-{len(chunks)} Retrieved Chunks</div>
      {rows}
    </div>
    """
    display(HTML(card))


def display_qa_card(
    question: str,
    answer: str,
    sources: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Render a clean Q&A card showing Question, Grounded Answer, and retrieved source pills."""
    if not _in_notebook():
        print(f"Q: {question}\nA: {answer}\n")
        return

    from IPython.display import HTML, display

    src_html = ""
    if sources:
        pills = "".join(
            f'<span style="background:#F1F5F9;border:1px solid #CBD5E1;color:#334155;'
            f'font-size:11px;font-weight:600;padding:2px 8px;border-radius:999px;">'
            f'{html.escape(s.get("title", "Unknown"))} (ch.{s.get("chunk_index", "?")})</span>'
            for s in sources
        )
        src_html = f"""
        <div style="margin-top:10px;padding-top:8px;border-top:1px solid #E2E8F0;
                    display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <span style="font-size:11.5px;font-weight:700;color:#64748B;">Sources:</span>
          {pills}
        </div>
        """

    card = f"""
    <div style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
                background:#FFFFFF;border:1px solid #CBD5E1;border-radius:10px;
                padding:15px 17px;margin:6px 0;max-width:960px;color:#0F172A;">
      <div style="font-size:13.5px;font-weight:700;color:#0F172A;margin-bottom:8px;">
        ❓ {html.escape(question)}
      </div>
      <div style="background:#F0FDF4;border:1px solid #BBF7D0;border-radius:7px;
                  padding:11px 13px;font-size:13.5px;color:#1E293B;line-height:1.5;">
        {html.escape(answer)}
      </div>
      {src_html}
    </div>
    """
    display(HTML(card))

def plot_chunking_window(
    article: Dict[str, str],
    chunk_size: int = 300,
    overlap: int = 50,
    num_chunks: int = 4,
) -> None:
    """Visualize sliding-window chunking and overlap zones on a real article."""
    words = article["content"].split()
    step = chunk_size - overlap
    n = min(num_chunks, max(1, (len(words) - overlap) // step))

    fig, ax = plt.subplots(figsize=(11.5, 3.6), layout="constrained")
    fig.patch.set_facecolor("white")

    for i in range(n):
        start = i * step
        end = min(start + chunk_size, len(words))
        ax.barh(i, end - start, left=start, height=0.52, color="#DBEAFE", edgecolor="#2563EB", linewidth=1.4)

    for i in range(n - 1):
        ov_start = (i + 1) * step
        ov_end = min(i * step + chunk_size, len(words))
        ax.barh(i, ov_end - ov_start, left=ov_start, height=0.52, color="#FDE68A", edgecolor="#D97706", linewidth=1.4)
        ax.barh(i + 1, ov_end - ov_start, left=ov_start, height=0.52, color="#FDE68A", edgecolor="#D97706", linewidth=1.4)
        if i == 0:
            ax.annotate(
                f"{overlap}-word overlap\n(preserves boundary context)",
                xy=(ov_start + (ov_end - ov_start) / 2, 0.28),
                xytext=(ov_end + 45, 0.05),
                fontsize=8.5, fontweight="bold", color="#B45309",
                arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.5),
            )

    for i in range(n):
        start = i * step
        end = min(start + chunk_size, len(words))
        ax.text(
            start + (end - start) / 2, i,
            f"Chunk {i}  (words {start}–{end})",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1E3A8A",
        )

    overlap_sample = " ".join(words[step : step + 18]) + "…"
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"Chunk {i}" for i in range(n)], fontsize=9.5, fontweight="bold", color="#1E293B")
    ax.invert_yaxis()
    ax.set_xlabel(
        f'Word Position in "{article["title"]}"  |  Overlap 0↔1 starts: "{overlap_sample}"',
        fontsize=8.8, color="#475569",
    )
    ax.set_title(
        f"Sliding-Window Chunking (chunk_size={chunk_size}, overlap={overlap}) — {len(words):,} words total",
        fontsize=11, fontweight="bold", color="#0F172A",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    plt.show()


def plot_embedding_space(
    embeddings: List[List[float]],
    chunks: List[Dict[str, Any]],
    query: str,
    query_vector: List[float],
    top_indices: List[int],
) -> None:
    """2D PCA map of chunk embeddings, the live query star, and its Top-K nearest neighbors."""
    from sklearn.decomposition import PCA

    mat = np.vstack([np.asarray(embeddings, dtype=np.float64), np.asarray(query_vector, dtype=np.float64)])
    coords = PCA(n_components=2, svd_solver="full").fit_transform(mat)
    doc_xy = coords[:-1]
    q_xy = coords[-1]

    titles = sorted({c["title"] for c in chunks})
    palette = ["#2563EB", "#F59E0B", "#8B5CF6", "#10B981"]
    color_map = {t: palette[i % len(palette)] for i, t in enumerate(titles)}

    fig, ax = plt.subplots(figsize=(10.5, 4.8), layout="constrained")
    fig.patch.set_facecolor("white")

    for t in titles:
        idx = [i for i, c in enumerate(chunks) if c["title"] == t]
        ax.scatter(
            doc_xy[idx, 0], doc_xy[idx, 1],
            s=58, alpha=0.55, color=color_map[t], edgecolors="white", linewidth=0.6,
            label=f"{t} ({len(idx)} chunks)",
        )

    # Highlight top-k retrieved chunks + lines from query
    for rank, ci in enumerate(top_indices, 1):
        ax.plot(
            [q_xy[0], doc_xy[ci, 0]], [q_xy[1], doc_xy[ci, 1]],
            linestyle="--", color="#16A34A", linewidth=1.6, alpha=0.85, zorder=3,
        )
        ax.scatter(
            doc_xy[ci, 0], doc_xy[ci, 1],
            s=140, facecolor="#DCFCE7", edgecolor="#16A34A", linewidth=2.2, zorder=4,
            label="Retrieved Top-K" if rank == 1 else None,
        )
        ax.annotate(
            f"#{rank} (ch.{chunks[ci]['chunk_index']})",
            (doc_xy[ci, 0], doc_xy[ci, 1]),
            textcoords="offset points", xytext=(8, 5),
            fontsize=8.5, fontweight="bold", color="#15803D",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#16A34A", alpha=0.9),
            zorder=5,
        )

    # Query star
    ax.scatter(
        q_xy[0], q_xy[1], marker="*", s=340, color="#DC2626", edgecolors="white", linewidth=1.0,
        zorder=6, label="User Query",
    )

    q_short = query if len(query) <= 78 else query[:77] + "…"
    ax.set_title(f'Vector Search in 2D Embedding Space (PCA)  |  "{q_short}"', fontsize=11, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Semantic Dimension 1 (PCA)", fontsize=9, color="#64748B")
    ax.set_ylabel("Semantic Dimension 2 (PCA)", fontsize=9, color="#64748B")
    ax.legend(loc="best", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.25)
    plt.show()


def plot_similarity_crowding(
    query: str,
    top_results: List[Dict[str, Any]],
    item: Dict[str, Any],
    top_k_cutoff: int = 3,
) -> None:
    """Visualize cosine-similarity flattening across Top-15 results on a crowded corpus."""
    docs = top_results[:15]
    scores = [d["score"] for d in docs]
    hits = [is_relevant_chunk(d, item) for d in docs]
    ranks = np.arange(1, len(docs) + 1)
    colors = ["#16A34A" if h else ("#EF4444" if i < top_k_cutoff else "#CBD5E1") for i, h in enumerate(hits)]

    fig, ax = plt.subplots(figsize=(11.5, 3.8), layout="constrained")
    fig.patch.set_facecolor("white")

    ax.bar(ranks, scores, color=colors, width=0.68, edgecolor="white")
    ax.axvline(top_k_cutoff + 0.5, color="#DC2626", linestyle="--", linewidth=1.8)
    ax.text(
        top_k_cutoff + 0.65, max(scores) * 0.99,
        "Top-3 sent to LLM\n(misses the answer!)",
        fontsize=8.8, fontweight="bold", color="#B91C1C", va="top",
    )

    spread = scores[0] - scores[-1]
    for i, (rk, sc, h) in enumerate(zip(ranks, scores, hits)):
        if h:
            ax.annotate(
                f"True answer\n(Rank #{rk}, {sc:.3f})",
                xy=(rk, sc), xytext=(rk, sc + 0.045),
                ha="center", fontsize=8.8, fontweight="bold", color="#15803D",
                arrowprops=dict(arrowstyle="->", color="#16A34A", lw=1.8),
            )

    q_short = query if len(query) <= 78 else query[:77] + "…"
    ax.set_title(
        f'Cosine Similarity Crowding (Top-15 Spread = Only {spread:.3f})  |  "{q_short}"',
        fontsize=10.8, fontweight="bold", color="#0F172A",
    )
    ax.set_xlabel("Dense Retrieval Rank", fontsize=9.5, color="#475569")
    ax.set_ylabel("Cosine Similarity", fontsize=9.5, color="#475569")
    ax.set_xticks(ranks)
    ax.set_ylim(max(0.0, min(scores) - 0.08), min(1.0, max(scores) + 0.11))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    plt.show()

def compare_chunk_sizes(
    articles: List[Dict[str, str]],
    query: str,
    openai_client: OpenAI,
    sizes: Tuple[int, ...] = (60, 300, 1000),
    embedding_model: str = "text-embedding-3-small",
) -> None:
    """
    Hands-on "Break It Yourself" chunk-size experiment on a small article set.
    Plots Index Size, Top-1 Cosine Score, and Context Words Sent to LLM across chunk sizes,
    plus shows the Top-1 snippet retrieved for each setting.
    """
    q_vec = np.asarray(
        openai_client.embeddings.create(input=query, model=embedding_model).data[0].embedding,
        dtype=np.float64,
    )
    q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-12)

    results = []
    for sz in sizes:
        overlap = max(10, sz // 6)
        chunk_texts, chunk_titles = [], []
        for a in articles:
            for ch in chunk_text(a["content"], chunk_size=sz, overlap=overlap):
                chunk_texts.append(ch)
                chunk_titles.append(a["title"])

        # Embed in batches of 200
        vecs = []
        for i in range(0, len(chunk_texts), 200):
            batch = [t.replace("\n", " ") for t in chunk_texts[i : i + 200]]
            resp = openai_client.embeddings.create(input=batch, model=embedding_model)
            vecs.extend([d.embedding for d in resp.data])
        mat = np.asarray(vecs, dtype=np.float64)
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
        sims = np.sum((mat / norms) * q_vec, axis=1)
        top_idx = np.argsort(sims)[::-1][:3]

        results.append(
            {
                "size": sz,
                "n_chunks": len(chunk_texts),
                "top1_score": float(sims[top_idx[0]]),
                "prompt_words": sum(len(chunk_texts[i].split()) for i in top_idx),
                "top1_title": chunk_titles[top_idx[0]],
                "top1_text": chunk_texts[top_idx[0]],
            }
        )

    # 3-panel tradeoff chart
    labels = [f"{r['size']} words" for r in results]
    x = np.arange(len(results))
    colors = ["#F59E0B", "#16A34A", "#64748B"][: len(results)]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6), layout="constrained")
    fig.patch.set_facecolor("white")

    panels = [
        ("Index Size (# of Chunks)", [r["n_chunks"] for r in results], "{:,}"),
        ("Top-1 Cosine Similarity", [r["top1_score"] for r in results], "{:.3f}"),
        ("Top-3 Context Sent to LLM (Words)", [r["prompt_words"] for r in results], "{:,}"),
    ]
    for ax, (title, vals, fmt) in zip(axes, panels):
        bars = ax.bar(x, vals, color=colors, width=0.52, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.03,
                fmt.format(v),
                ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F172A",
            )
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F172A")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold", color="#1E293B")
        ax.set_ylim(0, max(vals) * 1.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle(f'Chunk Size Tradeoff  |  "{_short_title(query, 82)}"', fontsize=11.5, fontweight="bold", color="#0F172A")
    plt.show()

    if _in_notebook():
        from IPython.display import HTML, display

        cols_html = ""
        for r, col in zip(results, colors):
            cols_html += f"""
            <div style="flex:1;min-width:240px;background:#F8FAFC;border:1px solid #CBD5E1;
                        border-top:3px solid {col};border-radius:8px;padding:10px 12px;">
              <div style="font-size:12.5px;font-weight:700;color:#0F172A;margin-bottom:4px;">
                chunk_size = {r['size']}  ({r['top1_score']:.3f})
              </div>
              <div style="font-size:11.5px;color:#475569;line-height:1.4;">
                "{html.escape(_short_title(r['top1_text'], 220))}"
              </div>
            </div>
            """
        display(HTML(f'<div style="display:flex;gap:10px;flex-wrap:wrap;max-width:960px;margin-top:6px;">{cols_html}</div>'))
