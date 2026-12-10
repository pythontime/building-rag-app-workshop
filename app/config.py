"""Typed application configuration loaded from `.env`."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    cohere_api_key: str = os.getenv("COHERE_API_KEY", "")
    langfuse_public_key: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    langfuse_secret_key: str = os.getenv("LANGFUSE_SECRET_KEY", "")
    langfuse_host: str = os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or "https://cloud.langfuse.com"

    chat_model: str = os.getenv("RAG_CHAT_MODEL", "gpt-4o-mini")
    embedding_model: str = os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small")
    rerank_model: str = os.getenv("RAG_RERANK_MODEL", "rerank-english-v3.0")

    data_dir: Path = PROJECT_ROOT / "data" / "extended_wiki_articles"
    eval_path: Path = PROJECT_ROOT / "data" / "advanced_rag_eval.json"
    cache_path: Path = PROJECT_ROOT / "data" / ".cache" / "advanced_rag_dense_embeddings.npz"

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


def get_settings() -> Settings:
    return Settings()
