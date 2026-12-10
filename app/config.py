"""Typed application configuration loaded dynamically from `.env` / environment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    cohere_api_key: str = field(default_factory=lambda: os.getenv("COHERE_API_KEY", ""))
    langfuse_public_key: str = field(default_factory=lambda: os.getenv("LANGFUSE_PUBLIC_KEY", ""))
    langfuse_secret_key: str = field(default_factory=lambda: os.getenv("LANGFUSE_SECRET_KEY", ""))
    langfuse_host: str = field(
        default_factory=lambda: (
            os.getenv("LANGFUSE_HOST")
            or os.getenv("LANGFUSE_BASE_URL")
            or "https://cloud.langfuse.com"
        )
    )

    chat_model: str = field(default_factory=lambda: os.getenv("RAG_CHAT_MODEL", "gpt-4o-mini"))
    embedding_model: str = field(default_factory=lambda: os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small"))
    rerank_model: str = field(default_factory=lambda: os.getenv("RAG_RERANK_MODEL", "rerank-english-v3.0"))
    use_llm_guardrail: bool = field(default_factory=lambda: _env_bool("RAG_USE_LLM_GUARDRAIL", default=False))

    data_dir: Path = PROJECT_ROOT / "data" / "extended_wiki_articles"
    eval_path: Path = PROJECT_ROOT / "data" / "advanced_rag_eval.json"
    cache_path: Path = PROJECT_ROOT / "data" / ".cache" / "advanced_rag_dense_embeddings.npz"

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


def get_settings() -> Settings:
    return Settings()
