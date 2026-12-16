"""Application settings loaded from environment variables / root .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_ENV_PATH = ROOT_DIR / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Google Gemini ($0 Free Tier) ---
    gemini_api_key: str = Field(default="")
    gemini_synthesis_model: str = Field(default="gemini-2.5-flash")
    gemini_embedding_model: str = Field(default="gemini-embedding-2")
    gemini_embedding_dim: int = Field(default=768)

    # --- Groq ($0 Free Tier - OpenAI OSS family) ---
    groq_api_key: str = Field(default="")
    groq_fast_model: str = Field(default="openai/gpt-oss-120b")
    groq_small_model: str = Field(default="openai/gpt-oss-20b")

    # --- Embedding & Jina Cross-Encoder Reranker ($0 Free Tier) ---
    embedding_provider: str = Field(default="jina")
    jina_api_key: str = Field(default="")
    jina_embedding_model: str = Field(default="jina-embeddings-v3")
    jina_rerank_model: str = Field(default="jina-reranker-v2-base-multilingual")
    embedding_dim: int = Field(default=768)

    # --- Qdrant Cloud ($0 Free Tier) ---
    qdrant_url: str = Field(default="")
    qdrant_api_key: str = Field(default="")
    qdrant_collection_naive: str = Field(default="arxiv_naive")
    qdrant_collection_advanced: str = Field(default="arxiv_advanced")
    qdrant_collection_cache: str = Field(default="semantic_cache")

    # --- Langfuse Cloud ($0 Free Tier) ---
    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: str = Field(default="")
    langfuse_host: str = Field(default="https://us.cloud.langfuse.com")

    # --- Runtime, Cache & Guardrails ---
    corpus_version: str = Field(default="v1.0-45papers")
    semantic_cache_threshold: float = Field(default=0.96)
    semantic_cache_ttl_seconds: int = Field(default=604800)
    l1_cache_maxsize: int = Field(default=200)
    l1_cache_ttl_seconds: int = Field(default=3600)
    cors_origins: str = Field(default="http://localhost:5173")
    rate_limit_per_minute: int = Field(default=15)
    max_query_chars: int = Field(default=1200)
    max_retries: int = Field(default=1)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
