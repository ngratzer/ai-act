"""Configuration from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    es_url: str = os.environ.get("ES_URL", "http://localhost:9200")
    es_index: str = os.environ.get("ES_INDEX", "eurlex")
    es_api_key: str | None = os.environ.get("ES_API_KEY") or None
    mistral_api_key: str | None = os.environ.get("MISTRAL_API_KEY") or None
    mistral_embed_model: str = os.environ.get("MISTRAL_EMBED_MODEL", "mistral-embed")
    embedding_dims: int = int(os.environ.get("EMBEDDING_DIMS", "1024"))
    analyzer: str = os.environ.get("ES_ANALYZER", "standard")
    user_agent: str = os.environ.get(
        "EURLEX_USER_AGENT",
        "eurlex-search/0.1 (self-hosted document search)",
    )
    fetch_lang: str = os.environ.get("EURLEX_LANG", "DE")
    chunk_chars: int = int(os.environ.get("CHUNK_CHARS", "1200"))
    chunk_overlap: int = int(os.environ.get("CHUNK_OVERLAP", "150"))
    rrf_k: int = int(os.environ.get("RRF_K", "60"))
    request_timeout: float = float(os.environ.get("HTTP_TIMEOUT", "60"))
