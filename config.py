"""Centralised configuration loaded from environment variables.

Load order:
    1. .env file in the project root (via python-dotenv)
    2. Shell environment variables (override .env)

Call load_config() once at application startup.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class Config:
    # Vector store selection
    vector_store: str = "pinecone"       # "pinecone" | "pgvector"

    # Shared
    vector_dim: int = 384                # Must match embedding model output

    # Pinecone
    pinecone_api_key: str = ""
    pinecone_index: str = "rag-demo"
    pinecone_namespace: str = ""

    # pgvector
    database_url: str = ""
    pg_table_name: str = "chunks"

    # Embeddings
    embedding_provider: str = "sentence-transformers"
    openai_api_key: str = ""
    openai_embedding_model: str = "text-embedding-3-small"
    sentence_transformer_model: str = "all-MiniLM-L6-v2"

    # Generation LLM
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    anthropic_api_key: str = ""

    # Retrieval
    top_k: int = 5

    # Ingestion
    data_dir: str = "data"
    chunk_size: int = 512
    chunk_overlap: int = 64


def _load_env_file(env_path: Path) -> None:
    """Minimal .env loader — no external dependency needed."""
    if not env_path.exists():
        return
    with open(env_path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"')
            os.environ.setdefault(key, value)


def load_config() -> "Config":
    """Load configuration from .env file and environment variables."""
    env_path = Path(__file__).parent / ".env"
    _load_env_file(env_path)

    def _get(key: str, default: str = "") -> str:
        return os.environ.get(key, default)

    def _get_int(key: str, default: int) -> int:
        val = os.environ.get(key)
        return int(val) if val else default

    cfg = Config(
        vector_store=_get("VECTOR_STORE", "pinecone"),
        vector_dim=_get_int("VECTOR_DIM", 384),
        pinecone_api_key=_get("PINECONE_API_KEY"),
        pinecone_index=_get("PINECONE_INDEX", "rag-demo"),
        pinecone_namespace=_get("PINECONE_NAMESPACE", ""),
        database_url=_get("DATABASE_URL"),
        pg_table_name=_get("PG_TABLE_NAME", "chunks"),
        embedding_provider=_get("EMBEDDING_PROVIDER", "sentence-transformers"),
        openai_api_key=_get("OPENAI_API_KEY"),
        openai_embedding_model=_get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        sentence_transformer_model=_get("SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2"),
        llm_provider=_get("LLM_PROVIDER", "openai"),
        llm_model=_get("LLM_MODEL", "gpt-4o-mini"),
        anthropic_api_key=_get("ANTHROPIC_API_KEY"),
        top_k=_get_int("TOP_K", 5),
        data_dir=_get("DATA_DIR", "data"),
        chunk_size=_get_int("CHUNK_SIZE", 512),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 64),
    )

    # Propagate to os.environ so sub-modules that read env directly stay consistent
    os.environ.setdefault("EMBEDDING_PROVIDER", cfg.embedding_provider)
    os.environ.setdefault("VECTOR_DIM", str(cfg.vector_dim))

    return cfg


def get_store(cfg: "Config"):
    """Instantiate and return the configured VectorStore backend."""
    if cfg.vector_store == "pinecone":
        from stores.pinecone_store import PineconeStore
        return PineconeStore(
            api_key=cfg.pinecone_api_key or None,
            index_name=cfg.pinecone_index or None,
            namespace=cfg.pinecone_namespace,
            dimension=cfg.vector_dim,
        )
    elif cfg.vector_store == "pgvector":
        from stores.pgvector_store import PgvectorStore
        return PgvectorStore(
            database_url=cfg.database_url or None,
            table_name=cfg.pg_table_name,
            dimension=cfg.vector_dim,
        )
    else:
        raise ValueError(
            f"Unknown VECTOR_STORE='{cfg.vector_store}'. "
            "Valid options: 'pinecone', 'pgvector'."
        )
