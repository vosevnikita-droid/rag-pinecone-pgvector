"""pgvector (PostgreSQL + pgvector extension) vector store backend.

pgvector concepts → Pinecone equivalents
-----------------------------------------
table            → Index
schema / tenant  → Namespace
INSERT ON CONFLICT → Upsert
ORDER BY emb <=> q → Query top_k
WHERE clause     → Metadata filter

Environment variables required:
    DATABASE_URL  - PostgreSQL connection string
                    e.g. postgresql://user:pass@localhost:5432/ragdb
    VECTOR_DIM    - Embedding dimension (must match what was used at CREATE TABLE)
    PG_TABLE_NAME - (optional) Table name, default "chunks"

Requires:
    pip install psycopg2-binary pgvector
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from typing import Any

from stores.base import Document, SearchResult, VectorStore

logger = logging.getLogger(__name__)

# SQL templates — parameterised to prevent injection
_CREATE_EXTENSION = "CREATE EXTENSION IF NOT EXISTS vector"

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS {table} (
    id          TEXT PRIMARY KEY,
    text        TEXT NOT NULL,
    embedding   vector({dim}) NOT NULL,
    metadata    JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
)
"""

# HNSW index: best recall and query speed; higher memory than ivfflat.
# m=16 (connections per node) and ef_construction=64 are safe defaults.
# Increase ef_construction for higher build-time accuracy at the cost of
# a longer index build — useful for large corpora.
_CREATE_INDEX = """
CREATE INDEX IF NOT EXISTS {table}_embedding_idx
ON {table} USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64)
"""

_UPSERT = """
INSERT INTO {table} (id, text, embedding, metadata)
VALUES (%s, %s, %s, %s)
ON CONFLICT (id) DO UPDATE
    SET text      = EXCLUDED.text,
        embedding = EXCLUDED.embedding,
        metadata  = EXCLUDED.metadata
"""

_SEARCH = """
SELECT id, text, metadata,
       1 - (embedding <=> %s::vector) AS score
FROM {table}
ORDER BY embedding <=> %s::vector
LIMIT %s
"""

# Metadata filtering uses the @> (contains) operator on JSONB.
# For more complex filtering, append additional WHERE conditions manually.
_SEARCH_FILTERED = """
SELECT id, text, metadata,
       1 - (embedding <=> %s::vector) AS score
FROM {table}
WHERE metadata @> %s::jsonb
ORDER BY embedding <=> %s::vector
LIMIT %s
"""

_DELETE = "DELETE FROM {table} WHERE id = ANY(%s)"

_COUNT = "SELECT COUNT(*) FROM {table}"


class PgvectorStore(VectorStore):
    """Vector store backed by PostgreSQL with the pgvector extension.

    pgvector advantages over Pinecone:
    - Full SQL: JOIN vectors with business tables, use transactions, triggers
    - Data stays in your own Postgres — no vendor lock-in, full control
    - Hybrid search: combine vector similarity with tsvector full-text ranking
    - No per-query cost: pay for Postgres hosting only
    - ACID guarantees: vectors and related data update atomically

    Limitations vs Pinecone:
    - Needs Postgres operational expertise (backups, vacuuming, tuning)
    - Harder to scale beyond ~10M vectors without sharding
    - No built-in replication across regions
    """

    def __init__(
        self,
        database_url: str | None = None,
        table_name: str | None = None,
        dimension: int | None = None,
    ) -> None:
        """Connect to PostgreSQL and ensure the chunks table exists.

        Args:
            database_url: Postgres DSN. Falls back to DATABASE_URL env var.
            table_name: Table to use. Falls back to PG_TABLE_NAME env var, then "chunks".
            dimension: Vector dimension. Falls back to VECTOR_DIM env var (int).
        """
        try:
            import psycopg2  # type: ignore[import]
            from pgvector.psycopg2 import register_vector  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "psycopg2-binary and pgvector are required for PgvectorStore. "
                "Install with: pip install psycopg2-binary pgvector"
            ) from exc

        self._database_url = database_url or os.environ["DATABASE_URL"]
        self._table = (table_name or os.environ.get("PG_TABLE_NAME", "chunks")).lower()
        self._dimension = dimension or int(os.environ.get("VECTOR_DIM", "384"))

        self._conn = psycopg2.connect(self._database_url)
        self._conn.autocommit = False
        register_vector(self._conn)

        self._ensure_schema()
        logger.info(
            "PgvectorStore connected to table=%s dim=%d",
            self._table,
            self._dimension,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _cursor(self):
        """Return a new cursor, reconnecting if the connection was lost."""
        if self._conn.closed:
            import psycopg2
            from pgvector.psycopg2 import register_vector
            self._conn = psycopg2.connect(self._database_url)
            register_vector(self._conn)
        return self._conn.cursor()

    def _ensure_schema(self) -> None:
        """Create extension, table, and HNSW index if they don't exist."""
        with self._cursor() as cur:
            cur.execute(_CREATE_EXTENSION)
            cur.execute(
                _CREATE_TABLE.format(table=self._table, dim=self._dimension)
            )
            cur.execute(_CREATE_INDEX.format(table=self._table))
        self._conn.commit()
        logger.debug("Schema ready for table '%s'", self._table)

    # ------------------------------------------------------------------
    # VectorStore interface
    # ------------------------------------------------------------------

    def upsert(self, documents: list[Document]) -> None:
        """Insert or update documents using INSERT ... ON CONFLICT.

        Unlike Pinecone (which stores text in metadata), pgvector stores
        text in a dedicated column. Metadata lives in a JSONB column and
        is queryable with Postgres operators (@>, ?, #>>, etc.).
        """
        if not documents:
            return

        sql = _UPSERT.format(table=self._table)
        rows = [
            (
                doc.id,
                doc.text,
                doc.embedding,
                json.dumps(doc.metadata),
            )
            for doc in documents
        ]

        with self._cursor() as cur:
            cur.executemany(sql, rows)
        self._conn.commit()
        logger.info("Upserted %d documents to pgvector table '%s'", len(documents), self._table)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filter: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Find top-k nearest neighbours using cosine distance.

        The score returned is cosine SIMILARITY (1 - distance), matching
        Pinecone's convention where higher = more similar.

        Metadata filtering uses JSONB @> (contains):
            filter={"source": "ai_fundamentals.md"}
        translates to:
            WHERE metadata @> '{"source": "ai_fundamentals.md"}'::jsonb

        For advanced filtering (range, OR, array containment) use raw SQL
        through a custom subclass or direct psycopg2 query.
        """
        vec_str = "[" + ",".join(str(v) for v in query_embedding) + "]"

        with self._cursor() as cur:
            if filter:
                sql = _SEARCH_FILTERED.format(table=self._table)
                cur.execute(sql, (vec_str, json.dumps(filter), vec_str, top_k))
            else:
                sql = _SEARCH.format(table=self._table)
                cur.execute(sql, (vec_str, vec_str, top_k))

            rows = cur.fetchall()

        results = []
        for row_id, text, metadata_json, score in rows:
            if isinstance(metadata_json, str):
                metadata = json.loads(metadata_json)
            else:
                metadata = metadata_json or {}
            doc = Document(id=row_id, text=text, embedding=[], metadata=metadata)
            results.append(SearchResult(document=doc, score=float(score)))

        return results

    def delete(self, ids: list[str]) -> None:
        """Delete documents by ID."""
        if ids:
            with self._cursor() as cur:
                cur.execute(_DELETE.format(table=self._table), (ids,))
            self._conn.commit()
            logger.info("Deleted %d documents from '%s'", len(ids), self._table)

    def count(self) -> int:
        """Count rows in the table."""
        with self._cursor() as cur:
            cur.execute(_COUNT.format(table=self._table))
            return cur.fetchone()[0]

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
