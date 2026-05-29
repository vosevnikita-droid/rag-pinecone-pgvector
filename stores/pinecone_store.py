"""Pinecone vector store backend.

Pinecone concepts → pgvector equivalents
-----------------------------------------
Index         → Postgres database / table
Namespace     → Partition / schema name
Upsert        → INSERT ... ON CONFLICT DO UPDATE
Query top_k   → ORDER BY embedding <=> query LIMIT k
Metadata      → JSONB column with GIN index

Environment variables required:
    PINECONE_API_KEY   - API key from https://app.pinecone.io
    PINECONE_INDEX     - Name of the index to use
    PINECONE_NAMESPACE - (optional) Namespace within the index, default ""
    VECTOR_DIM         - Embedding dimension, must match index config
"""

from __future__ import annotations

import os
import logging
from typing import Any

from stores.base import Document, SearchResult, VectorStore

logger = logging.getLogger(__name__)


class PineconeStore(VectorStore):
    """Vector store backed by Pinecone managed service.

    Pinecone differentiators over pgvector:
    - Fully managed (no Postgres infra to operate)
    - Scales to billions of vectors horizontally
    - Serverless pricing: pay per query + storage, not for idle compute
    - Namespaces for free multi-tenancy partitioning within one index
    - Built-in metadata filtering with AND/OR/comparison operators

    Limitations vs pgvector:
    - No ACID transactions or SQL joins
    - Metadata stored separately from business data (no relational queries)
    - Vendor lock-in; data lives in Pinecone cloud
    """

    def __init__(
        self,
        api_key: str | None = None,
        index_name: str | None = None,
        namespace: str = "",
        dimension: int | None = None,
        metric: str = "cosine",
    ) -> None:
        """Initialise and connect to a Pinecone index.

        Args:
            api_key: Pinecone API key. Falls back to PINECONE_API_KEY env var.
            index_name: Name of the index. Falls back to PINECONE_INDEX env var.
            namespace: Logical partition within the index. Defaults to "".
            dimension: Vector dimension. Falls back to VECTOR_DIM env var (int).
            metric: Distance metric — "cosine", "euclidean", or "dotproduct".
        """
        try:
            from pinecone import Pinecone, ServerlessSpec  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "pinecone-client is required for PineconeStore. "
                "Install it with: pip install pinecone-client"
            ) from exc

        self._api_key = api_key or os.environ.get("PINECONE_API_KEY")
        if not self._api_key:
            raise ValueError(
                "Pinecone API key not provided. Pass api_key=... or set the "
                "PINECONE_API_KEY environment variable."
            )
        self._index_name = index_name or os.environ.get("PINECONE_INDEX")
        if not self._index_name:
            raise ValueError(
                "Pinecone index name not provided. Pass index_name=... or set "
                "the PINECONE_INDEX environment variable."
            )
        self._namespace = namespace or os.environ.get("PINECONE_NAMESPACE", "")
        self._dimension = dimension or int(os.environ.get("VECTOR_DIM", "384"))
        self._metric = metric

        self._pc = Pinecone(api_key=self._api_key)
        self._index = self._get_or_create_index(ServerlessSpec)
        logger.info(
            "PineconeStore connected to index=%s namespace=%s dim=%d",
            self._index_name,
            self._namespace or "(default)",
            self._dimension,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_or_create_index(self, ServerlessSpec: Any):  # noqa: N803
        """Return the Pinecone index object, creating it if necessary."""
        existing = [idx.name for idx in self._pc.list_indexes()]
        if self._index_name not in existing:
            logger.info("Creating Pinecone index '%s' ...", self._index_name)
            self._pc.create_index(
                name=self._index_name,
                dimension=self._dimension,
                metric=self._metric,
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
            # Wait for the index to be ready
            import time
            for _ in range(30):
                desc = self._pc.describe_index(self._index_name)
                if desc.status.get("ready"):
                    break
                time.sleep(2)
        return self._pc.Index(self._index_name)

    # ------------------------------------------------------------------
    # VectorStore interface
    # ------------------------------------------------------------------

    def upsert(self, documents: list[Document]) -> None:
        """Batch-upsert documents into Pinecone.

        Pinecone's upsert is idempotent: vectors with the same ID are
        overwritten. This mirrors pgvector's INSERT ... ON CONFLICT.

        Each vector record: {"id": str, "values": list[float], "metadata": dict}
        Metadata keys must be strings; values can be str, int, float, or bool.
        """
        if not documents:
            return

        # Pinecone recommends batches of 100 for upsert
        batch_size = 100
        records = [
            {
                "id": doc.id,
                "values": doc.embedding,
                "metadata": {"text": doc.text, **doc.metadata},
            }
            for doc in documents
        ]

        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            self._index.upsert(vectors=batch, namespace=self._namespace)
            logger.debug("Upserted batch %d–%d", i, i + len(batch))

        logger.info("Upserted %d vectors to Pinecone", len(documents))

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filter: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Query Pinecone for nearest neighbours.

        Metadata filtering uses Pinecone's filter syntax:
            {"source": {"$eq": "ai_fundamentals.md"}}
            {"year": {"$gte": 2023}}
            {"$and": [{"source": "doc1"}, {"section": "intro"}]}

        This is equivalent to a SQL WHERE clause in pgvector.
        """
        response = self._index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True,
            namespace=self._namespace,
            filter=filter,
        )

        results = []
        for match in response.matches:
            metadata = dict(match.metadata or {})
            text = metadata.pop("text", "")
            doc = Document(
                id=match.id,
                text=text,
                embedding=[],  # Pinecone doesn't return vectors by default
                metadata=metadata,
            )
            results.append(SearchResult(document=doc, score=match.score))

        return results

    def delete(self, ids: list[str]) -> None:
        """Delete vectors by ID from the configured namespace."""
        if ids:
            self._index.delete(ids=ids, namespace=self._namespace)
            logger.info("Deleted %d vectors from Pinecone", len(ids))

    def count(self) -> int:
        """Return vector count via index stats."""
        stats = self._index.describe_index_stats()
        if self._namespace:
            ns_stats = stats.namespaces.get(self._namespace, {})
            return ns_stats.get("vector_count", 0)
        return stats.total_vector_count or 0
