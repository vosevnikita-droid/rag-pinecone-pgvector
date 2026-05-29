"""Abstract base class defining the vector store interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """A chunk of text with its embedding and metadata."""

    id: str
    text: str
    embedding: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    """A retrieved document with its similarity score."""

    document: Document
    score: float


class VectorStore(ABC):
    """Common interface for all vector store backends.

    Both PineconeStore and PgvectorStore implement this interface so the
    rest of the pipeline (ingest.py, query.py) is backend-agnostic.
    """

    @abstractmethod
    def upsert(self, documents: list[Document]) -> None:
        """Insert or update documents (by ID) in the store.

        Args:
            documents: List of documents with pre-computed embeddings.
        """

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filter: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Find the top-k most similar documents to a query embedding.

        Args:
            query_embedding: Dense vector produced by the embedding model.
            top_k: Number of results to return.
            filter: Optional metadata filter (backend-specific syntax).

        Returns:
            List of SearchResult ordered by descending similarity score.
        """

    @abstractmethod
    def delete(self, ids: list[str]) -> None:
        """Remove documents by ID."""

    @abstractmethod
    def count(self) -> int:
        """Return the number of vectors currently stored."""
