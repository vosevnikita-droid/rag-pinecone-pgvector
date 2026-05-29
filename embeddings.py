"""Embedding model abstraction.

Supports two providers selected via EMBEDDING_PROVIDER env var:
    - "sentence-transformers" (default): runs locally, no API key required
    - "openai": requires OPENAI_API_KEY

Usage:
    from embeddings import get_embedder
    embedder = get_embedder()
    vectors = embedder.embed(["text one", "text two"])
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class Embedder(ABC):
    """Common interface for embedding models."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return a list of dense vectors, one per input text."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of the produced vectors."""


class SentenceTransformerEmbedder(Embedder):
    """Local embeddings via sentence-transformers (no API key needed).

    Default model: all-MiniLM-L6-v2 (384 dimensions, ~22 MB, strong quality
    for its size). Override with SENTENCE_TRANSFORMER_MODEL env var.
    """

    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(self, model_name: str | None = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required. "
                "Install with: pip install sentence-transformers"
            ) from exc

        self._model_name = (
            model_name
            or os.environ.get("SENTENCE_TRANSFORMER_MODEL", self.DEFAULT_MODEL)
        )
        logger.info("Loading sentence-transformer model '%s' ...", self._model_name)
        self._model = SentenceTransformer(self._model_name)
        self._dim: int = self._model.get_sentence_embedding_dimension()  # type: ignore[assignment]
        logger.info("Embedding dimension: %d", self._dim)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self._model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return [v.tolist() for v in vecs]

    @property
    def dimension(self) -> int:
        return self._dim


class OpenAIEmbedder(Embedder):
    """Cloud embeddings via OpenAI API.

    Requires: OPENAI_API_KEY
    Model: text-embedding-3-small (1536 dims) by default.
    Override with OPENAI_EMBEDDING_MODEL env var.
    """

    DEFAULT_MODEL = "text-embedding-3-small"
    DEFAULT_DIM = 1536  # text-embedding-3-small default

    def __init__(
        self, api_key: str | None = None, model: str | None = None
    ) -> None:
        try:
            from openai import OpenAI  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "openai package is required. Install with: pip install openai"
            ) from exc

        self._client = OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])
        self._model = model or os.environ.get("OPENAI_EMBEDDING_MODEL", self.DEFAULT_MODEL)
        # Dimension varies by model; approximate from known models
        _known_dims = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }
        self._dim = _known_dims.get(self._model, self.DEFAULT_DIM)
        logger.info("OpenAIEmbedder using model=%s dim=%d", self._model, self._dim)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # OpenAI recommends replacing newlines for embedding quality
        cleaned = [t.replace("\n", " ") for t in texts]
        response = self._client.embeddings.create(input=cleaned, model=self._model)
        return [item.embedding for item in response.data]

    @property
    def dimension(self) -> int:
        return self._dim


def get_embedder() -> Embedder:
    """Factory: return the embedder configured by EMBEDDING_PROVIDER env var.

    EMBEDDING_PROVIDER=sentence-transformers  (default, no API key)
    EMBEDDING_PROVIDER=openai                 (requires OPENAI_API_KEY)
    """
    provider = os.environ.get("EMBEDDING_PROVIDER", "sentence-transformers").lower()

    if provider == "openai":
        return OpenAIEmbedder()
    elif provider == "sentence-transformers":
        return SentenceTransformerEmbedder()
    else:
        raise ValueError(
            f"Unknown EMBEDDING_PROVIDER='{provider}'. "
            "Valid options: 'sentence-transformers', 'openai'."
        )
