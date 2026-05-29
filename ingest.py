"""ingest.py — Document ingestion pipeline.

Loads documents from data/, chunks them, embeds each chunk, and upserts
into the configured vector store (Pinecone or pgvector).

Usage:
    # With default settings (sentence-transformers + Pinecone)
    python ingest.py

    # With pgvector backend
    VECTOR_STORE=pgvector python ingest.py

    # With OpenAI embeddings
    EMBEDDING_PROVIDER=openai python ingest.py

    # Custom data directory
    DATA_DIR=my_docs python ingest.py
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ingest")


def run(data_dir: str | None = None, batch_size: int = 32) -> None:
    """Run the full ingestion pipeline."""
    from config import load_config, get_store
    from chunker import load_and_chunk
    from embeddings import get_embedder
    from stores.base import Document

    cfg = load_config()
    if data_dir:
        cfg.data_dir = data_dir

    logger.info("=== RAG Ingestion Pipeline ===")
    logger.info("Vector store  : %s", cfg.vector_store)
    logger.info("Embedder      : %s", cfg.embedding_provider)
    logger.info("Data dir      : %s", cfg.data_dir)
    logger.info("Chunk size    : %d  overlap: %d", cfg.chunk_size, cfg.chunk_overlap)

    # --- Load and chunk documents ---
    chunks = list(
        load_and_chunk(
            cfg.data_dir,
            chunk_size=cfg.chunk_size,
            overlap=cfg.chunk_overlap,
        )
    )
    logger.info("Loaded %d chunks from %s", len(chunks), cfg.data_dir)

    if not chunks:
        logger.error("No chunks produced — check DATA_DIR path.")
        sys.exit(1)

    # --- Initialise embedder and vector store ---
    embedder = get_embedder()
    store = get_store(cfg)

    logger.info("Embedding dimension: %d", embedder.dimension)
    logger.info("Starting upsert to %s ...", cfg.vector_store)

    # --- Embed in batches and upsert ---
    total = 0
    t0 = time.time()
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        texts = [c["text"] for c in batch]
        embeddings = embedder.embed(texts)

        documents = [
            Document(
                id=c["id"],
                text=c["text"],
                embedding=emb,
                metadata=c["metadata"],
            )
            for c, emb in zip(batch, embeddings)
        ]
        store.upsert(documents)
        total += len(documents)
        logger.info("  %d / %d vectors upserted", total, len(chunks))

    elapsed = time.time() - t0
    logger.info("Done. %d vectors in %.1fs (%.0f/s)", total, elapsed, total / elapsed)
    logger.info("Store count: %d", store.count())


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG vector store.")
    parser.add_argument("--data-dir", default=None, help="Path to documents directory")
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size")
    args = parser.parse_args()
    run(data_dir=args.data_dir, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
