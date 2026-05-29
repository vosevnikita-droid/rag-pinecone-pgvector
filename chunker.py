"""Document loading and chunking utilities.

Loads .md and .txt files from a directory, splits them into overlapping
chunks, and returns Document-ready dicts (without embeddings, which are
added by ingest.py).
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Generator

logger = logging.getLogger(__name__)


def _chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[str]:
    """Split text into overlapping word-token windows.

    Uses a simple word-count proxy for token count (real tokenizers add
    overhead; this is accurate enough for demo purposes).

    Args:
        text: Input text.
        chunk_size: Target chunk size in approximate tokens (words).
        overlap: Number of words to repeat at the start of the next chunk.

    Returns:
        List of text chunks.
    """
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start = end - overlap  # back up by overlap
    return chunks


def load_and_chunk(
    data_dir: str | Path,
    chunk_size: int = 512,
    overlap: int = 64,
) -> Generator[dict, None, None]:
    """Yield chunk dicts ready for embedding and indexing.

    Each yielded dict has:
        id       (str)  - deterministic hash of source + chunk index
        text     (str)  - chunk text
        metadata (dict) - source filename, chunk index, total chunks

    Args:
        data_dir: Directory containing .md and .txt files.
        chunk_size: Approx tokens per chunk.
        overlap: Overlap tokens between consecutive chunks.
    """
    data_path = Path(data_dir)
    files = sorted(data_path.glob("**/*.md")) + sorted(data_path.glob("**/*.txt"))

    if not files:
        logger.warning("No .md or .txt files found in %s", data_path)
        return

    for file_path in files:
        text = file_path.read_text(encoding="utf-8")
        source = file_path.name
        chunks = _chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        logger.debug("'%s' → %d chunks", source, len(chunks))

        for idx, chunk in enumerate(chunks):
            # Deterministic ID: hash of (source, chunk_index) ensures
            # re-ingestion overwrites existing vectors rather than duplicating.
            chunk_id = hashlib.md5(f"{source}:{idx}".encode()).hexdigest()
            yield {
                "id": chunk_id,
                "text": chunk,
                "metadata": {
                    "source": source,
                    "chunk_index": idx,
                    "total_chunks": len(chunks),
                },
            }
