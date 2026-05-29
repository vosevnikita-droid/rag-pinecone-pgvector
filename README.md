# Dual-Backend RAG Pipeline: Pinecone + pgvector

Production-ready RAG pipeline with two interchangeable vector store backends:
Pinecone (managed cloud) and pgvector (self-hosted PostgreSQL).

## Architecture

Pipeline stages:

  data/ -> chunker.py -> embeddings.py -> VectorStore (pinecone|pgvector) -> query.py -> LLM

VectorStore is an abstract base class (stores/base.py). PineconeStore and PgvectorStore
both implement: upsert(), search(), delete(), count().

## Quick Start

### 1. Install

    pip install -r requirements.txt

### 2. Configure

    cp .env.example .env
    # Fill in credentials for your chosen backend

### 3. Pinecone backend

    export VECTOR_STORE=pinecone
    export PINECONE_API_KEY=your_key
    export PINECONE_INDEX=rag-demo

    python ingest.py
    python query.py --question "What is the difference between Pinecone and pgvector?"

### 4. pgvector backend

    # Start Postgres with pgvector (Docker):
    docker run -d --name pgvector-demo -e POSTGRES_PASSWORD=password -p 5432:5432 pgvector/pgvector:pg16

    export VECTOR_STORE=pgvector
    export DATABASE_URL=postgresql://postgres:password@localhost:5432/postgres

    python ingest.py
    python query.py --question "What is retrieval-augmented generation?"

## Embedding Providers

| Provider | Env var | Dim | Notes |
|----------|---------|-----|-------|
| sentence-transformers | EMBEDDING_PROVIDER=sentence-transformers | 384 | Default, local, no key |
| openai | EMBEDDING_PROVIDER=openai | 1536 | Requires OPENAI_API_KEY |

The same provider must be used at both ingest and query time.

Switch to OpenAI embeddings:

    EMBEDDING_PROVIDER=openai VECTOR_DIM=1536 python ingest.py
    EMBEDDING_PROVIDER=openai python query.py -q "What are ANN algorithms?"

## LLM for Answer Generation

Set LLM_PROVIDER and LLM_MODEL in your config:

  LLM_PROVIDER=openai  / LLM_MODEL=gpt-4o-mini
  LLM_PROVIDER=anthropic / LLM_MODEL=claude-3-5-haiku-20241022

## Metadata Filtering

Both backends support filtering with the same Python API call:

    python query.py -q "chunking" --filter '{"source": "rag_architecture.md"}'

Pinecone uses native filter operators. pgvector translates to SQL:

    WHERE metadata @> '{"source": "rag_architecture.md"}'::jsonb

## File Layout

    ingest.py               load -> chunk -> embed -> upsert
    query.py                embed query -> retrieve -> LLM answer
    chunker.py              document loading and chunking
    embeddings.py           embedder abstraction layer
    config.py               config dataclass + env loading
    stores/base.py          VectorStore abstract interface
    stores/pinecone_store.py  Pinecone implementation
    stores/pgvector_store.py  pgvector implementation
    data/                   5 synthetic demo documents
    CHEATSHEET.md           Pinecone vs pgvector concept mapping

## Design Decisions

- Deterministic chunk IDs (MD5 of source:chunk_index) make re-ingestion idempotent.
- Both backends return cosine similarity (higher = more similar) for consistent scoring.
- Built-in env file reader in config.py; python-dotenv used if installed.
- Single env var (VECTOR_STORE) swaps between backends with no code changes.
