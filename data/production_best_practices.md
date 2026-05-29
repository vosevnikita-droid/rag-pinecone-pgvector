# Production RAG Best Practices

## Chunking Strategy

The chunking strategy significantly impacts retrieval quality. Best practices:

**Chunk size**: 256–512 tokens is the typical sweet spot. Smaller chunks give more precise retrieval; larger chunks provide more context per result.

**Overlap**: Add 50–100 token overlap between chunks to prevent information from being split at boundaries. A sentence about Topic A that ends one chunk and a sentence continuing that thought that starts the next chunk should be connected.

**Chunk metadata**: Store source document path, page number, section heading, and creation date with each chunk. Metadata enables filtered retrieval.

**Semantic chunking**: Instead of fixed-size splits, identify natural topic boundaries using embedding similarity between consecutive sentences. More expensive to build but improves precision.

## Embedding Model Selection

Match the embedding model to your use case:
- Use the same model for both ingestion and query time — mismatches cause degraded recall
- Test multiple models on your specific domain before committing
- Larger dimension vectors generally have better quality but increase storage and query cost
- For multilingual content, use a multilingual embedding model

## Index Configuration

### Pinecone
- Choose the right metric: `cosine` for most NLP tasks, `dotproduct` for normalized vectors optimized for retrieval
- Use namespaces to separate tenants, document collections, or environments
- Design metadata schema upfront — adding new filter fields requires re-ingestion

### pgvector
- Use `hnsw` index for best query performance: `CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops)`
- Tune `m` (connections per node, default 16) and `ef_construction` (build quality, default 64) based on recall vs. build time tradeoff
- Add a `tsvector` column for hybrid BM25 + vector search
- Partition large tables by tenant or time range for query performance

## Retrieval Optimization

**Top-k tuning**: Start with k=5, evaluate whether relevant chunks are consistently in the top results. Increase if recall is low; decrease to reduce noise in context.

**Score thresholds**: Filter out retrieved chunks below a similarity threshold. Prevents low-quality context from confusing the LLM.

**Hybrid search**: Combine vector search with full-text search (BM25) using Reciprocal Rank Fusion (RRF). Hybrid search outperforms either method alone on most benchmarks.

**Re-ranking**: After initial retrieval, use a cross-encoder model (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`) to re-rank results. Slower but significantly improves precision.

## Monitoring and Evaluation

Track these metrics in production:
- Query latency (embedding + retrieval + generation)
- Retrieval hit rate (was an answer even retrievable?)
- User feedback (thumbs up/down)
- Token costs per query

Use structured logging with trace IDs to connect queries to retrieved chunks to LLM responses. This enables debugging when responses are wrong.

Periodically re-evaluate retrieval quality with a golden dataset of query-answer pairs. Index drift (new documents changing distributions) can degrade performance over time.

## Cost Management

- Cache embedding computations — re-embedding unchanged documents wastes money
- Use prompt caching for system prompts and frequently used context
- Batch embed documents during ingestion rather than one at a time
- Monitor token usage per query and alert on outliers (runaway context accumulation)
