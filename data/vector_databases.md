# Vector Databases

## What is a Vector Database?

A vector database is a type of database optimized for storing and querying high-dimensional vector embeddings. Unlike traditional databases that store structured data in rows and columns, vector databases are designed to handle embeddings — numerical representations of unstructured data like text, images, and audio.

Vector databases enable semantic search: instead of matching exact keywords, they find conceptually similar content by comparing vector distances.

## Core Concepts

### Embeddings
Embeddings are dense numerical vectors that capture the semantic meaning of data. A sentence embedding model converts "The cat sat on the mat" into a vector like [0.23, -0.45, 0.71, ...] with hundreds or thousands of dimensions. Similar sentences produce similar vectors.

### Similarity Metrics
Vector databases use distance metrics to measure similarity:
- **Cosine Similarity**: Measures the angle between vectors. Values range from -1 to 1, where 1 means identical direction.
- **Euclidean Distance (L2)**: Straight-line distance in vector space.
- **Dot Product**: Useful when vector magnitude encodes relevance.

### Approximate Nearest Neighbor (ANN)
Exact nearest neighbor search is O(n) — checking every vector. ANN algorithms like HNSW (Hierarchical Navigable Small World) and IVF (Inverted File Index) trade a small accuracy loss for orders-of-magnitude speedup.

## Pinecone

Pinecone is a managed vector database service. Key concepts:
- **Index**: The top-level container for vectors, analogous to a database table
- **Namespace**: A logical partition within an index for multi-tenancy
- **Upsert**: Insert or update vectors by ID
- **Query**: Find top-k most similar vectors with optional metadata filtering

Pinecone handles infrastructure, scaling, and replication automatically. It supports serverless and pod-based deployments.

## pgvector

pgvector is a PostgreSQL extension that adds vector storage and similarity search to Postgres. It stores vectors as a native column type and provides index types:
- **ivfflat**: Inverted file with flat compression — fast to build, good recall
- **hnsw**: Best recall and query speed, higher memory usage

pgvector integrates with all existing Postgres features: ACID transactions, joins, full-text search, and row-level security.

## Choosing Between Them

| Factor | Pinecone | pgvector |
|--------|----------|---------|
| Setup | Managed SaaS, minutes | Self-hosted, needs Postgres |
| Scale | Billions of vectors | Millions (vertical scaling) |
| Cost | Per-vector pricing | Postgres infrastructure |
| Transactions | No ACID | Full ACID |
| Joins | Not supported | Full SQL joins |
| Filtering | Metadata filters | Any SQL WHERE clause |
