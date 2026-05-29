# Pinecone in 1 Page for Developers Who Know pgvector

Direct concept mapping from pgvector to Pinecone.

---

## Concept Mapping Table

| pgvector | Pinecone | Notes |
|----------|----------|-------|
| Postgres table | Index | One index per embedding dimension |
| Schema / tenant column | Namespace | Logical partition, free |
| Row (id + vector + jsonb) | Vector record {id, values, metadata} | Same shape |
| INSERT ON CONFLICT | upsert() | Insert-or-overwrite by ID |
| ORDER BY emb <=> q LIMIT k | query(vector, top_k=k) | Both ANN |
| WHERE metadata @> jsonb | filter dict with operators | Syntax differs |
| COUNT(*) | describe_index_stats() | Global or per-namespace |
| DELETE WHERE id=ANY | delete(ids=[...]) | Same semantics |
| CREATE INDEX USING hnsw | Automatic (managed) | No DDL needed |
| SQL JOINs | Not supported | Metadata filtering only |
| ACID transactions | Not supported | Eventual consistency |

---

## Upsert

pgvector:

    INSERT INTO chunks (id, text, embedding, metadata) VALUES (...) ON CONFLICT (id) DO UPDATE SET ...;

Pinecone:

    index.upsert(vectors=[{id,values,metadata}], namespace=ns)

Key diff: text lives in a dedicated column in pgvector; in Pinecone text goes inside metadata dict.

---

## Query top-k

pgvector:

    SELECT id, 1-(embedding<=>q::vector) AS score
    FROM chunks ORDER BY embedding<=>q::vector LIMIT 5;

Pinecone:

    res = index.query(vector=q, top_k=5, include_metadata=True, namespace=ns)
    # res.matches[i].id, .score, .metadata

Score convention: BOTH return cosine SIMILARITY (higher=more similar). pgvector <=> is distance; do 1-distance.

---

## Metadata Filtering

pgvector (SQL):

    WHERE metadata @> jsonb_val               -- exact or contains
    WHERE (metadata->>year)::int >= 2023       -- range

Pinecone filter dict:

    {source: {$eq: doc.md}}            -- dollar = $
    {year: {$gte: 2023}}
    {$or: [{tag:{$eq:ml}},{tag:{$eq:ai}}]}

Operators: $eq $ne $gt $gte $lt $lte $in $nin $and $or

---

## Namespaces vs Tenant Columns

Pinecone namespace = free logical partition within one index.

    index.upsert(vectors=[...], namespace=customer-A)
    index.query(vector=[...], top_k=5, namespace=customer-A)

pgvector equivalent: add tenant_id column + filter in WHERE clause.

---

## Index / Table Creation

pgvector (explicit DDL):

    CREATE TABLE chunks (id TEXT PRIMARY KEY, embedding vector(384), metadata JSONB);
    CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m=16, ef_construction=64);

Pinecone (API call):

    pc.create_index(name=rag-demo, dimension=384, metric=cosine, spec=ServerlessSpec(...))

Both: dimension+metric fixed at creation. Changing requires re-create + re-ingest.

---

## When to Use Each

Choose Pinecone: managed infra, 100M+ vectors, no ops team, no JOINs needed.
Choose pgvector: existing Postgres, ACID needed, complex SQL filters, <10M vectors, data residency.

---

## Python Client Quick Reference

| Task | pgvector | Pinecone |
|------|----------|----------|
| Connect | psycopg2.connect(DATABASE_URL) | Pinecone(api_key=K).Index(name) |
| Upsert | cur.executemany(INSERT ON CONFLICT, rows) | index.upsert(vectors=[...]) |
| Search | cur.execute(SELECT...ORDER BY<=>LIMIT k) | index.query(vector, top_k=k) |
| Delete | cur.execute(DELETE WHERE id=ANY) | index.delete(ids=[...]) |
| Count  | cur.execute(SELECT COUNT(*)) | index.describe_index_stats() |
