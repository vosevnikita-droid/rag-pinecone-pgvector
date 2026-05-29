# Retrieval-Augmented Generation (RAG)

## Overview

Retrieval-Augmented Generation (RAG) is a technique that enhances large language model (LLM) responses by grounding them in external knowledge retrieved at inference time. Instead of relying solely on knowledge baked into model weights during training, RAG systems retrieve relevant documents from a knowledge base and include them in the context provided to the LLM.

This approach addresses key limitations of pure LLMs:
- **Knowledge cutoff**: RAG can access up-to-date information
- **Hallucination**: Retrieved facts ground the model's response
- **Transparency**: Sources can be cited
- **Domain specificity**: Private or proprietary knowledge can be indexed

## RAG Pipeline Stages

### 1. Ingestion (Offline)

**Document loading**: Load raw documents from various sources — files, databases, APIs, web pages.

**Chunking**: Split documents into smaller segments. Common strategies:
- Fixed-size chunks (e.g., 512 tokens) with overlap
- Sentence or paragraph splitting
- Semantic chunking based on topic shifts

**Embedding**: Convert each chunk to a dense vector using an embedding model. Popular options:
- OpenAI `text-embedding-3-small` / `text-embedding-3-large`
- `sentence-transformers/all-MiniLM-L6-v2` (open source, runs locally)
- Anthropic embeddings (via API)

**Indexing**: Store chunk text, embedding vector, and metadata in a vector database.

### 2. Retrieval (Online)

When a user query arrives:
1. Embed the query using the same embedding model
2. Perform ANN search in the vector database
3. Return top-k most similar chunks

Retrieval can be enhanced with:
- **Hybrid search**: Combine dense vectors with BM25 keyword search
- **Re-ranking**: Use a cross-encoder to re-score retrieved chunks
- **HyDE**: Generate a hypothetical document answer, embed it, then retrieve

### 3. Generation

Construct a prompt containing:
- System instructions
- Retrieved context chunks
- User query

Send to LLM (GPT-4, Claude, Llama, etc.) and return the response. Optionally include source citations.

## Evaluation Metrics

- **Retrieval recall**: Were relevant chunks retrieved?
- **Context precision**: Were retrieved chunks actually relevant?
- **Answer faithfulness**: Does the answer stay grounded in retrieved context?
- **Answer relevance**: Does the answer address the question?

Frameworks like RAGAS and TruLens automate RAG evaluation.

## Advanced Patterns

### Multi-hop RAG
Some questions require chaining multiple retrievals. The answer from one query becomes the next query.

### Agentic RAG
An LLM agent decides when to retrieve, what to retrieve, and how many times. Tools like LangGraph and LlamaIndex support agentic RAG workflows.

### GraphRAG
Build a knowledge graph over documents and traverse relationships during retrieval. Enables reasoning over connected entities.
