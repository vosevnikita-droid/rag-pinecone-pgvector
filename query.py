"""query.py — Interactive RAG query interface.

Embeds the user query, retrieves relevant chunks from the vector store,
and generates an answer using the configured LLM.

Usage:
    # Interactive mode
    python query.py

    # Single question
    python query.py --question "What is RAG?"

    # With pgvector backend
    VECTOR_STORE=pgvector python query.py

    # With metadata filter (Pinecone syntax)
    python query.py --question "best practices" --filter '{"source": "production_best_practices.md"}'
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import textwrap

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("query")


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------

def _build_prompt(question: str, context_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(
        f"[Source {i + 1}]\n{chunk}" for i, chunk in enumerate(context_chunks)
    )
    return (
        "You are a helpful assistant. Answer the question using ONLY the provided context. "
        "If the context does not contain sufficient information, say so clearly.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


def _call_openai(prompt: str, cfg) -> str:
    try:
        from openai import OpenAI  # type: ignore[import]
    except ImportError:
        raise ImportError("pip install openai")
    client = OpenAI(api_key=cfg.openai_api_key or None)
    response = client.chat.completions.create(
        model=cfg.llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


def _call_anthropic(prompt: str, cfg) -> str:
    try:
        import anthropic  # type: ignore[import]
    except ImportError:
        raise ImportError("pip install anthropic")
    client = anthropic.Anthropic(api_key=cfg.anthropic_api_key or None)
    message = client.messages.create(
        model=cfg.llm_model,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text.strip()


def answer_question(
    question: str,
    filter: dict | None = None,
    show_sources: bool = True,
) -> str:
    """Full RAG pipeline for one question.

    1. Embed question
    2. Retrieve top-k chunks
    3. Build prompt with context
    4. Generate answer via LLM
    5. Return answer (and optionally print sources)
    """
    from config import load_config, get_store
    from embeddings import get_embedder

    cfg = load_config()
    embedder = get_embedder()
    store = get_store(cfg)

    # --- Embed query ---
    logger.debug("Embedding query ...")
    [query_vec] = embedder.embed([question])

    # --- Retrieve ---
    results = store.search(query_vec, top_k=cfg.top_k, filter=filter)
    if not results:
        return "No relevant context found in the knowledge base."

    if show_sources:
        print("\n--- Retrieved Context ---")
        for i, r in enumerate(results):
            src = r.document.metadata.get("source", "unknown")
            print(f"  [{i+1}] score={r.score:.3f}  source={src}")
        print()

    # --- Build prompt ---
    chunks = [r.document.text for r in results]
    prompt = _build_prompt(question, chunks)

    # --- Generate ---
    logger.info("Generating answer via %s / %s ...", cfg.llm_provider, cfg.llm_model)
    if cfg.llm_provider == "openai":
        return _call_openai(prompt, cfg)
    elif cfg.llm_provider == "anthropic":
        return _call_anthropic(prompt, cfg)
    else:
        raise ValueError(f"Unknown LLM_PROVIDER='{cfg.llm_provider}'")


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the RAG knowledge base.")
    parser.add_argument("--question", "-q", default=None, help="Question to answer")
    parser.add_argument(
        "--filter", "-f", default=None,
        help="JSON metadata filter, e.g. {source: doc.md}",
    )
    parser.add_argument("--no-sources", action="store_true", help="Hide retrieved sources")
    args = parser.parse_args()

    meta_filter = json.loads(args.filter) if args.filter else None

    if args.question:
        answer = answer_question(args.question, filter=meta_filter, show_sources=not args.no_sources)
        print("Answer:", answer)
        return

    # Interactive mode
    print("RAG Query Interface — type 'exit' to quit.")
    print("Loaded store:", end=" ")
    from config import load_config
    cfg = load_config()
    print(f"{cfg.vector_store} | embedder: {cfg.embedding_provider} | llm: {cfg.llm_model}")
    print()

    while True:
        try:
            question = input("Question> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            break
        if not question or question.lower() in ("exit", "quit"):
            break
        answer = answer_question(question, filter=meta_filter, show_sources=not args.no_sources)
        wrapped = textwrap.fill(answer, width=80)
        print(f"\nAnswer:\n{wrapped}\n")


if __name__ == "__main__":
    main()
