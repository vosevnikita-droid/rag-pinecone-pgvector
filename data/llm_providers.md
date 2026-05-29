# LLM Providers and APIs

## Overview

Large Language Models (LLMs) are available through multiple cloud providers and as open-source models. Choosing the right provider depends on cost, latency, capability, and data privacy requirements.

## Major Cloud Providers

### Anthropic Claude

Claude models are designed with a focus on safety, honesty, and helpfulness. The Claude family includes:
- **Claude Opus**: Highest capability, complex reasoning and analysis
- **Claude Sonnet**: Balanced performance and cost, best for most applications
- **Claude Haiku**: Fastest and most economical, suitable for high-volume tasks

Claude supports a 200K token context window, making it excellent for long-document analysis. The API uses a messages format with system, user, and assistant roles.

Key features:
- Tool use (function calling) for agentic workflows
- Prompt caching to reduce costs on repeated prefixes
- Vision capabilities for image analysis
- Batch API for asynchronous high-volume processing

### OpenAI GPT

OpenAI offers the GPT-4 family and the newer o-series reasoning models:
- **GPT-4o**: Multimodal, fast, cost-effective
- **GPT-4o mini**: Economical for simpler tasks
- **o1 / o3**: Extended reasoning for complex problems

OpenAI also provides the Assistants API with built-in retrieval, code interpreter, and thread management.

### Google Gemini

Google's Gemini models offer extremely long context windows (up to 1M tokens) and strong multimodal capabilities. Available through Google AI Studio and Vertex AI.

### Meta Llama (Open Source)

Meta releases Llama models under open licenses. Llama 3 models (8B, 70B, 405B) can be self-hosted, enabling:
- Full data privacy
- Custom fine-tuning
- No per-token costs at inference time

Hosting options include Ollama (local), vLLM (production), and cloud providers like Together.ai and Fireworks.

## Embedding Models

Embedding models convert text to vectors:
- **OpenAI text-embedding-3-small**: 1536 dimensions, excellent quality, ~$0.02/1M tokens
- **OpenAI text-embedding-3-large**: 3072 dimensions, highest OpenAI quality
- **sentence-transformers/all-MiniLM-L6-v2**: 384 dimensions, runs locally, no API cost
- **BAAI/bge-large-en-v1.5**: 1024 dimensions, open source, strong performance
- **Cohere Embed v3**: Strong multilingual support

## Choosing a Model

Key considerations:
1. **Task complexity**: Simple Q&A vs. complex reasoning
2. **Latency requirements**: Real-time chat vs. batch processing
3. **Cost**: High-volume applications need economical models
4. **Data privacy**: Sensitive data may require self-hosted models
5. **Context length**: Long documents need large context windows
6. **Multimodal needs**: Images, audio require multimodal models
