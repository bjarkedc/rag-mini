# RAG Mini — Barebones RAG Agent

FastAPI, Pydantic-AI, pgvector, Claude, Voyage.

## What it does

- Hardcoded text corpus
- Embeds them with Voyage AI - Free 200 mio tokens 
- simple pgvector-store
- Claude agent
- PydanticAI agent wrapper with a search tool to answer questions
- Returns structured responses with citations + confidence scores
- FastAPI endpoint for chat.

## Setup

```bash
# 1. Clone and configure
cp .env.example .env
# Edit .env with your actual API keys

# 2. Run
docker compose build --no-cache && docker compose up
```
Set `LOG_LEVEL=DEBUG` for even more detail (full context strings sent to the LLM).

## Endpoints

| Endpoint | Description |
|---|---|
| `GET /` | Chat UI |
| `POST /chat` | Send a message, get RAG response |
| `POST /search` | Raw retrieval, for debugging   |

