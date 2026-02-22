import logging
import os
import sys
from contextlib import asynccontextmanager
from uuid import uuid4

import asyncpg
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from agent import Deps, agent, ChatRequest, LLM_MODEL
from db import init_db, search_chunks, EMBEDDING_MODEL

# logging
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-8s %(name)-20s %(message)s",
    stream=sys.stdout,
)

# Was hard to read logs.
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("asyncio").setLevel(logging.WARNING)
logging.getLogger("uvicorn.access").setLevel(logging.INFO)

log = logging.getLogger("rag.main")
log_agent = logging.getLogger("rag.agent")


DATABASE_URL = os.environ["DATABASE_URL"]

# Session store
sessions: dict[str, list] = {}

# Use this to set everything up on startup and close cons.
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Starting up...")
    pool = await asyncpg.create_pool(DATABASE_URL, min_size=2, max_size=10)
    app.state.pool = pool
    await init_db(pool)
    log.info(f"Ready with LLM={LLM_MODEL} | Embeddings={EMBEDDING_MODEL}")
    yield
    await pool.close()
    log.info("Shut down.")

app = FastAPI(
    title="RAG Mini",
    summary="Minimal RAG API powered by Claude, pgvector, and Voyage AI",
    version="0.1.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory="static"), name="static")

# genereated UI using claude
@app.get("/", response_class=HTMLResponse)
async def index():
    with open("static/index.html") as f:
        return f.read()


@app.post("/chat", summary="Chat with the RAG agent", tags=["Chat"])
async def chat(req: ChatRequest):
    """Send a message and receive a RAG-augmented answer with citations."""
    session_id = req.session_id or str(uuid4())

    message_history = sessions.get(session_id)

    # Log to see whats going on.
    log_agent.info("-------------------------------------------------")
    log_agent.info(f" NEW CHAT REQUEST (session={session_id[:8]})")
    log_agent.info(f" User message: \"{req.message}\"")
    log_agent.info(f" History: {len(message_history) if message_history else 0} messages")

    result = await agent.run(
        req.message,
        deps=Deps(pool=app.state.pool),
        message_history=message_history,
    )

    sessions[session_id] = result.all_messages() # since this is stateless
    
    log_agent.info(f" CURRENT SESSION MESSAGES: {result.all_messages()}")

    response = result.output

    log_agent.info(f" Answer: {response.answer[:200]}...")
    log_agent.info(f" Confidence: {response.confidence}")
    log_agent.info(f" Citations: {len(response.citations)}")
    
    # Printing citations
    for c in response.citations:
        log_agent.info(f"CITATION title and snippet - {c.title}: {c.snippet[:80]}...")

    
    # Mostly generated for static frontpage.
    usage = result.usage()
    log_agent.info(
        f"Token usage: "
        f"input={usage.input_tokens} "
        f"output={usage.output_tokens} "
        f"total={usage.total_tokens}"
    )

    # Mostly generated for static frontpage.
    return {
        "session_id": session_id,
        "answer": response.answer,
        "citations": [c.model_dump() for c in response.citations],
        "confidence": response.confidence,
        "debug": {
            "model": LLM_MODEL,
            "usage": {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "total_tokens": usage.total_tokens,
            },
        },
    }


@app.post("/search", summary="Raw vector search", tags=["Search"])
async def raw_search(req: ChatRequest):
    """Run a vector similarity search without the LLM. Returns top-k matching chunks."""
    results = await search_chunks(app.state.pool, req.message, top_k=5)
    return {"query": req.message, "results": results}

@app.post("/ingest_docs", summary="Ingest documents (mock)", tags=["Ingestion"])
async def ingest_docs(req: dict):
    """MOCK — placeholder for document ingestion. Not yet implemented."""
    return {"status": "not_implemented", "inserted": 0, "message": "TODO: ingestion not yet implemented"}
