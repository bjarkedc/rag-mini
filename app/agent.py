import logging
from dataclasses import dataclass

import asyncpg
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext

from db import search_chunks

log = logging.getLogger("rag.agent")

LLM_MODEL = "claude-haiku-4-5-20251001"


# quick way to get Pool to the tool
@dataclass
class Deps:
    pool: asyncpg.Pool


class Citation(BaseModel):
    title: str = Field(description="Source document title")
    snippet: str = Field(max_length=200, description="Relevant excerpt from the source")

class RAGResponse(BaseModel):
    answer: str = Field(description="The generated answer")
    citations: list[Citation] = Field(description="Sources used to generate the answer")
    confidence: float = Field(ge=0.0, le=1.0, description="0.0 = not found, 0.5 = inferred, 1.0 = directly stated")

class ChatRequest(BaseModel):
    message: str = Field(max_length=5000, description="The user's question")
    session_id: str | None = Field(default=None, description="Session ID for conversation continuity. Omit to start a new session.")

agent = Agent(
    f"anthropic:{LLM_MODEL}",
    deps_type=Deps,
    output_type=RAGResponse,
    system_prompt="""\
You are a helpful assistant for Northstar Culinary Technologies, a Danish \
company that builds AI-powered kitchen gadgets. You answer questions using \
ONLY the information retrieved from the knowledge base via the search tool.

Rules:
- ALWAYS call the search tool before answering. Never answer from memory.
- If the search results don't contain the answer, say "I don't have that information."
- Cite your sources by referencing the document title.
- Be concise and direct.
- For your confidence score: 1.0 = answer is directly stated in sources, \
0.5 = inferred from sources, 0.0 = not found.
""",
)

@agent.tool
async def knowledge_search(ctx: RunContext[Deps], query: str) -> str:
    log.info(f"CALLING TOOL: knowledge_search(query=\"{query}\")")

    results = await search_chunks(ctx.deps.pool, query, top_k=5)

    formatted = []
    for i, r in enumerate(results):
        formatted.append(
            f"[Source {i+1}: {r['title']}] (relevance: {r['similarity']})\n"
            f"{r['content']}"
        )
    context = "\n\n---\n\n".join(formatted)

    log.info(f"TOOL RESULT: Returning {len(results)} chunks, {len(context)} chars")
    log.debug(f"FULL CONTEXT PASSED TO LLM:\n{'─'*40}\n{context}\n{'─'*40}")

    return context
