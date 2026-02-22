import logging
import time

import asyncpg
from pgvector.asyncpg import register_vector
from pydantic_ai import Embedder
from pydantic_ai.embeddings.voyageai import VoyageAIEmbeddingSettings

from corpus import CORPUS

log = logging.getLogger("rag.db")
log_retrieval = logging.getLogger("rag.retrieval")

EMBEDDING_MODEL = "voyage-4-lite"
EMBEDDING_DIMS = 512

embedder = Embedder(
    f"voyageai:{EMBEDDING_MODEL}",
    settings=VoyageAIEmbeddingSettings(
        dimensions=EMBEDDING_DIMS
    ),
)

async def init_db(pool: asyncpg.Pool):
    """Create tables, indexes, and seed the corpus."""
    async with pool.acquire() as conn:

        log.info("Creating pgvector extension and tables...")
        
        await conn.execute(f"""
            CREATE EXTENSION IF NOT EXISTS vector;
            CREATE TABLE IF NOT EXISTS chunks (
                id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                title       TEXT NOT NULL,
                content     TEXT NOT NULL,
                embedding   vector({EMBEDDING_DIMS}),
                created_at  TIMESTAMPTZ DEFAULT now()
            );
            CREATE INDEX IF NOT EXISTS chunks_embedding_idx
            ON chunks USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64);
        """)
        await register_vector(conn) # Annoying toy example

        # add initial test corpus if not exist
        count = await conn.fetchval("SELECT COUNT(*) FROM chunks")
        if count > 0:
            log.info(f"DB already filled with {count} documents, skipping.")
            return

        log.info(f"Adding documents {len(CORPUS)} documents...")
        
        # Embedding it all together, since chunking documents are not used.
        texts_to_embed = [f"Document: {doc['title']}\n\n{doc['content']}" for doc in CORPUS]
        
        result = await embedder.embed_documents(texts_to_embed)
        embeddings = result.embeddings

        for i, doc in enumerate(CORPUS):
            await conn.execute(
                "INSERT INTO chunks (title, content, embedding) VALUES ($1, $2, $3)",
                doc["title"],
                texts_to_embed[i],
                embeddings[i],
            )
            log.info(f"Inserted: {doc['title']}")

        log.info("Done inserting documents")


async def search_chunks(pool: asyncpg.Pool, query: str, top_k: int = 5) -> list[dict]:
    log_retrieval.info(f"SEARCH query: \"{query}\" (top_k={top_k})")

    result = await embedder.embed_query(query)
    query_embedding = result.embeddings[0]

    async with pool.acquire() as conn:
        await register_vector(conn) # Annoying toy example
        
        # Reworked example from pgvector
        rows = await conn.fetch("""
            SELECT id, title, content,
                   1 - (embedding <=> $1::vector) AS similarity
            FROM chunks
            ORDER BY embedding <=> $1::vector
            LIMIT $2
        """, query_embedding, top_k)

    results = []
    for row in rows:
        r = {
            "chunk_id": str(row["id"]),
            "title": row["title"],
            "content": row["content"],
            "similarity": round(float(row["similarity"]), 4),
        }
        results.append(r)

    log_retrieval.info(f"Found {len(results)} chunks")
    
    for i, r in enumerate(results):
        log_retrieval.info(
            f"[{i+1}] sim={r['similarity']:.4f} | {r['title']}"
        )
    log_retrieval.info("------------------------------------------------------------------")

    return results
