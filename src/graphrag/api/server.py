"""
FastAPI application entrypoint.

Run with:
    uv run graphrag-server
or:
    uv run uvicorn graphrag.api.server:app --host 0.0.0.0 --port 8080
"""
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from graphrag.api.routes import router
from graphrag.api.webhook import router as webhook_router
from graphrag.config import settings
from graphrag.neo4j_client import get_driver, close_driver


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: verify Neo4j connection
    driver = get_driver()
    driver.verify_connectivity()
    yield
    # Shutdown: close Neo4j driver
    close_driver()


app = FastAPI(
    title="GraphRAG API",
    description="OpenAI-compatible RAG API backed by Neo4j and Ollama",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(router)
app.include_router(webhook_router)


@app.get("/health")
async def health():
    return {"status": "ok", "model": settings.chat_model}


def main() -> None:
    uvicorn.run(
        "graphrag.api.server:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
