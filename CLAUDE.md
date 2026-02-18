# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install / sync dependencies
uv sync

# Initialize Neo4j schema (run once, safe to re-run)
uv run graphrag-setup

# Index documents from Paperless-ngx
uv run graphrag-index all          # full reindex
uv run graphrag-index update       # incremental (new/modified only)
uv run graphrag-index document 42  # single document by Paperless ID
uv run graphrag-index stats        # show Neo4j node/relationship counts

# Start the OpenAI-compatible API server (port 8080)
uv run graphrag-server

# Interactive CLI chat (requires server running)
uv run graphrag-chat
uv run graphrag-chat --url http://host:8080

# Run tests
uv run pytest
uv run pytest tests/test_foo.py::test_bar  # single test
```

All configuration is read from `.env` at the project root. Copy `.env.example` to get started. URLs in `.env` must include the `http://` or `https://` scheme — missing the scheme is the most common runtime error.

## Architecture

This is a GraphRAG pipeline that indexes Paperless-ngx documents into Neo4j (graph + vector) and serves an OpenAI-compatible chat API for use with OpenWebUI.

### Data flow

**Indexing** (`scripts/index.py` → ingestion modules → Neo4j):
1. `ingestion/paperless.py` — fetches document text + metadata from the Paperless REST API
2. `ingestion/ocr.py` — optionally downloads the raw PDF/image and runs vision-LLM OCR via Ollama (`VISION_MODEL`, disabled by default with `OCR_ENABLED=false`)
3. `ingestion/quality.py` — scores both text sources and picks the better one
4. `ingestion/chunker.py` — splits text into 512-token overlapping chunks with tiktoken
5. `ingestion/embeddings.py` — generates vectors via Ollama `nomic-embed-text` (768-dim)
6. `ingestion/extractor.py` — spaCy NER first, then Ollama LLM to normalise/deduplicate entities
7. Everything is written to Neo4j by `_write_to_neo4j()` in `scripts/index.py`

**Query** (`api/routes.py` → `rag/retriever.py` → Ollama):
1. Query is embedded, then Neo4j vector index (`chunk_embeddings`) returns top-K `Chunk` nodes
2. Graph traversal pulls the parent `Document` (title, date, URL, correspondent, tags) and `Entity` nodes
3. `rag/prompts.py` formats everything into the system prompt with inline citation instructions
4. Ollama streams the response, translated to OpenAI SSE format

### Neo4j graph schema

Nodes: `Document`, `Chunk` (with `embedding` vector), `Entity`, `Tag`, `Correspondent`, `DocumentType`

Key relationships:
- `(Document)-[:HAS_CHUNK]->(Chunk)`
- `(Document|Chunk)-[:MENTIONS]->(Entity)`
- `(Document)-[:FROM]->(Correspondent)`, `[:TAGGED_WITH]->(Tag)`, `[:IS_TYPE]->(DocumentType)`
- `(Document)-[:RELATED_TO {weight}]-(Document)` — computed after indexing for docs sharing ≥3 entities

`Document` nodes carry `url` (`{PAPERLESS_URL}/documents/{id}/details`), `text_source` (`"paperless"` or `"vision_ocr"`), and quality scores.

### Neo4j Community Edition constraints

Node KEY constraints are Enterprise-only. This project uses single-property `UNIQUE` constraints for `Document`, `Tag`, `Correspondent`, `DocumentType` and a composite **index** (not constraint) on `Entity(name, type)`. `MERGE` on `(name, type)` enforces logical uniqueness.

### Config (`config.py`)

All settings are pydantic-settings loaded from `.env`. Key groups:
- `PAPERLESS_URL / PAPERLESS_TOKEN` — Paperless API access
- `NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD` — Neo4j connection
- `OLLAMA_URL / EMBED_MODEL / CHAT_MODEL / VISION_MODEL` — Ollama models
- `OCR_ENABLED / OCR_MAX_PAGES / OCR_DPI / OCR_MIN_QUALITY_GAIN` — vision OCR
- `CHUNK_SIZE / CHUNK_OVERLAP / TOP_K_CHUNKS` — chunking and retrieval
- `API_HOST / API_PORT` — server bind address

### OpenWebUI integration

The server exposes `GET /v1/models` and `POST /v1/chat/completions` (streaming SSE). Add it in OpenWebUI as an OpenAI-compatible connection pointing to `http://host:8080`. The model ID is `graphrag`.
