# GraphRAG for Paperless-ngx

Ask questions about your Paperless-ngx scanned documents using a local LLM via Ollama, Neo4j graph + vector storage, and an OpenAI-compatible API for OpenWebUI.

## Architecture

```
Paperless-ngx REST API
        │
        ▼
   Indexer (CLI)
        │
        ├─ spaCy NER → Ollama LLM enrichment → Entity nodes
        ├─ tiktoken chunker → Ollama nomic-embed-text → Chunk nodes (with vectors)
        └─ Paperless metadata (tags, correspondents, document types)
                │
                ▼
           Neo4j (graph + vector index)
                │
                ▼
     FastAPI RAG Server (/v1/chat/completions)
                │
                ▼
           OpenWebUI
```

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager
- Neo4j 5.x running locally (or Docker)
- Ollama with models pulled:
  - `ollama pull nomic-embed-text`
  - `ollama pull llama3.2`
- Paperless-ngx instance with API token

## Setup

### 1. Configure environment

```bash
cp .env.example .env
# Edit .env with your credentials
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Set up Neo4j schema

```bash
uv run graphrag-setup
```

### 4. Index your documents

Full index (all documents):
```bash
uv run graphrag-index all
```

Incremental update (new/modified since last run):
```bash
uv run graphrag-index update
```

Single document by Paperless ID:
```bash
uv run graphrag-index document 42
```

Show graph statistics:
```bash
uv run graphrag-index stats
```

### 5. Start the API server

```bash
uv run graphrag-server
# Server runs on http://0.0.0.0:8080
```

### 6. Connect OpenWebUI

In OpenWebUI:
1. Go to **Settings → Admin Panel → Connections**
2. Add a new OpenAI API connection:
   - URL: `http://localhost:8080`
   - API Key: `none` (or any placeholder)
3. The `graphrag` model will appear in your model list

## Configuration (.env)

| Variable | Default | Description |
|----------|---------|-------------|
| `PAPERLESS_URL` | `http://localhost:8000` | Paperless-ngx base URL |
| `PAPERLESS_TOKEN` | *(required)* | Paperless API token |
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j connection URI |
| `NEO4J_USER` | `neo4j` | Neo4j username |
| `NEO4J_PASSWORD` | *(required)* | Neo4j password |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama base URL |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `CHAT_MODEL` | `llama3.2` | Ollama chat model |
| `CHUNK_SIZE` | `512` | Tokens per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap tokens between chunks |
| `TOP_K_CHUNKS` | `10` | Chunks to retrieve per query |
| `API_HOST` | `0.0.0.0` | Server bind host |
| `API_PORT` | `8080` | Server port |

## Neo4j Graph Schema

**Nodes:**
- `Document` — Paperless document metadata
- `Chunk` — Document text segment with vector embedding
- `Entity` — Named entity (PERSON, ORG, DATE, MONEY, LOC, MISC)
- `Tag` — Paperless tag
- `Correspondent` — Paperless correspondent
- `DocumentType` — Paperless document type

**Relationships:**
- `(Document)-[:HAS_CHUNK]->(Chunk)`
- `(Document)-[:MENTIONS]->(Entity)`
- `(Chunk)-[:MENTIONS]->(Entity)`
- `(Document)-[:TAGGED_WITH]->(Tag)`
- `(Document)-[:FROM]->(Correspondent)`
- `(Document)-[:IS_TYPE]->(DocumentType)`
- `(Document)-[:RELATED_TO {weight}]-(Document)` — documents sharing ≥3 entities

## Project Structure

```
src/graphrag/
├── config.py                  # Settings (pydantic-settings + .env)
├── neo4j_client.py            # Neo4j driver + schema setup
├── ingestion/
│   ├── paperless.py           # Paperless REST API client
│   ├── chunker.py             # tiktoken-based text chunker
│   ├── embeddings.py          # Ollama /api/embed wrapper
│   └── extractor.py           # spaCy NER + Ollama enrichment
├── rag/
│   ├── retriever.py           # Hybrid vector + graph retrieval
│   └── prompts.py             # System prompt templates
├── api/
│   ├── server.py              # FastAPI app + uvicorn entrypoint
│   └── routes.py              # /v1/chat/completions, /v1/models
└── scripts/
    ├── index.py               # Indexer CLI (typer)
    └── setup_neo4j.py         # Schema initialization
```
