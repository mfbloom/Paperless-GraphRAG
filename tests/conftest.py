"""
Shared fixtures and mock factories for the graphrag test suite.
"""
import pytest

from graphrag.ingestion.paperless import PaperlessDocument
from graphrag.rag.retriever import RetrievedContext


@pytest.fixture
def mock_settings(monkeypatch):
    """Override config so tests never touch .env or real services."""
    monkeypatch.setenv("PAPERLESS_URL", "http://paperless.test")
    monkeypatch.setenv("PAPERLESS_TOKEN", "test-token")
    monkeypatch.setenv("NEO4J_URI", "bolt://localhost:7687")
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "test-password")
    monkeypatch.setenv("OLLAMA_URL", "http://ollama.test")
    monkeypatch.setenv("EMBED_MODEL", "nomic-embed-text")
    monkeypatch.setenv("CHAT_MODEL", "llama3.2")
    monkeypatch.setenv("VISION_MODEL", "llama3.2-vision")
    monkeypatch.setenv("CHUNK_SIZE", "512")
    monkeypatch.setenv("CHUNK_OVERLAP", "50")
    monkeypatch.setenv("TOP_K_CHUNKS", "10")


@pytest.fixture
def sample_document() -> PaperlessDocument:
    """A realistic PaperlessDocument for use in tests."""
    return PaperlessDocument(
        id=42,
        title="BGE Electric January 2024",
        content="Your BGE bill for January 2024 was $142.50. Account number: 1234567890.",
        created="2024-01-15",
        added="2024-01-16T10:00:00Z",
        modified="2024-01-16T10:00:00Z",
        tag_ids=[1, 2],
        correspondent_id=5,
        document_type_id=3,
        page_count=2,
    )


@pytest.fixture
def sample_contexts() -> list[RetrievedContext]:
    """A list of RetrievedContext instances with all fields populated."""
    return [
        RetrievedContext(
            chunk_text="Your BGE bill for January 2024 was $142.50.",
            document_title="BGE Electric January 2024",
            document_id=42,
            document_url="http://paperless.test/documents/42/details",
            document_date="2024-01-15",
            correspondent="BGE",
            document_type="Bill",
            tags=["utilities", "electric"],
            entities=[
                {"name": "BGE", "type": "ORG"},
                {"name": "January 2024", "type": "DATE"},
                {"name": "$142.50", "type": "MONEY"},
            ],
            score=0.95,
        ),
        RetrievedContext(
            chunk_text="Account number: 1234567890. Due date: February 15, 2024.",
            document_title="BGE Electric January 2024",
            document_id=42,
            document_url="http://paperless.test/documents/42/details",
            document_date="2024-01-15",
            correspondent="BGE",
            document_type="Bill",
            tags=["utilities", "electric"],
            entities=[
                {"name": "February 15, 2024", "type": "DATE"},
            ],
            score=0.80,
        ),
    ]


@pytest.fixture
def ollama_embed_response() -> dict:
    """Dict matching Ollama /api/embed response shape."""
    return {
        "model": "nomic-embed-text",
        "embeddings": [[0.1] * 768],
        "total_duration": 1000000,
        "load_duration": 500000,
        "prompt_eval_count": 10,
    }


@pytest.fixture
def ollama_chat_response() -> dict:
    """Dict matching Ollama /api/chat non-streaming response shape."""
    return {
        "model": "llama3.2",
        "message": {
            "role": "assistant",
            "content": "Based on your documents, your BGE bill was $142.50.",
        },
        "done": True,
        "total_duration": 5000000,
        "prompt_eval_count": 100,
        "eval_count": 50,
    }
