"""
Tests for graphrag.api.routes — FastAPI TestClient; retrieve + Ollama mocked.
"""
import json
import pytest
import httpx
import respx
from fastapi.testclient import TestClient

from graphrag.api.routes import (
    router,
    _extract_query,
    _build_ollama_messages,
    _make_chunk,
    ChatMessage,
    MODEL_ID,
)
from graphrag.rag.retriever import RetrievedContext


# ---------------------------------------------------------------------------
# Minimal app for testing (no Neo4j lifespan hook)
# ---------------------------------------------------------------------------

from fastapi import FastAPI

def make_app() -> FastAPI:
    app = FastAPI()
    app.include_router(router)

    @app.get("/health")
    async def health():
        from graphrag.config import settings
        return {"status": "ok", "model": settings.chat_model}

    return app


@pytest.fixture
def client(monkeypatch):
    """TestClient with retrieve and Ollama mocked out."""
    # Patch retrieve to return deterministic empty contexts
    monkeypatch.setattr(
        "graphrag.api.routes.retrieve",
        lambda query, **kw: [],
    )
    app = make_app()
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def client_with_contexts(monkeypatch):
    """TestClient with retrieve returning one context."""
    ctx = RetrievedContext(
        chunk_text="Your BGE bill was $142.50.",
        document_title="BGE Electric January 2024",
        document_id=42,
        document_url="http://paperless.test/documents/42/details",
        document_date="2024-01-15",
        correspondent="BGE",
        document_type="Bill",
        tags=["utilities"],
        entities=[{"name": "BGE", "type": "ORG"}],
        score=0.95,
    )
    monkeypatch.setattr(
        "graphrag.api.routes.retrieve",
        lambda query, **kw: [ctx],
    )
    app = make_app()
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


# ---------------------------------------------------------------------------
# GET /v1/models
# ---------------------------------------------------------------------------

def test_list_models(client):
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "list"
    ids = [m["id"] for m in data["data"]]
    assert MODEL_ID in ids


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# POST /v1/chat/completions — validation
# ---------------------------------------------------------------------------

def test_chat_no_user_message(client):
    payload = {
        "model": "graphrag",
        "messages": [{"role": "assistant", "content": "Hello!"}],
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 400


def test_chat_retrieval_failure_503(monkeypatch):
    monkeypatch.setattr(
        "graphrag.api.routes.retrieve",
        lambda query, **kw: (_ for _ in ()).throw(RuntimeError("Neo4j down")),
    )
    app = make_app()
    with TestClient(app, raise_server_exceptions=False) as c:
        payload = {
            "model": "graphrag",
            "messages": [{"role": "user", "content": "What is my BGE bill?"}],
        }
        resp = c.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 503


# ---------------------------------------------------------------------------
# POST /v1/chat/completions — non-streaming
# ---------------------------------------------------------------------------

@respx.mock
def test_chat_non_streaming(client_with_contexts, monkeypatch):
    from graphrag.config import settings
    ollama_url = settings.ollama_url.rstrip("/")

    respx.post(f"{ollama_url}/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "llama3.2",
                "message": {"role": "assistant", "content": "Your BGE bill was $142.50."},
                "done": True,
            },
        )
    )
    payload = {
        "model": "graphrag",
        "messages": [{"role": "user", "content": "What is my BGE bill?"}],
        "stream": False,
    }
    resp = client_with_contexts.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "chat.completion"
    assert len(data["choices"]) == 1
    assert data["choices"][0]["message"]["role"] == "assistant"
    assert "142.50" in data["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# POST /v1/chat/completions — streaming
# ---------------------------------------------------------------------------

@respx.mock
def test_chat_streaming_format(client_with_contexts, monkeypatch):
    from graphrag.config import settings
    ollama_url = settings.ollama_url.rstrip("/")

    # Streaming Ollama returns newline-delimited JSON lines
    stream_lines = (
        b'{"model":"llama3.2","message":{"role":"assistant","content":"Hello"},"done":false}\n'
        b'{"model":"llama3.2","message":{"role":"assistant","content":" world"},"done":true}\n'
    )
    respx.post(f"{ollama_url}/api/chat").mock(
        return_value=httpx.Response(200, content=stream_lines)
    )

    payload = {
        "model": "graphrag",
        "messages": [{"role": "user", "content": "Say hello"}],
        "stream": True,
    }
    with client_with_contexts.stream("POST", "/v1/chat/completions", json=payload) as resp:
        assert resp.status_code == 200
        body = resp.read().decode()

    # Must have SSE data: lines
    assert "data:" in body
    # Must end with [DONE]
    assert "[DONE]" in body


# ---------------------------------------------------------------------------
# Unit tests for helper functions
# ---------------------------------------------------------------------------

def test_extract_query_last_user_msg():
    messages = [
        ChatMessage(role="user", content="First question"),
        ChatMessage(role="assistant", content="First answer"),
        ChatMessage(role="user", content="Second question"),
    ]
    assert _extract_query(messages) == "Second question"


def test_extract_query_no_user_message():
    messages = [ChatMessage(role="assistant", content="Hello")]
    assert _extract_query(messages) == ""


def test_build_ollama_messages():
    system = "You are a helpful assistant."
    messages = [
        ChatMessage(role="user", content="Hello"),
        ChatMessage(role="assistant", content="Hi there!"),
        ChatMessage(role="user", content="How are you?"),
    ]
    result = _build_ollama_messages(system, messages)
    assert result[0] == {"role": "system", "content": system}
    assert result[1] == {"role": "user", "content": "Hello"}
    assert result[2] == {"role": "assistant", "content": "Hi there!"}
    assert result[3] == {"role": "user", "content": "How are you?"}
    assert len(result) == 4


def test_make_chunk_format():
    chunk = _make_chunk("hello", None, "req-abc123")
    assert chunk.startswith("data: ")
    data = json.loads(chunk[len("data: "):].strip())
    assert data["id"] == "req-abc123"
    assert data["object"] == "chat.completion.chunk"
    assert data["choices"][0]["delta"]["content"] == "hello"
    assert data["choices"][0]["finish_reason"] is None


def test_make_chunk_finish_reason():
    chunk = _make_chunk("", "stop", "req-xyz789")
    data = json.loads(chunk[len("data: "):].strip())
    assert data["choices"][0]["finish_reason"] == "stop"
    assert data["choices"][0]["delta"] == {}
