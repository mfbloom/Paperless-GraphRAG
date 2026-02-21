"""
Tests for graphrag.api.webhook — FastAPI TestClient; indexing pipeline mocked.
"""
import logging
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from graphrag.api.webhook import router, _run_indexing
import graphrag.api.webhook as webhook_module


# ---------------------------------------------------------------------------
# Minimal app for testing (no Neo4j lifespan hook)
# ---------------------------------------------------------------------------

def make_app() -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    return app


@pytest.fixture
def client(monkeypatch):
    """TestClient with _run_indexing stubbed out (no real indexing)."""
    monkeypatch.setattr(webhook_module, "_run_indexing", lambda doc_id: None)
    monkeypatch.setattr("graphrag.api.webhook.settings.webhook_secret", "")
    app = make_app()
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# POST /webhook/paperless — payload validation
# ---------------------------------------------------------------------------

def test_webhook_accepts_minimal_payload(client):
    resp = client.post("/webhook/paperless", json={"doc_url": "http://paperless/documents/42/details"})
    assert resp.status_code == 202
    data = resp.json()
    assert data["accepted"] is True
    assert data["document_id"] == 42


def test_webhook_accepts_full_payload(client):
    resp = client.post("/webhook/paperless", json={
        "doc_url": "http://paperless/documents/7/details",
        "type": "document_added",
        "document_title": "Invoice 2024",
    })
    assert resp.status_code == 202
    assert resp.json()["document_id"] == 7


def test_webhook_missing_doc_url(client):
    resp = client.post("/webhook/paperless", json={"type": "document_added"})
    assert resp.status_code == 422


def test_webhook_doc_url_without_document_id(client):
    """A doc_url that contains no /documents/<id> segment returns 422."""
    resp = client.post("/webhook/paperless", json={"doc_url": "http://paperless/api/other/"})
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# POST /webhook/paperless — secret authentication
# ---------------------------------------------------------------------------

def test_webhook_no_secret_open_access(monkeypatch):
    """Empty webhook_secret accepts requests without any Authorization header."""
    monkeypatch.setattr(webhook_module, "_run_indexing", lambda doc_id: None)
    monkeypatch.setattr("graphrag.api.webhook.settings.webhook_secret", "")
    app = make_app()
    with TestClient(app) as c:
        resp = c.post("/webhook/paperless", json={"doc_url": "http://paperless/documents/1/details"})
    assert resp.status_code == 202


def test_webhook_secret_required_missing_header(monkeypatch):
    """Non-empty webhook_secret rejects requests with no Authorization header."""
    monkeypatch.setattr(webhook_module, "_run_indexing", lambda doc_id: None)
    monkeypatch.setattr("graphrag.api.webhook.settings.webhook_secret", "s3cr3t")
    app = make_app()
    with TestClient(app) as c:
        resp = c.post("/webhook/paperless", json={"doc_url": "http://paperless/documents/1/details"})
    assert resp.status_code == 401


def test_webhook_secret_required_wrong_token(monkeypatch):
    """Non-empty webhook_secret rejects requests with wrong Bearer token."""
    monkeypatch.setattr(webhook_module, "_run_indexing", lambda doc_id: None)
    monkeypatch.setattr("graphrag.api.webhook.settings.webhook_secret", "s3cr3t")
    app = make_app()
    with TestClient(app) as c:
        resp = c.post(
            "/webhook/paperless",
            json={"doc_url": "http://paperless/documents/1/details"},
            headers={"Authorization": "Bearer wrongtoken"},
        )
    assert resp.status_code == 401


def test_webhook_secret_correct_token(monkeypatch):
    """Correct Bearer token is accepted when webhook_secret is set."""
    monkeypatch.setattr(webhook_module, "_run_indexing", lambda doc_id: None)
    monkeypatch.setattr("graphrag.api.webhook.settings.webhook_secret", "s3cr3t")
    app = make_app()
    with TestClient(app) as c:
        resp = c.post(
            "/webhook/paperless",
            json={"doc_url": "http://paperless/documents/99/details"},
            headers={"Authorization": "Bearer s3cr3t"},
        )
    assert resp.status_code == 202
    assert resp.json()["document_id"] == 99


# ---------------------------------------------------------------------------
# Background task — _run_indexing unit tests
# ---------------------------------------------------------------------------

def test_background_task_calls_index_single_document(monkeypatch):
    """_run_indexing delegates to index_single_document."""
    from graphrag.ingestion.indexer import IndexResult

    called_with = []
    monkeypatch.setattr(
        webhook_module, "index_single_document",
        lambda doc_id: called_with.append(doc_id) or IndexResult(
            status="indexed", chunk_count=3, entity_count=2, timings={"fetch": 0.1}
        ),
    )

    _run_indexing(42)

    assert called_with == [42]


def test_background_task_logs_error_on_exception(monkeypatch, caplog):
    """_run_indexing catches all exceptions and logs them; does not propagate."""
    monkeypatch.setattr(
        webhook_module, "index_single_document",
        lambda doc_id: (_ for _ in ()).throw(RuntimeError("connection refused")),
    )

    with caplog.at_level(logging.ERROR, logger="graphrag.api.webhook"):
        _run_indexing(99)  # must not raise

    assert any("99" in r.message for r in caplog.records)


def test_background_task_skipped_logs_warning(monkeypatch, caplog):
    """A skipped result logs a warning, not an error."""
    from graphrag.ingestion.indexer import IndexResult

    monkeypatch.setattr(
        webhook_module, "index_single_document",
        lambda doc_id: IndexResult(status="skipped:no_content"),
    )

    with caplog.at_level(logging.WARNING, logger="graphrag.api.webhook"):
        _run_indexing(5)

    assert any("not indexed" in r.message for r in caplog.records)
