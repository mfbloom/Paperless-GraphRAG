"""
Tests for graphrag.ingestion.paperless — httpx calls mocked via respx.
"""
import pytest
import respx
import httpx

from graphrag.ingestion.paperless import PaperlessClient, PaperlessDocument


BASE = "http://paperless.test"
TOKEN = "test-token-abc"


def make_client() -> PaperlessClient:
    """Create a PaperlessClient pointed at the test base URL."""
    import graphrag.config as cfg_module
    from graphrag.config import Settings
    # Patch settings directly for the client
    client = PaperlessClient.__new__(PaperlessClient)
    client._base = BASE
    client._headers = {
        "Authorization": f"Token {TOKEN}",
        "Accept": "application/json",
    }
    return client


# ---------------------------------------------------------------------------
# Tags
# ---------------------------------------------------------------------------

@respx.mock
def test_get_tags_single_page():
    respx.get(f"{BASE}/api/tags/").mock(return_value=httpx.Response(
        200,
        json={
            "count": 2,
            "next": None,
            "results": [
                {"id": 1, "name": "utilities"},
                {"id": 2, "name": "electric"},
            ],
        },
    ))
    client = make_client()
    tags = client.get_tags()
    assert tags == {1: "utilities", 2: "electric"}


@respx.mock
def test_get_tags_pagination():
    page1_url = f"{BASE}/api/tags/"
    respx.get(page1_url, params={"page": 1, "page_size": 100}).mock(
        return_value=httpx.Response(
            200,
            json={
                "count": 3,
                "next": f"{BASE}/api/tags/?page=2",
                "results": [{"id": 1, "name": "utilities"}],
            },
        )
    )
    respx.get(page1_url, params={"page": 2, "page_size": 100}).mock(
        return_value=httpx.Response(
            200,
            json={
                "count": 3,
                "next": None,
                "results": [
                    {"id": 2, "name": "electric"},
                    {"id": 3, "name": "gas"},
                ],
            },
        )
    )
    client = make_client()
    tags = client.get_tags()
    assert tags == {1: "utilities", 2: "electric", 3: "gas"}


# ---------------------------------------------------------------------------
# Document iteration
# ---------------------------------------------------------------------------

@respx.mock
def test_iter_documents_yields_all():
    docs_url = f"{BASE}/api/documents/"
    respx.get(docs_url, params={"page_size": 25, "ordering": "id", "page": 1}).mock(
        return_value=httpx.Response(
            200,
            json={
                "count": 2,
                "next": f"{BASE}/api/documents/?page=2",
                "results": [
                    {
                        "id": 1,
                        "title": "Doc One",
                        "content": "Content one",
                        "created": "2024-01-01",
                        "added": "2024-01-02T00:00:00Z",
                        "modified": "2024-01-02T00:00:00Z",
                        "tags": [1],
                        "correspondent": None,
                        "document_type": None,
                        "page_count": 1,
                    }
                ],
            },
        )
    )
    respx.get(docs_url, params={"page_size": 25, "ordering": "id", "page": 2}).mock(
        return_value=httpx.Response(
            200,
            json={
                "count": 2,
                "next": None,
                "results": [
                    {
                        "id": 2,
                        "title": "Doc Two",
                        "content": "Content two",
                        "created": "2024-02-01",
                        "added": "2024-02-02T00:00:00Z",
                        "modified": "2024-02-02T00:00:00Z",
                        "tags": [],
                        "correspondent": 5,
                        "document_type": 3,
                        "page_count": 2,
                    }
                ],
            },
        )
    )
    client = make_client()
    docs = list(client.iter_documents())
    assert len(docs) == 2
    assert docs[0].id == 1
    assert docs[0].title == "Doc One"
    assert docs[1].id == 2
    assert docs[1].correspondent_id == 5


@respx.mock
def test_iter_documents_content_defaults():
    """Missing 'content' field should default to empty string, not None."""
    respx.get(f"{BASE}/api/documents/", params={"page_size": 25, "ordering": "id", "page": 1}).mock(
        return_value=httpx.Response(
            200,
            json={
                "count": 1,
                "next": None,
                "results": [
                    {
                        "id": 3,
                        "title": "No Content Doc",
                        # 'content' key is missing entirely
                        "created": "2024-03-01",
                        "added": "2024-03-02T00:00:00Z",
                        "modified": "2024-03-02T00:00:00Z",
                        "tags": [],
                        "correspondent": None,
                        "document_type": None,
                        "page_count": 1,
                    }
                ],
            },
        )
    )
    client = make_client()
    docs = list(client.iter_documents())
    assert docs[0].content == ""
    assert docs[0].content is not None


# ---------------------------------------------------------------------------
# Single document fetch
# ---------------------------------------------------------------------------

@respx.mock
def test_get_document():
    respx.get(f"{BASE}/api/documents/42/").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": 42,
                "title": "BGE Electric January 2024",
                "content": "Your BGE bill for January 2024 was $142.50.",
                "created": "2024-01-15",
                "added": "2024-01-16T10:00:00Z",
                "modified": "2024-01-16T10:00:00Z",
                "tags": [1, 2],
                "correspondent": 5,
                "document_type": 3,
                "page_count": 2,
            },
        )
    )
    client = make_client()
    doc = client.get_document(42)
    assert isinstance(doc, PaperlessDocument)
    assert doc.id == 42
    assert doc.title == "BGE Electric January 2024"
    assert doc.correspondent_id == 5
    assert doc.tag_ids == [1, 2]
    assert doc.page_count == 2


# ---------------------------------------------------------------------------
# Download PDF
# ---------------------------------------------------------------------------

@respx.mock
def test_download_pdf_no_accept_header():
    """The download request must NOT include an Accept: application/pdf header."""
    route = respx.get(f"{BASE}/api/documents/42/download/").mock(
        return_value=httpx.Response(200, content=b"%PDF-1.4 fake pdf bytes")
    )
    client = make_client()
    data = client.download_pdf(42)
    # Verify Accept header is not application/pdf
    sent_headers = route.calls[0].request.headers
    assert sent_headers.get("accept", "") != "application/pdf"


@respx.mock
def test_download_pdf_returns_bytes():
    expected = b"%PDF-1.4 this is fake pdf content"
    respx.get(f"{BASE}/api/documents/99/download/").mock(
        return_value=httpx.Response(200, content=expected)
    )
    client = make_client()
    result = client.download_pdf(99)
    assert result == expected
