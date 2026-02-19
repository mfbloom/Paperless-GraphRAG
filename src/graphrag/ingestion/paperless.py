"""
Paperless-ngx REST API client.
Fetches documents, tags, correspondents, and document types.
"""
from dataclasses import dataclass, field
from typing import Iterator

import httpx

from graphrag.config import settings


@dataclass
class PaperlessDocument:
    id: int
    title: str
    content: str
    created: str       # ISO date string e.g. "2024-01-15"
    added: str         # ISO datetime string
    modified: str      # ISO datetime string
    tag_ids: list[int] = field(default_factory=list)
    correspondent_id: int | None = None
    document_type_id: int | None = None
    page_count: int = 1


class PaperlessClient:
    def __init__(self) -> None:
        self._base = settings.paperless_url.rstrip("/")
        self._headers = {
            "Authorization": f"Token {settings.paperless_token}",
            "Accept": "application/json",
        }

    def _get(self, path: str, params: dict | None = None) -> dict:
        url = f"{self._base}{path}"
        with httpx.Client(headers=self._headers, timeout=settings.paperless_timeout) as client:
            response = client.get(url, params=params)
            response.raise_for_status()
            return response.json()

    # ------------------------------------------------------------------
    # Metadata lookups (cached by callers)
    # ------------------------------------------------------------------

    def get_tags(self) -> dict[int, str]:
        """Return {id: name} mapping for all tags."""
        result: dict[int, str] = {}
        page = 1
        while True:
            data = self._get("/api/tags/", {"page": page, "page_size": 100})
            for item in data["results"]:
                result[item["id"]] = item["name"]
            if not data["next"]:
                break
            page += 1
        return result

    def get_correspondents(self) -> dict[int, str]:
        """Return {id: name} mapping for all correspondents."""
        result: dict[int, str] = {}
        page = 1
        while True:
            data = self._get("/api/correspondents/", {"page": page, "page_size": 100})
            for item in data["results"]:
                result[item["id"]] = item["name"]
            if not data["next"]:
                break
            page += 1
        return result

    def get_document_types(self) -> dict[int, str]:
        """Return {id: name} mapping for all document types."""
        result: dict[int, str] = {}
        page = 1
        while True:
            data = self._get("/api/document_types/", {"page": page, "page_size": 100})
            for item in data["results"]:
                result[item["id"]] = item["name"]
            if not data["next"]:
                break
            page += 1
        return result

    # ------------------------------------------------------------------
    # Document iteration
    # ------------------------------------------------------------------

    def iter_documents(
        self,
        page_size: int = 25,
        modified_after: str | None = None,
    ) -> Iterator[PaperlessDocument]:
        """
        Yield all documents from Paperless, page by page.

        Args:
            page_size: How many documents to fetch per API call.
            modified_after: ISO datetime string; only return docs modified after this.
        """
        params: dict = {"page_size": page_size, "ordering": "id"}
        if modified_after:
            params["modified__date__gt"] = modified_after

        page = 1
        while True:
            params["page"] = page
            data = self._get("/api/documents/", params)
            for raw in data["results"]:
                yield PaperlessDocument(
                    id=raw["id"],
                    title=raw.get("title", ""),
                    content=raw.get("content", "") or "",
                    created=raw.get("created", "") or "",
                    added=raw.get("added", "") or "",
                    modified=raw.get("modified", "") or "",
                    tag_ids=raw.get("tags", []),
                    correspondent_id=raw.get("correspondent"),
                    document_type_id=raw.get("document_type"),
                    page_count=raw.get("page_count", 1) or 1,
                )
            if not data["next"]:
                break
            page += 1

    def get_document(self, doc_id: int) -> PaperlessDocument:
        """Fetch a single document by its Paperless ID."""
        raw = self._get(f"/api/documents/{doc_id}/")
        return PaperlessDocument(
            id=raw["id"],
            title=raw.get("title", ""),
            content=raw.get("content", "") or "",
            created=raw.get("created", "") or "",
            added=raw.get("added", "") or "",
            modified=raw.get("modified", "") or "",
            tag_ids=raw.get("tags", []),
            correspondent_id=raw.get("correspondent"),
            document_type_id=raw.get("document_type"),
            page_count=raw.get("page_count", 1) or 1,
        )

    def get_document_count(self) -> int:
        data = self._get("/api/documents/", {"page_size": 1})
        return data.get("count", 0)

    def download_pdf(self, doc_id: int) -> bytes:
        """Download the original document file. Returns raw bytes (PDF or image)."""
        url = f"{self._base}/api/documents/{doc_id}/download/"
        # Use only the auth header — no Accept override. Paperless returns the
        # file in its stored format; forcing application/pdf causes a 406.
        headers = {"Authorization": f"Token {settings.paperless_token}"}
        with httpx.Client(
            headers=headers,
            timeout=settings.paperless_download_timeout,
            follow_redirects=True,
        ) as client:
            response = client.get(url)
            response.raise_for_status()
            return response.content
