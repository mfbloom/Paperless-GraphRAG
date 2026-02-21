import logging
import re
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, status
from pydantic import BaseModel

from graphrag.config import settings
from graphrag.ingestion.indexer import index_single_document

logger = logging.getLogger(__name__)
router = APIRouter()

_DOC_ID_RE = re.compile(r"/documents/(\d+)")


class PaperlessWebhookPayload(BaseModel):
    doc_url: str                           # e.g. http://paperless/documents/42/details
    type: Optional[str] = None            # "document_added", "document_updated", …
    document_title: Optional[str] = None  # informational only

    @property
    def document_id(self) -> int:
        m = _DOC_ID_RE.search(self.doc_url)
        if not m:
            raise ValueError(f"Cannot extract document ID from doc_url: {self.doc_url!r}")
        return int(m.group(1))


def _verify_secret(authorization: Optional[str] = Header(default=None)) -> None:
    """If WEBHOOK_SECRET is set, enforce Bearer token. Empty = open access."""
    if not settings.webhook_secret:
        return
    if authorization != f"Bearer {settings.webhook_secret}":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing Authorization header",
        )


def _run_indexing(doc_id: int) -> None:
    """Synchronous background task: mirrors CLI `graphrag-index document <id>`."""
    logger.info("Webhook: starting indexing for document %d", doc_id)
    try:
        result = index_single_document(doc_id)
        if result.status == "indexed":
            logger.info(
                "Webhook: indexed document %d — %d chunks, %d entities, %.1fs",
                doc_id, result.chunk_count, result.entity_count, result.total_time,
            )
        else:
            logger.warning("Webhook: document %d not indexed — %s", doc_id, result.status)
    except Exception:
        logger.exception("Webhook: unhandled error indexing document %d", doc_id)


@router.post("/webhook/paperless", status_code=202,
             dependencies=[Depends(_verify_secret)])
async def paperless_webhook(
    payload: PaperlessWebhookPayload,
    background_tasks: BackgroundTasks,
) -> dict:
    """Receive Paperless-ngx webhook; queue background indexing. Returns 202 immediately."""
    try:
        doc_id = payload.document_id
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    logger.info("Webhook received: document_id=%d type=%s url=%s", doc_id, payload.type, payload.doc_url)
    background_tasks.add_task(_run_indexing, doc_id)
    return {"accepted": True, "document_id": doc_id}
