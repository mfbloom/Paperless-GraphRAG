"""
Shared document indexing logic used by both the CLI (scripts/index.py) and the
webhook API (api/webhook.py).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from graphrag.config import settings
from graphrag.ingestion.chunker import chunk_text
from graphrag.ingestion.embeddings import embed_texts
from graphrag.ingestion.extractor import extract_entities
from graphrag.ingestion.ocr import ocr_document
from graphrag.ingestion.paperless import PaperlessClient
from graphrag.ingestion.quality import select_best_text, text_quality_score
from graphrag.neo4j_client import compute_related_documents, delete_document, get_session

logger = logging.getLogger(__name__)


@dataclass
class IndexResult:
    status: str                          # 'indexed' | 'skipped:<reason>' | 'error:<msg>'
    chunk_count: int = 0
    entity_count: int = 0
    text_source: str = "paperless"
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def total_time(self) -> float:
        return sum(self.timings.values())


def index_document(
    doc_id: int,
    client: PaperlessClient,
    tag_map: dict[int, str],
    corr_map: dict[int, str],
    dtype_map: dict[int, str],
) -> IndexResult:
    """Full pipeline: fetch → OCR → chunk → embed → extract → write Neo4j."""
    result = IndexResult(status="indexed")
    try:
        # Step 1: fetch document
        t0 = time.perf_counter()
        doc = client.get_document(doc_id)
        result.timings["fetch"] = time.perf_counter() - t0

        paperless_text = doc.content
        text = paperless_text
        text_source = "paperless"
        p_score = text_quality_score(paperless_text)
        o_score: float | None = None

        # Step 2: optional vision OCR
        if settings.ocr_enabled:
            t0 = time.perf_counter()
            try:
                pdf_bytes = client.download_pdf(doc_id)
                ocr_text = ocr_document(pdf_bytes)
                if ocr_text.strip():
                    text, text_source, p_score, o_score = select_best_text(
                        paperless_text,
                        ocr_text,
                        min_gain=settings.ocr_min_quality_gain,
                    )
            except Exception as ocr_err:
                logger.warning("OCR failed for doc %d, using Paperless text: %s", doc_id, ocr_err)
            result.timings["ocr"] = time.perf_counter() - t0

        result.text_source = text_source

        if not text.strip():
            result.status = "skipped:no_content"
            return result

        # Step 3: chunking
        t0 = time.perf_counter()
        chunks = chunk_text(text)
        result.timings["chunk"] = time.perf_counter() - t0
        result.chunk_count = len(chunks)

        if not chunks:
            result.status = "skipped:no_chunks"
            return result

        # Step 4: embeddings
        t0 = time.perf_counter()
        embeddings = embed_texts(chunks)
        result.timings["embed"] = time.perf_counter() - t0

        # Step 5: entity extraction
        t0 = time.perf_counter()
        entities = extract_entities(text, doc.title)
        result.timings["entities"] = time.perf_counter() - t0
        result.entity_count = len(entities)

        # Resolve metadata
        tag_names = [tag_map.get(tid, f"tag:{tid}") for tid in doc.tag_ids]
        correspondent = corr_map.get(doc.correspondent_id, "") if doc.correspondent_id else ""
        doc_type = dtype_map.get(doc.document_type_id, "") if doc.document_type_id else ""

        # Step 6: write to Neo4j
        t0 = time.perf_counter()
        _write_to_neo4j(
            doc, chunks, embeddings, entities,
            tag_names, correspondent, doc_type,
            text_source=text_source,
            paperless_score=p_score,
            ocr_score=o_score,
        )
        result.timings["neo4j"] = time.perf_counter() - t0

        return result

    except Exception as exc:
        result.status = f"error:{exc}"
        return result


def index_single_document(doc_id: int) -> IndexResult:
    """Index one document end-to-end: fetch metadata, delete existing data, index, compute
    relationships. Used by the webhook and the CLI `document` command."""
    client = PaperlessClient()
    tag_map = client.get_tags()
    corr_map = client.get_correspondents()
    dtype_map = client.get_document_types()
    delete_document(doc_id)
    result = index_document(doc_id, client, tag_map, corr_map, dtype_map)
    if result.status == "indexed":
        compute_related_documents(min_shared_entities=3)
    return result


def _write_to_neo4j(
    doc,
    chunks: list[str],
    embeddings: list[list[float]],
    entities,
    tag_names: list[str],
    correspondent: str,
    doc_type: str,
    text_source: str = "paperless",
    paperless_score: float | None = None,
    ocr_score: float | None = None,
) -> None:
    """Write document, chunks, entities, and relationships to Neo4j.

    All writes run inside a single explicit write transaction to minimise
    round-trips. Loops that previously issued one query per chunk / per tag
    are replaced with UNWIND-based batch queries.
    """
    doc_url = f"{settings.paperless_url.rstrip('/')}/documents/{doc.id}/details"

    # Pre-compute chunk→entity pairs in Python (cheap) so the Cypher can
    # handle all chunk-entity links in one batched UNWIND query.
    entity_data = [{"name": e.name, "type": e.type} for e in entities]
    chunk_entity_pairs: list[dict] = []
    if entity_data:
        for i, chunk in enumerate(chunks):
            chunk_lower = chunk.lower()
            for e in entities:
                if e.name.lower() in chunk_lower:
                    chunk_entity_pairs.append({
                        "chunk_id": f"{doc.id}_{i}",
                        "name": e.name,
                        "type": e.type,
                    })

    chunk_rows = [
        {"chunk_id": f"{doc.id}_{i}", "text": chunk, "pos": i, "embedding": emb}
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings))
    ]

    with get_session() as session:
        with session.begin_transaction() as tx:
            # 1. Upsert Document node
            tx.run("""
                MERGE (d:Document {paperless_id: $pid})
                SET d.title = $title,
                    d.created = $created,
                    d.added = $added,
                    d.modified = $modified,
                    d.page_count = $page_count,
                    d.url = $url,
                    d.text_source = $text_source,
                    d.paperless_quality = $paperless_score,
                    d.ocr_quality = $ocr_score
            """, pid=doc.id, title=doc.title, created=doc.created,
                 added=doc.added, modified=doc.modified, page_count=doc.page_count,
                 url=doc_url, text_source=text_source,
                 paperless_score=paperless_score, ocr_score=ocr_score)

            # 2. Batch-create all Chunk nodes and HAS_CHUNK edges in one query
            tx.run("""
                MATCH (d:Document {paperless_id: $pid})
                UNWIND $chunks AS row
                CREATE (c:Chunk {
                    id: row.chunk_id,
                    document_id: $pid,
                    text: row.text,
                    position: row.pos,
                    embedding: row.embedding
                })
                CREATE (d)-[:HAS_CHUNK]->(c)
            """, pid=doc.id, chunks=chunk_rows)

            # 3. Batch-upsert all Tags and TAGGED_WITH edges in one query
            active_tags = [t for t in tag_names if t]
            if active_tags:
                tx.run("""
                    MATCH (d:Document {paperless_id: $pid})
                    UNWIND $tags AS tag_name
                    MERGE (t:Tag {name: tag_name})
                    MERGE (d)-[:TAGGED_WITH]->(t)
                """, pid=doc.id, tags=active_tags)

            # 4. Upsert Correspondent
            if correspondent:
                tx.run("""
                    MATCH (d:Document {paperless_id: $pid})
                    MERGE (c:Correspondent {name: $name})
                    MERGE (d)-[:FROM]->(c)
                """, pid=doc.id, name=correspondent)

            # 5. Upsert DocumentType
            if doc_type:
                tx.run("""
                    MATCH (d:Document {paperless_id: $pid})
                    MERGE (dt:DocumentType {name: $name})
                    MERGE (d)-[:IS_TYPE]->(dt)
                """, pid=doc.id, name=doc_type)

            # 6. Batch-upsert Entity nodes and Document→Entity MENTIONS edges
            if entity_data:
                tx.run("""
                    MATCH (d:Document {paperless_id: $pid})
                    UNWIND $entities AS ent
                    MERGE (e:Entity {name: ent.name, type: ent.type})
                    MERGE (d)-[:MENTIONS]->(e)
                """, pid=doc.id, entities=entity_data)

            # 7. Batch-create all Chunk→Entity MENTIONS edges in one query
            if chunk_entity_pairs:
                tx.run("""
                    UNWIND $pairs AS pair
                    MATCH (c:Chunk {id: pair.chunk_id})
                    MATCH (e:Entity {name: pair.name, type: pair.type})
                    MERGE (c)-[:MENTIONS]->(e)
                """, pairs=chunk_entity_pairs)

            tx.commit()
