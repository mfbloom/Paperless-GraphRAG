"""
Hybrid retrieval: vector similarity search on chunks + graph traversal for context enrichment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from graphrag.config import settings
from graphrag.ingestion.embeddings import embed_text
from graphrag.neo4j_client import get_session


@dataclass
class RetrievedContext:
    chunk_text: str
    document_title: str
    document_id: int
    document_url: str
    document_date: str
    correspondent: str
    document_type: str
    tags: list[str] = field(default_factory=list)
    entities: list[dict] = field(default_factory=list)
    score: float = 0.0


def retrieve(query: str, top_k: int | None = None) -> list[RetrievedContext]:
    """
    Retrieve relevant document chunks for a query.

    Pipeline:
    1. Embed query with Ollama nomic-embed-text
    2. Vector similarity search on Chunk nodes
    3. For each chunk, graph-hop to get document metadata + related entities
    4. Return deduplicated, ranked contexts

    Args:
        query: The user's natural language question.
        top_k: Number of chunks to retrieve (defaults to settings.top_k_chunks).

    Returns:
        List of RetrievedContext objects ordered by relevance score.
    """
    top_k = top_k or settings.top_k_chunks
    query_embedding = embed_text(query)

    with get_session() as session:
        result = session.run(
            """
            CALL db.index.vector.queryNodes('chunk_embeddings', $top_k, $embedding)
            YIELD node AS chunk, score
            MATCH (doc:Document)-[:HAS_CHUNK]->(chunk)
            OPTIONAL MATCH (chunk)-[:MENTIONS]->(entity:Entity)
            OPTIONAL MATCH (doc)-[:FROM]->(corr:Correspondent)
            OPTIONAL MATCH (doc)-[:IS_TYPE]->(dtype:DocumentType)
            OPTIONAL MATCH (doc)-[:TAGGED_WITH]->(tag:Tag)
            RETURN
                chunk.text          AS chunk_text,
                chunk.position      AS position,
                score,
                doc.paperless_id    AS doc_id,
                doc.title           AS doc_title,
                doc.created         AS doc_created,
                doc.url             AS doc_url,
                corr.name           AS correspondent,
                dtype.name          AS document_type,
                collect(DISTINCT {name: entity.name, type: entity.type}) AS entities,
                collect(DISTINCT tag.name) AS tags
            ORDER BY score DESC
            """,
            embedding=query_embedding,
            top_k=top_k,
        )

        contexts: list[RetrievedContext] = []
        seen_chunks: set[str] = set()

        for row in result:
            chunk_text = row["chunk_text"] or ""
            if not chunk_text:
                continue

            # Deduplicate identical chunk texts
            key = chunk_text[:200]
            if key in seen_chunks:
                continue
            seen_chunks.add(key)

            entities = [e for e in row["entities"] if e.get("name")]
            tags = [t for t in row["tags"] if t]

            contexts.append(RetrievedContext(
                chunk_text=chunk_text,
                document_title=row["doc_title"] or "Unknown",
                document_id=row["doc_id"] or 0,
                document_url=row["doc_url"] or "",
                document_date=row["doc_created"] or "",
                correspondent=row["correspondent"] or "",
                document_type=row["document_type"] or "",
                tags=tags,
                entities=entities,
                score=row["score"],
            ))

    return contexts


def retrieve_by_entity(entity_name: str, entity_type: str | None = None) -> list[dict]:
    """
    Find documents mentioning a specific entity.

    Returns list of {title, date, correspondent, paperless_id} dicts.
    """
    with get_session() as session:
        if entity_type:
            result = session.run("""
                MATCH (e:Entity {name: $name, type: $type})<-[:MENTIONS]-(d:Document)
                OPTIONAL MATCH (d)-[:FROM]->(c:Correspondent)
                RETURN d.paperless_id AS id, d.title AS title, d.created AS date, c.name AS correspondent
                ORDER BY d.created DESC
            """, name=entity_name, type=entity_type)
        else:
            result = session.run("""
                MATCH (e:Entity)<-[:MENTIONS]-(d:Document)
                WHERE toLower(e.name) = toLower($name)
                OPTIONAL MATCH (d)-[:FROM]->(c:Correspondent)
                RETURN d.paperless_id AS id, d.title AS title, d.created AS date, c.name AS correspondent
                ORDER BY d.created DESC
            """, name=entity_name)

        return [dict(row) for row in result]
