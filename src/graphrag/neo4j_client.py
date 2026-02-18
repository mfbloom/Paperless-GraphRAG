from contextlib import contextmanager
from typing import Generator

from neo4j import GraphDatabase, Driver, Session

from graphrag.config import settings


_driver: Driver | None = None


def get_driver() -> Driver:
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )
    return _driver


def close_driver() -> None:
    global _driver
    if _driver is not None:
        _driver.close()
        _driver = None


@contextmanager
def get_session() -> Generator[Session, None, None]:
    driver = get_driver()
    with driver.session() as session:
        yield session


def setup_schema() -> None:
    """Create constraints and vector index. Safe to run multiple times (IF NOT EXISTS)."""
    with get_session() as session:
        # Uniqueness constraints
        session.run("""
            CREATE CONSTRAINT document_paperless_id IF NOT EXISTS
            FOR (d:Document) REQUIRE d.paperless_id IS UNIQUE
        """)
        session.run("""
            CREATE CONSTRAINT tag_name IF NOT EXISTS
            FOR (t:Tag) REQUIRE t.name IS UNIQUE
        """)
        session.run("""
            CREATE CONSTRAINT correspondent_name IF NOT EXISTS
            FOR (c:Correspondent) REQUIRE c.name IS UNIQUE
        """)
        session.run("""
            CREATE CONSTRAINT document_type_name IF NOT EXISTS
            FOR (dt:DocumentType) REQUIRE dt.name IS UNIQUE
        """)

        # Composite index on Entity (name, type) for fast MERGE lookups.
        # NODE KEY is Enterprise-only; Community Edition uses a plain index here.
        # MERGE statements enforce logical uniqueness at query time.
        session.run("""
            CREATE INDEX entity_name_type IF NOT EXISTS
            FOR (e:Entity) ON (e.name, e.type)
        """)

        # Vector index on Chunk.embedding
        session.run(f"""
            CREATE VECTOR INDEX chunk_embeddings IF NOT EXISTS
            FOR (c:Chunk) ON c.embedding
            OPTIONS {{
                indexConfig: {{
                    `vector.dimensions`: {settings.embed_dimensions},
                    `vector.similarity_function`: 'cosine'
                }}
            }}
        """)

        # Regular index on Chunk for document lookups
        session.run("""
            CREATE INDEX chunk_doc_id IF NOT EXISTS
            FOR (c:Chunk) ON c.document_id
        """)

        print("Schema setup complete.")


def delete_document(paperless_id: int) -> None:
    """Remove a document and all its chunks before re-indexing."""
    with get_session() as session:
        session.run("""
            MATCH (d:Document {paperless_id: $pid})
            OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk)
            DETACH DELETE c, d
        """, pid=paperless_id)


def compute_related_documents(min_shared_entities: int = 3) -> int:
    """
    Create or update RELATED_TO edges between documents that share >= min_shared_entities.
    Returns the number of relationships created/updated.
    """
    with get_session() as session:
        result = session.run("""
            MATCH (d1:Document)-[:MENTIONS]->(e:Entity)<-[:MENTIONS]-(d2:Document)
            WHERE elementId(d1) < elementId(d2)
            WITH d1, d2, count(e) AS shared
            WHERE shared >= $min_shared
            MERGE (d1)-[r:RELATED_TO]-(d2)
            SET r.weight = shared
            RETURN count(r) AS total
        """, min_shared=min_shared_entities)
        row = result.single()
        return row["total"] if row else 0
