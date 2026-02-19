"""
Tests for graphrag.rag.retriever using testcontainers (real Neo4j) + mocked embeddings.
"""
import pytest
from testcontainers.neo4j import Neo4jContainer

from graphrag.rag.retriever import retrieve, RetrievedContext
import graphrag.neo4j_client as neo4j_client_module
import graphrag.rag.retriever as retriever_module


# ---------------------------------------------------------------------------
# Neo4j container fixture (module-scoped for speed)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def neo4j_container():
    """Start a Neo4j Community container for the test module."""
    with Neo4jContainer("neo4j:5") as container:
        yield container


@pytest.fixture(scope="module")
def neo4j_driver(neo4j_container):
    """Return a connected Neo4j driver for the test Neo4j instance."""
    driver = neo4j_container.get_driver()
    yield driver
    driver.close()


@pytest.fixture(scope="module")
def neo4j_setup(neo4j_driver):
    """
    Seed the test database with a vector index, a Document, Chunk, and Entity.
    """
    with neo4j_driver.session() as session:
        # Create vector index (768 dimensions — same as nomic-embed-text)
        session.run("""
            CREATE VECTOR INDEX chunk_embeddings IF NOT EXISTS
            FOR (c:Chunk) ON (c.embedding)
            OPTIONS {indexConfig: {`vector.dimensions`: 768, `vector.similarity_function`: 'cosine'}}
        """)

        # Seed data
        session.run("""
            MERGE (doc:Document {paperless_id: 42})
            SET doc.title = 'BGE Electric January 2024',
                doc.created = '2024-01-15',
                doc.url = 'http://paperless.test/documents/42/details'

            MERGE (chunk:Chunk {id: 'chunk-42-0'})
            SET chunk.text = 'Your BGE bill for January 2024 was $142.50.',
                chunk.position = 0,
                chunk.embedding = $embedding

            MERGE (doc)-[:HAS_CHUNK]->(chunk)

            MERGE (corr:Correspondent {name: 'BGE'})
            MERGE (doc)-[:FROM]->(corr)

            MERGE (dtype:DocumentType {name: 'Bill'})
            MERGE (doc)-[:IS_TYPE]->(dtype)

            MERGE (tag:Tag {name: 'utilities'})
            MERGE (doc)-[:TAGGED_WITH]->(tag)

            MERGE (ent:Entity {name: 'BGE', type: 'ORG'})
            MERGE (chunk)-[:MENTIONS]->(ent)
        """, embedding=[0.1] * 768)

    yield

    # Teardown: wipe the database
    with neo4j_driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")


# ---------------------------------------------------------------------------
# Helper: redirect graphrag's driver to the test container
# ---------------------------------------------------------------------------

def _patch_graphrag_driver(monkeypatch, neo4j_container):
    """Point graphrag.neo4j_client at the test container and stub embed_text."""
    # Reset any cached driver so get_driver() builds a fresh one pointed at the container
    monkeypatch.setattr(neo4j_client_module, "_driver", None)

    # Patch settings so get_driver() connects to the test container
    import graphrag.config as cfg
    monkeypatch.setattr(cfg.settings, "neo4j_uri", neo4j_container.get_connection_url())
    monkeypatch.setattr(cfg.settings, "neo4j_user", neo4j_container.username)
    monkeypatch.setattr(cfg.settings, "neo4j_password", neo4j_container.password)

    # Return a constant vector that matches our seeded chunk embedding
    monkeypatch.setattr(retriever_module, "embed_text", lambda query: [0.1] * 768)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_retrieve_calls_embed(monkeypatch, neo4j_container, neo4j_setup):
    calls = []
    monkeypatch.setattr(neo4j_client_module, "_driver", None)

    import graphrag.config as cfg
    monkeypatch.setattr(cfg.settings, "neo4j_uri", neo4j_container.get_connection_url())
    monkeypatch.setattr(cfg.settings, "neo4j_user", neo4j_container.username)
    monkeypatch.setattr(cfg.settings, "neo4j_password", neo4j_container.password)

    def recording_embed(q):
        calls.append(q)
        return [0.1] * 768

    monkeypatch.setattr(retriever_module, "embed_text", recording_embed)

    retrieve("BGE bill January", top_k=5)
    assert len(calls) == 1
    assert calls[0] == "BGE bill January"


def test_retrieve_returns_contexts(monkeypatch, neo4j_container, neo4j_setup):
    _patch_graphrag_driver(monkeypatch, neo4j_container)
    contexts = retrieve("BGE bill", top_k=5)
    assert len(contexts) >= 1
    ctx = contexts[0]
    assert isinstance(ctx, RetrievedContext)
    assert ctx.document_title == "BGE Electric January 2024"
    assert "BGE" in ctx.chunk_text or "bill" in ctx.chunk_text.lower()


def test_retrieve_url_propagated(monkeypatch, neo4j_container, neo4j_setup):
    _patch_graphrag_driver(monkeypatch, neo4j_container)
    contexts = retrieve("BGE bill", top_k=5)
    assert len(contexts) >= 1
    assert contexts[0].document_url == "http://paperless.test/documents/42/details"


def test_retrieve_filters_empty_text(monkeypatch, neo4j_container, neo4j_setup):
    """Rows with empty chunk_text must be skipped."""
    # Insert a chunk with empty text into the test DB
    with neo4j_container.get_driver().session() as session:
        session.run("""
            MERGE (doc:Document {paperless_id: 99})
            SET doc.title = 'Empty Chunk Doc', doc.created = '2024-06-01', doc.url = ''
            MERGE (chunk:Chunk {id: 'chunk-99-0'})
            SET chunk.text = '', chunk.position = 0, chunk.embedding = $embedding
            MERGE (doc)-[:HAS_CHUNK]->(chunk)
        """, embedding=[0.1] * 768)

    _patch_graphrag_driver(monkeypatch, neo4j_container)
    contexts = retrieve("BGE bill", top_k=10)
    # No context should have empty chunk_text
    assert all(ctx.chunk_text for ctx in contexts)


def test_retrieve_deduplicates_chunks(monkeypatch, neo4j_container, neo4j_setup):
    """Two chunks with the same first 200 chars → only one context returned."""
    text = "A" * 250
    with neo4j_container.get_driver().session() as session:
        session.run("""
            MERGE (doc:Document {paperless_id: 77})
            SET doc.title = 'Dup Doc', doc.created = '2024-07-01', doc.url = ''
            MERGE (c1:Chunk {id: 'dup-chunk-1'})
            SET c1.text = $text, c1.position = 0, c1.embedding = $embedding
            MERGE (c2:Chunk {id: 'dup-chunk-2'})
            SET c2.text = $text, c2.position = 1, c2.embedding = $embedding
            MERGE (doc)-[:HAS_CHUNK]->(c1)
            MERGE (doc)-[:HAS_CHUNK]->(c2)
        """, text=text, embedding=[0.1] * 768)

    _patch_graphrag_driver(monkeypatch, neo4j_container)
    contexts = retrieve("AAAA", top_k=10)
    dup_contexts = [c for c in contexts if c.chunk_text == text]
    assert len(dup_contexts) <= 1


def test_retrieve_respects_top_k(monkeypatch, neo4j_container, neo4j_setup):
    """top_k=1 should return at most 1 result."""
    _patch_graphrag_driver(monkeypatch, neo4j_container)
    contexts = retrieve("BGE bill", top_k=1)
    assert len(contexts) <= 1
