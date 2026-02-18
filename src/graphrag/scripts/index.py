"""
Indexer CLI for Paperless-ngx → Neo4j GraphRAG pipeline.

Usage:
    uv run graphrag-index all           # Full reindex of all documents
    uv run graphrag-index update        # Only index new/modified documents
    uv run graphrag-index document 42   # Index a single document by ID
    uv run graphrag-index stats         # Show Neo4j graph statistics
"""
from __future__ import annotations

import sys
from typing import Optional

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table

from graphrag.config import settings
from graphrag.ingestion.paperless import PaperlessClient
from graphrag.ingestion.chunker import chunk_text
from graphrag.ingestion.embeddings import embed_texts
from graphrag.ingestion.extractor import extract_entities
from graphrag.ingestion.ocr import ocr_document
from graphrag.ingestion.quality import select_best_text, text_quality_score
from graphrag.neo4j_client import get_session, delete_document, compute_related_documents, close_driver

app = typer.Typer(help="GraphRAG indexer for Paperless-ngx documents")
console = Console()


# ---------------------------------------------------------------------------
# Core indexing logic
# ---------------------------------------------------------------------------

def _get_indexed_modifications() -> dict[int, str]:
    """Return {paperless_id: modified_datetime} for all already-indexed documents."""
    with get_session() as session:
        result = session.run(
            "MATCH (d:Document) RETURN d.paperless_id AS pid, d.modified AS modified"
        )
        return {row["pid"]: row["modified"] for row in result}


def _index_document(
    doc_id: int,
    client: PaperlessClient,
    tag_map: dict[int, str],
    corr_map: dict[int, str],
    dtype_map: dict[int, str],
) -> str:
    """
    Index a single document. Returns a status string: 'indexed', 'skipped', or 'error:<msg>'.
    """
    try:
        doc = client.get_document(doc_id)
        paperless_text = doc.content

        text = paperless_text
        text_source = "paperless"
        p_score = text_quality_score(paperless_text)
        o_score: float | None = None

        # --- Optional vision OCR ---
        if settings.ocr_enabled:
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
                # OCR failure is non-fatal; fall back to Paperless text
                console.print(
                    f"[yellow]  OCR failed for doc {doc_id}, using Paperless text: {ocr_err}[/yellow]"
                )

        if not text.strip():
            return "skipped:no_content"

        # Chunk the document
        chunks = chunk_text(text)
        if not chunks:
            return "skipped:no_chunks"

        # Generate embeddings for all chunks in one batch
        embeddings = embed_texts(chunks)

        # Extract entities
        entities = extract_entities(text, doc.title)

        # Resolve metadata
        tag_names = [tag_map.get(tid, f"tag:{tid}") for tid in doc.tag_ids]
        correspondent = corr_map.get(doc.correspondent_id, "") if doc.correspondent_id else ""
        doc_type = dtype_map.get(doc.document_type_id, "") if doc.document_type_id else ""

        # Write to Neo4j
        _write_to_neo4j(
            doc, chunks, embeddings, entities,
            tag_names, correspondent, doc_type,
            text_source=text_source,
            paperless_score=p_score,
            ocr_score=o_score,
        )
        return "indexed"

    except Exception as exc:
        return f"error:{exc}"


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
    """Write document, chunks, entities, and relationships to Neo4j."""
    with get_session() as session:
        # Upsert Document node
        doc_url = f"{settings.paperless_url.rstrip('/')}/documents/{doc.id}/details"
        session.run("""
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
             url=doc_url,
             text_source=text_source,
             paperless_score=paperless_score,
             ocr_score=ocr_score)

        # Create Chunk nodes
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            session.run("""
                MATCH (d:Document {paperless_id: $pid})
                CREATE (c:Chunk {
                    id: $chunk_id,
                    document_id: $pid,
                    text: $text,
                    position: $pos,
                    embedding: $embedding
                })
                CREATE (d)-[:HAS_CHUNK]->(c)
            """, pid=doc.id, chunk_id=f"{doc.id}_{i}", text=chunk,
                 pos=i, embedding=embedding)

        # Upsert Tags and link
        for tag_name in tag_names:
            if not tag_name:
                continue
            session.run("""
                MATCH (d:Document {paperless_id: $pid})
                MERGE (t:Tag {name: $name})
                MERGE (d)-[:TAGGED_WITH]->(t)
            """, pid=doc.id, name=tag_name)

        # Upsert Correspondent and link
        if correspondent:
            session.run("""
                MATCH (d:Document {paperless_id: $pid})
                MERGE (c:Correspondent {name: $name})
                MERGE (d)-[:FROM]->(c)
            """, pid=doc.id, name=correspondent)

        # Upsert DocumentType and link
        if doc_type:
            session.run("""
                MATCH (d:Document {paperless_id: $pid})
                MERGE (dt:DocumentType {name: $name})
                MERGE (d)-[:IS_TYPE]->(dt)
            """, pid=doc.id, name=doc_type)

        # Upsert Entity nodes and link to Document + Chunks
        entity_data = [{"name": e.name, "type": e.type} for e in entities]

        if entity_data:
            # Link entities to the document
            session.run("""
                MATCH (d:Document {paperless_id: $pid})
                UNWIND $entities AS ent
                MERGE (e:Entity {name: ent.name, type: ent.type})
                MERGE (d)-[:MENTIONS]->(e)
            """, pid=doc.id, entities=entity_data)

            # Link entities to the chunks that mention them (heuristic: any chunk containing entity name)
            for i, chunk in enumerate(chunks):
                chunk_lower = chunk.lower()
                chunk_entities = [
                    {"name": e.name, "type": e.type}
                    for e in entities
                    if e.name.lower() in chunk_lower
                ]
                if chunk_entities:
                    session.run("""
                        MATCH (c:Chunk {id: $chunk_id})
                        UNWIND $entities AS ent
                        MATCH (e:Entity {name: ent.name, type: ent.type})
                        MERGE (c)-[:MENTIONS]->(e)
                    """, chunk_id=f"{doc.id}_{i}", entities=chunk_entities)


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------

@app.command()
def all(
    batch_size: int = typer.Option(25, help="Documents per API page"),
):
    """Full reindex: re-index every document in Paperless (overwrites existing)."""
    client = PaperlessClient()

    console.print("[bold]Loading Paperless metadata...[/bold]")
    tag_map = client.get_tags()
    corr_map = client.get_correspondents()
    dtype_map = client.get_document_types()
    total = client.get_document_count()

    console.print(f"Found [bold]{total}[/bold] documents to index.")

    stats = {"indexed": 0, "skipped": 0, "errors": 0}

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Indexing...", total=total)

        for doc in client.iter_documents(page_size=batch_size):
            # Remove existing data for this document before re-indexing
            delete_document(doc.id)

            progress.update(task, description=f"[cyan]{doc.title[:50]}[/cyan]")
            status = _index_document(doc.id, client, tag_map, corr_map, dtype_map)

            if status == "indexed":
                stats["indexed"] += 1
            elif status.startswith("skipped"):
                stats["skipped"] += 1
            else:
                stats["errors"] += 1
                console.print(f"[red]Error on doc {doc.id}: {status}[/red]")

            progress.advance(task)

    console.print("\n[bold]Computing document relationships...[/bold]")
    related_count = compute_related_documents(min_shared_entities=3)
    console.print(f"Created/updated [bold]{related_count}[/bold] RELATED_TO relationships.")

    console.print("\n[bold green]Indexing complete![/bold green]")
    console.print(f"  Indexed:  {stats['indexed']}")
    console.print(f"  Skipped:  {stats['skipped']}")
    console.print(f"  Errors:   {stats['errors']}")
    close_driver()


@app.command()
def update(
    batch_size: int = typer.Option(25, help="Documents per API page"),
):
    """Incremental update: only index documents not yet indexed or modified since last run."""
    client = PaperlessClient()

    console.print("[bold]Loading indexed document state...[/bold]")
    indexed = _get_indexed_modifications()
    tag_map = client.get_tags()
    corr_map = client.get_correspondents()
    dtype_map = client.get_document_types()

    stats = {"indexed": 0, "skipped": 0, "errors": 0}
    processed = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Scanning documents...", total=None)

        for doc in client.iter_documents(page_size=batch_size):
            processed += 1
            existing_modified = indexed.get(doc.id)

            # Skip if already indexed and not modified
            if existing_modified and existing_modified >= doc.modified:
                stats["skipped"] += 1
                progress.advance(task)
                continue

            # Remove stale data if re-indexing
            if existing_modified:
                delete_document(doc.id)

            progress.update(task, description=f"[cyan]{doc.title[:50]}[/cyan]")
            status = _index_document(doc.id, client, tag_map, corr_map, dtype_map)

            if status == "indexed":
                stats["indexed"] += 1
            elif status.startswith("skipped"):
                stats["skipped"] += 1
            else:
                stats["errors"] += 1
                console.print(f"[red]Error on doc {doc.id}: {status}[/red]")

            progress.advance(task)

    if stats["indexed"] > 0:
        console.print("\n[bold]Computing document relationships...[/bold]")
        related_count = compute_related_documents(min_shared_entities=3)
        console.print(f"Created/updated [bold]{related_count}[/bold] RELATED_TO relationships.")

    console.print("\n[bold green]Update complete![/bold green]")
    console.print(f"  Scanned:  {processed}")
    console.print(f"  Indexed:  {stats['indexed']}")
    console.print(f"  Skipped:  {stats['skipped']}")
    console.print(f"  Errors:   {stats['errors']}")
    close_driver()


@app.command()
def document(
    doc_id: int = typer.Argument(..., help="Paperless document ID to index"),
):
    """Index a single document by its Paperless ID."""
    client = PaperlessClient()
    tag_map = client.get_tags()
    corr_map = client.get_correspondents()
    dtype_map = client.get_document_types()

    console.print(f"Indexing document [bold]{doc_id}[/bold]...")
    delete_document(doc_id)
    status = _index_document(doc_id, client, tag_map, corr_map, dtype_map)

    if status == "indexed":
        console.print("[green]Successfully indexed.[/green]")
        compute_related_documents(min_shared_entities=3)
    elif status.startswith("skipped"):
        console.print(f"[yellow]Skipped: {status}[/yellow]")
    else:
        console.print(f"[red]Error: {status}[/red]")
        sys.exit(1)

    close_driver()


@app.command()
def stats():
    """Show Neo4j graph statistics."""
    with get_session() as session:
        counts = {}
        for label in ["Document", "Chunk", "Entity", "Tag", "Correspondent", "DocumentType"]:
            result = session.run(f"MATCH (n:{label}) RETURN count(n) AS cnt")
            row = result.single()
            counts[label] = row["cnt"] if row else 0

        rel_result = session.run(
            "MATCH ()-[r:RELATED_TO]->() RETURN count(r) AS cnt"
        )
        rel_row = rel_result.single()
        counts["RELATED_TO relationships"] = rel_row["cnt"] if rel_row else 0

    table = Table(title="Neo4j Graph Statistics")
    table.add_column("Node/Relationship", style="cyan")
    table.add_column("Count", justify="right", style="green")
    for label, count in counts.items():
        table.add_row(label, str(count))

    console.print(table)
    close_driver()
