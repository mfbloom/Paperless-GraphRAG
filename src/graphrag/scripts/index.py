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
import time
from dataclasses import dataclass, field
from typing import Optional

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn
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


@dataclass
class _IndexResult:
    status: str                          # 'indexed', 'skipped:<reason>', 'error:<msg>'
    chunk_count: int = 0
    entity_count: int = 0
    text_source: str = "paperless"
    timings: dict[str, float] = field(default_factory=dict)   # step → seconds

    @property
    def total_time(self) -> float:
        return sum(self.timings.values())


def _fmt(seconds: float) -> str:
    """Format a duration: ms below 1 s, else s with one decimal."""
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    return f"{seconds:.1f}s"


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
) -> _IndexResult:
    """
    Index a single document. Returns an _IndexResult with status, counts, and per-step timings.
    """
    result = _IndexResult(status="indexed")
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
                console.print(
                    f"[yellow]  OCR failed for doc {doc_id}, using Paperless text: {ocr_err}[/yellow]"
                )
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


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------

def _print_doc_summary(doc_id: int, title: str, res: _IndexResult) -> None:
    """Print a compact one-line timing summary for a processed document."""
    if res.status == "indexed":
        parts = [f"fetch {_fmt(res.timings.get('fetch', 0))}"]
        if "ocr" in res.timings:
            parts.append(f"ocr {_fmt(res.timings['ocr'])} [{res.text_source}]")
        parts.append(f"chunk {_fmt(res.timings.get('chunk', 0))} ({res.chunk_count})")
        parts.append(f"embed {_fmt(res.timings.get('embed', 0))}")
        parts.append(f"entities {_fmt(res.timings.get('entities', 0))} ({res.entity_count})")
        parts.append(f"neo4j {_fmt(res.timings.get('neo4j', 0))}")
        detail = " | ".join(parts)
        console.print(
            f"  [dim]#{doc_id}[/dim] [cyan]{title[:45]}[/cyan]  "
            f"[green]✓[/green] [dim]{detail}[/dim]  "
            f"[bold]{_fmt(res.total_time)}[/bold]"
        )
    elif res.status.startswith("skipped"):
        reason = res.status.split(":", 1)[1]
        console.print(
            f"  [dim]#{doc_id}[/dim] [cyan]{title[:45]}[/cyan]  "
            f"[yellow]⊘ skipped ({reason})[/yellow]"
        )
    else:
        console.print(
            f"  [dim]#{doc_id}[/dim] [cyan]{title[:45]}[/cyan]  "
            f"[red]✗ {res.status}[/red]"
        )


@app.command()
def all(
    batch_size: int = typer.Option(25, help="Documents per API page"),
):
    """Full reindex: re-index every document in Paperless (overwrites existing)."""
    client = PaperlessClient()

    console.print("[bold]Loading Paperless metadata...[/bold]")
    t0 = time.perf_counter()
    tag_map = client.get_tags()
    corr_map = client.get_correspondents()
    dtype_map = client.get_document_types()
    total = client.get_document_count()
    console.print(
        f"Found [bold]{total}[/bold] documents  "
        f"[dim]({len(tag_map)} tags, {len(corr_map)} correspondents, "
        f"{len(dtype_map)} types — {_fmt(time.perf_counter() - t0)})[/dim]"
    )

    stats = {"indexed": 0, "skipped": 0, "errors": 0}

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Indexing...", total=total)

        for doc in client.iter_documents(page_size=batch_size):
            delete_document(doc.id)
            progress.update(task, description=f"[cyan]{doc.title[:50]}[/cyan]")

            res = _index_document(doc.id, client, tag_map, corr_map, dtype_map)
            _print_doc_summary(doc.id, doc.title, res)

            if res.status == "indexed":
                stats["indexed"] += 1
            elif res.status.startswith("skipped"):
                stats["skipped"] += 1
            else:
                stats["errors"] += 1

            progress.advance(task)

    console.print("\n[bold]Computing document relationships...[/bold]")
    t0 = time.perf_counter()
    related_count = compute_related_documents(min_shared_entities=3)
    console.print(
        f"Created/updated [bold]{related_count}[/bold] RELATED_TO relationships  "
        f"[dim]({_fmt(time.perf_counter() - t0)})[/dim]"
    )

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
    t0 = time.perf_counter()
    indexed = _get_indexed_modifications()
    tag_map = client.get_tags()
    corr_map = client.get_correspondents()
    dtype_map = client.get_document_types()
    console.print(
        f"[dim]{len(indexed)} already indexed  "
        f"({_fmt(time.perf_counter() - t0)})[/dim]"
    )

    stats = {"indexed": 0, "skipped": 0, "errors": 0}
    processed = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Scanning documents...", total=None)

        for doc in client.iter_documents(page_size=batch_size):
            processed += 1
            existing_modified = indexed.get(doc.id)

            if existing_modified and existing_modified >= doc.modified:
                stats["skipped"] += 1
                progress.update(task, description=f"[dim]skip #{doc.id}[/dim]")
                progress.advance(task)
                continue

            if existing_modified:
                delete_document(doc.id)

            progress.update(task, description=f"[cyan]{doc.title[:50]}[/cyan]")
            res = _index_document(doc.id, client, tag_map, corr_map, dtype_map)
            _print_doc_summary(doc.id, doc.title, res)

            if res.status == "indexed":
                stats["indexed"] += 1
            elif res.status.startswith("skipped"):
                stats["skipped"] += 1
            else:
                stats["errors"] += 1

            progress.advance(task)

    if stats["indexed"] > 0:
        console.print("\n[bold]Computing document relationships...[/bold]")
        t0 = time.perf_counter()
        related_count = compute_related_documents(min_shared_entities=3)
        console.print(
            f"Created/updated [bold]{related_count}[/bold] RELATED_TO relationships  "
            f"[dim]({_fmt(time.perf_counter() - t0)})[/dim]"
        )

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

    t0 = time.perf_counter()
    tag_map = client.get_tags()
    corr_map = client.get_correspondents()
    dtype_map = client.get_document_types()
    console.print(
        f"[bold]Indexing document #{doc_id}[/bold]  "
        f"[dim](metadata loaded in {_fmt(time.perf_counter() - t0)})[/dim]"
    )

    delete_document(doc_id)
    res = _index_document(doc_id, client, tag_map, corr_map, dtype_map)

    # Verbose step-by-step breakdown
    step_labels = {
        "fetch":    "Fetch document",
        "ocr":      "Vision OCR",
        "chunk":    "Chunking",
        "embed":    "Embeddings",
        "entities": "Entity extraction",
        "neo4j":    "Write to Neo4j",
    }
    for step, label in step_labels.items():
        if step not in res.timings:
            continue
        t = res.timings[step]
        detail = ""
        if step == "chunk":
            detail = f"  ({res.chunk_count} chunks)"
        elif step == "embed":
            detail = f"  ({res.chunk_count} vectors)"
        elif step == "entities":
            detail = f"  ({res.entity_count} entities)"
        elif step == "ocr":
            detail = f"  → {res.text_source}"
        console.print(f"  [green]✓[/green] {label:<22} [bold]{_fmt(t)}[/bold]{detail}")

    console.print(f"  {'':22} [dim]──────[/dim]")
    console.print(f"  {'Total':22} [bold]{_fmt(res.total_time)}[/bold]")

    if res.status == "indexed":
        console.print("\n[bold]Computing document relationships...[/bold]")
        t0 = time.perf_counter()
        compute_related_documents(min_shared_entities=3)
        console.print(f"[dim]({_fmt(time.perf_counter() - t0)})[/dim]")
        console.print("\n[bold green]Successfully indexed.[/bold green]")
    elif res.status.startswith("skipped"):
        reason = res.status.split(":", 1)[1]
        console.print(f"\n[yellow]Skipped: {reason}[/yellow]")
    else:
        console.print(f"\n[red]Error: {res.status}[/red]")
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
