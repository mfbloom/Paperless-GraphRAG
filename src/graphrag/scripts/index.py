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
from typing import Optional

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn
from rich.table import Table

from graphrag.config import settings
from graphrag.ingestion.paperless import PaperlessClient
from graphrag.ingestion.indexer import IndexResult as _IndexResult, index_document as _index_document, index_single_document
from graphrag.neo4j_client import get_session, delete_document, compute_related_documents, close_driver

app = typer.Typer(help="GraphRAG indexer for Paperless-ngx documents")
console = Console()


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
    console.print(f"[bold]Indexing document #{doc_id}[/bold]")
    res = index_single_document(doc_id)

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
