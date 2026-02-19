"""
Interactive ontology explorer for indexed Paperless-ngx documents.

Usage:
    uv run graphrag-explore              # search by title
    uv run graphrag-explore 42           # open document #42 directly
"""
from __future__ import annotations

from collections import defaultdict

import typer
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from graphrag.neo4j_client import get_session, close_driver

app = typer.Typer(add_completion=False)
console = Console()

# Max entities shown per type before "... (+N more)"
_ENTITY_PREVIEW = 5


# ---------------------------------------------------------------------------
# Neo4j queries
# ---------------------------------------------------------------------------

def _fetch_ontology(doc_id: int) -> dict | None:
    """Return full ontology data for a document, or None if not found."""
    with get_session() as session:
        row = session.run(
            """
            MATCH (d:Document {paperless_id: $pid})
            OPTIONAL MATCH (d)-[:FROM]->(corr:Correspondent)
            OPTIONAL MATCH (d)-[:IS_TYPE]->(dtype:DocumentType)
            OPTIONAL MATCH (d)-[:TAGGED_WITH]->(tag:Tag)
            OPTIONAL MATCH (d)-[:MENTIONS]->(ent:Entity)
            OPTIONAL MATCH (d)-[:HAS_CHUNK]->(chunk:Chunk)
            RETURN
                d.title            AS title,
                d.created          AS created,
                d.url              AS url,
                d.text_source      AS text_source,
                d.paperless_quality AS paperless_quality,
                d.ocr_quality      AS ocr_quality,
                d.page_count       AS page_count,
                corr.name          AS correspondent,
                dtype.name         AS document_type,
                collect(DISTINCT tag.name)                           AS tags,
                collect(DISTINCT {name: ent.name, type: ent.type})  AS entities,
                count(DISTINCT chunk)                                AS chunk_count
            """,
            pid=doc_id,
        ).single()

        if row is None or row["title"] is None:
            return None

        related = list(session.run(
            """
            MATCH (d:Document {paperless_id: $pid})-[r:RELATED_TO]-(other:Document)
            RETURN other.paperless_id AS id, other.title AS title, r.weight AS shared
            ORDER BY shared DESC
            LIMIT 10
            """,
            pid=doc_id,
        ))

        entities = [
            e for e in row["entities"]
            if e.get("name") and e.get("type")
        ]
        tags = [t for t in row["tags"] if t]

        return {
            "id": doc_id,
            "title": row["title"],
            "created": row["created"] or "",
            "url": row["url"] or "",
            "text_source": row["text_source"] or "paperless",
            "paperless_quality": row["paperless_quality"],
            "ocr_quality": row["ocr_quality"],
            "page_count": row["page_count"] or 0,
            "correspondent": row["correspondent"] or "",
            "document_type": row["document_type"] or "",
            "tags": tags,
            "entities": entities,
            "chunk_count": row["chunk_count"],
            "related": [dict(r) for r in related],
        }


def _search_documents(query: str) -> list[dict]:
    """Return documents whose title contains the query string (case-insensitive)."""
    with get_session() as session:
        rows = session.run(
            """
            MATCH (d:Document)
            WHERE toLower(d.title) CONTAINS toLower($title_search)
            OPTIONAL MATCH (d)-[:FROM]->(corr:Correspondent)
            RETURN d.paperless_id AS id, d.title AS title,
                   d.created AS created, corr.name AS correspondent
            ORDER BY d.created DESC
            LIMIT 25
            """,
            title_search=query,
        )
        return [dict(r) for r in rows]


def _list_recent(limit: int = 25) -> list[dict]:
    """Return the most recently created documents."""
    with get_session() as session:
        rows = session.run(
            """
            MATCH (d:Document)
            OPTIONAL MATCH (d)-[:FROM]->(corr:Correspondent)
            RETURN d.paperless_id AS id, d.title AS title,
                   d.created AS created, corr.name AS correspondent
            ORDER BY d.created DESC
            LIMIT $limit
            """,
            limit=limit,
        )
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def _render_header(doc: dict) -> Panel:
    """Render the document metadata panel."""
    quality_str = f"{doc['paperless_quality']:.2f}" if doc["paperless_quality"] is not None else "—"
    if doc["ocr_quality"] is not None:
        quality_str += f" → {doc['ocr_quality']:.2f} (ocr)"

    meta_table = Table.grid(padding=(0, 2))
    meta_table.add_column(style="dim")
    meta_table.add_column()
    meta_table.add_column(style="dim")
    meta_table.add_column()

    meta_table.add_row(
        "Date", doc["created"] or "—",
        "Correspondent", doc["correspondent"] or "—",
    )
    meta_table.add_row(
        "Type", doc["document_type"] or "—",
        "Pages", str(doc["page_count"]),
    )
    meta_table.add_row(
        "Chunks", str(doc["chunk_count"]),
        "Source", f"{doc['text_source']}  quality {quality_str}",
    )
    if doc["tags"]:
        meta_table.add_row("Tags", ", ".join(doc["tags"]), "", "")
    if doc["url"]:
        meta_table.add_row("URL", f"[link={doc['url']}]{doc['url']}[/link]", "", "")

    title_text = Text(doc["title"], style="bold")
    title_text.append(f"  #{doc['id']}", style="dim")

    from rich.console import Group
    content = Group(title_text, Text(""), meta_table)
    return Panel(content, title="Document", border_style="cyan", expand=False)


def _render_ontology_tree(doc: dict) -> Tree:
    """Build a Rich Tree showing the full graph neighbourhood."""
    root = Tree(
        f"[bold cyan]#{doc['id']}[/bold cyan] [bold]{doc['title']}[/bold]",
        guide_style="dim",
    )

    # Correspondent
    if doc["correspondent"]:
        corr_branch = root.add("[dim]Correspondent[/dim]")
        corr_branch.add(f"[green]{doc['correspondent']}[/green]")

    # Document type
    if doc["document_type"]:
        type_branch = root.add("[dim]Type[/dim]")
        type_branch.add(f"[green]{doc['document_type']}[/green]")

    # Tags
    if doc["tags"]:
        tag_branch = root.add(f"[dim]Tags[/dim] [dim]({len(doc['tags'])})[/dim]")
        for tag in sorted(doc["tags"]):
            tag_branch.add(f"[yellow]{tag}[/yellow]")

    # Entities — grouped by type; guard against any None name/type that slipped through
    entities = [e for e in doc["entities"] if e.get("name") and e.get("type")]
    if entities:
        by_type: dict[str, list[str]] = defaultdict(list)
        for e in entities:
            by_type[e["type"]].append(e["name"])
        for names in by_type.values():
            names.sort()

        ent_branch = root.add(
            f"[dim]Entities[/dim] [dim]({len(entities)})[/dim]"
        )
        for etype in sorted(by_type):
            names = by_type[etype]
            type_branch = ent_branch.add(
                f"[magenta]{etype}[/magenta] [dim]({len(names)})[/dim]"
            )
            for name in names[:_ENTITY_PREVIEW]:
                type_branch.add(name)
            remainder = len(names) - _ENTITY_PREVIEW
            if remainder > 0:
                type_branch.add(f"[dim]… +{remainder} more[/dim]")
    else:
        root.add("[dim]Entities[/dim]  [dim italic]none indexed[/dim italic]")

    # Related documents
    related = doc["related"]
    if related:
        rel_branch = root.add(
            f"[dim]Related Documents[/dim] [dim]({len(related)})[/dim]"
        )
        for r in related:
            rel_branch.add(
                f"[cyan]#{r['id']}[/cyan]  {r['title']}  "
                f"[dim]{r['shared']} shared entit{'y' if r['shared'] == 1 else 'ies'}[/dim]"
            )
    else:
        root.add("[dim]Related Documents[/dim]  [dim italic]none[/dim italic]")

    return root


def _render_search_results(results: list[dict]) -> Table:
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    table.add_column("#", style="cyan", width=6)
    table.add_column("Title")
    table.add_column("Date", width=12)
    table.add_column("Correspondent", style="dim")
    for r in results:
        table.add_row(
            str(r["id"]),
            r["title"],
            r["created"] or "",
            r["correspondent"] or "",
        )
    return table


# ---------------------------------------------------------------------------
# Document view
# ---------------------------------------------------------------------------

def _show_document(doc_id: int) -> dict | None:
    """Fetch and render a document's ontology. Returns the doc dict or None."""
    doc = _fetch_ontology(doc_id)
    if doc is None:
        console.print(f"[red]Document #{doc_id} not found in Neo4j.[/red]")
        return None

    console.print()
    console.print(_render_header(doc))
    console.print()
    console.print(Rule("[dim]Graph Ontology[/dim]", style="dim"))
    console.print()
    console.print(_render_ontology_tree(doc))
    console.print()
    return doc


# ---------------------------------------------------------------------------
# Interactive loop
# ---------------------------------------------------------------------------

def _interactive_loop(start_id: int | None) -> None:
    current_id = start_id
    doc: dict | None = None

    while True:
        # Show the current document if we have one
        if current_id is not None:
            doc = _show_document(current_id)

        # Build prompt hint
        hints: list[str] = []
        if doc and doc.get("related"):
            ids = ", ".join(str(r["id"]) for r in doc["related"][:5])
            hints.append(f"related: {ids}")
        hint_str = f"  [dim]({', '.join(hints)})[/dim]" if hints else ""

        console.print(
            f"[dim]Enter document ID to open, 's' to search, or 'q' to quit[/dim]{hint_str}"
        )

        try:
            raw = Prompt.ask("[cyan]>[/cyan]").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not raw or raw.lower() in ("q", "quit", "exit"):
            break

        if raw.lower() in ("s", "search", "/search"):
            _run_search()
            current_id = None
            doc = None
            continue

        try:
            current_id = int(raw)
        except ValueError:
            console.print("[red]Please enter a numeric document ID.[/red]")
            current_id = None


def _run_search() -> None:
    """Prompt for a search term and display matching documents."""
    try:
        query = Prompt.ask("[cyan]Search titles[/cyan]").strip()
    except (KeyboardInterrupt, EOFError):
        return

    if not query:
        results = _list_recent()
        console.print(Rule("[dim]Recent documents[/dim]", style="dim"))
    else:
        results = _search_documents(query)
        console.print(Rule(f"[dim]Results for '{query}'[/dim]", style="dim"))

    if not results:
        console.print("[yellow]No documents found.[/yellow]")
        return

    console.print(_render_search_results(results))
    console.print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

@app.command()
def main(
    doc_id: int = typer.Argument(None, help="Paperless document ID to inspect"),
) -> None:
    """Explore the graph ontology of an indexed document."""
    console.print(Panel(
        "[bold]GraphRAG Ontology Explorer[/bold]\n"
        "[dim]Inspect entities, relationships, and metadata for any indexed document.[/dim]",
        expand=False,
        border_style="dim",
    ))

    if doc_id is None:
        _run_search()
        try:
            raw = Prompt.ask("[cyan]Open document #[/cyan]").strip()
            doc_id = int(raw)
        except (ValueError, KeyboardInterrupt, EOFError):
            close_driver()
            return

    _interactive_loop(doc_id)

    console.print("[dim]Goodbye.[/dim]")
    close_driver()
