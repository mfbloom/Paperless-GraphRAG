"""
System and user prompt templates for the RAG chat assistant.
"""
from graphrag.rag.retriever import RetrievedContext


SYSTEM_PROMPT_TEMPLATE = """You are a helpful document assistant with access to a personal document library from Paperless-ngx.

Answer the user's question based ONLY on the retrieved document context below. If the context does not contain enough information to answer, say so clearly — do not guess or make up information.

When referencing information, mention the document title and date so the user knows where it came from.

=== RETRIEVED CONTEXT ===
{context}
=== END OF CONTEXT ===

Guidelines:
- Be concise but complete
- Cite document titles when making specific claims
- If multiple documents are relevant, synthesize the information
- If you cannot find the answer in the context, say "I couldn't find relevant information about that in your documents"
"""


NO_CONTEXT_SYSTEM_PROMPT = """You are a helpful document assistant for a Paperless-ngx document library.

No relevant documents were found for this query. Let the user know you couldn't find matching documents and suggest they try rephrasing their question or check that the documents have been indexed.
"""


def format_context(contexts: list[RetrievedContext]) -> str:
    """Format retrieved chunks into a readable context block for the LLM."""
    if not contexts:
        return "(No relevant documents found)"

    parts: list[str] = []
    for i, ctx in enumerate(contexts, 1):
        lines = [f"[Document {i}]"]
        lines.append(f"Title: {ctx.document_title}")
        if ctx.document_date:
            lines.append(f"Date: {ctx.document_date}")
        if ctx.correspondent:
            lines.append(f"From: {ctx.correspondent}")
        if ctx.document_type:
            lines.append(f"Type: {ctx.document_type}")
        if ctx.tags:
            lines.append(f"Tags: {', '.join(ctx.tags)}")
        if ctx.entities:
            entity_str = ", ".join(f"{e['name']} ({e['type']})" for e in ctx.entities[:10])
            lines.append(f"Key entities: {entity_str}")
        lines.append(f"Relevance score: {ctx.score:.3f}")
        lines.append("")
        lines.append("Content:")
        lines.append(ctx.chunk_text)
        parts.append("\n".join(lines))

    return "\n\n---\n\n".join(parts)


def build_system_prompt(contexts: list[RetrievedContext]) -> str:
    """Build the full system prompt with context injected."""
    if not contexts:
        return NO_CONTEXT_SYSTEM_PROMPT
    context_text = format_context(contexts)
    return SYSTEM_PROMPT_TEMPLATE.format(context=context_text)
