"""
Text chunking using tiktoken for token-aware splitting.
"""
import tiktoken

from graphrag.config import settings


_encoder: tiktoken.Encoding | None = None


def _get_encoder() -> tiktoken.Encoding:
    global _encoder
    if _encoder is None:
        # cl100k_base works well for most modern embedding models
        _encoder = tiktoken.get_encoding("cl100k_base")
    return _encoder


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """
    Split text into overlapping chunks measured in tokens.

    Args:
        text: The document text to chunk.
        chunk_size: Max tokens per chunk (defaults to settings.chunk_size).
        overlap: Token overlap between consecutive chunks (defaults to settings.chunk_overlap).

    Returns:
        List of decoded text chunks. Empty input returns empty list.
    """
    if not text or not text.strip():
        return []

    chunk_size = chunk_size if chunk_size is not None else settings.chunk_size
    overlap = overlap if overlap is not None else settings.chunk_overlap

    if overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({overlap}) must be less than chunk_size ({chunk_size})"
        )

    enc = _get_encoder()
    tokens = enc.encode(text)

    if len(tokens) == 0:
        return []

    chunks: list[str] = []
    start = 0

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens).strip()
        if chunk_text:
            chunks.append(chunk_text)
        if end >= len(tokens):
            break
        start += chunk_size - overlap

    return chunks
