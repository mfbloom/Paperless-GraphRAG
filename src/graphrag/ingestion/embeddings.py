"""
Embedding generation via Ollama's /api/embed endpoint.
"""
import httpx

from graphrag.config import settings


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for a list of texts using Ollama.

    Args:
        texts: List of strings to embed.

    Returns:
        List of embedding vectors (one per input text).

    Raises:
        httpx.HTTPError: If the Ollama API call fails.
        ValueError: If the response format is unexpected.
    """
    if not texts:
        return []

    url = f"{settings.ollama_url.rstrip('/')}/api/embed"
    payload = {
        "model": settings.embed_model,
        "input": texts,
    }

    with httpx.Client(timeout=settings.ollama_embed_timeout) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()

    embeddings = data.get("embeddings")
    if embeddings is None:
        raise ValueError(f"Unexpected Ollama embed response: {data}")

    return embeddings


def embed_text(text: str) -> list[float]:
    """Embed a single text string."""
    results = embed_texts([text])
    return results[0]
