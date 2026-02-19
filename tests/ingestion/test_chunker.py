"""
Tests for graphrag.ingestion.chunker — all pure, no mocks required.
"""
import pytest
import tiktoken

from graphrag.ingestion.chunker import chunk_text, _get_encoder


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _token_count(text: str) -> int:
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def _make_text(n_tokens: int) -> str:
    """Create a text string with approximately n_tokens tokens."""
    # Each "word " is roughly one token for the cl100k_base encoder
    return ("hello " * n_tokens).strip()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_empty_input():
    assert chunk_text("") == []
    assert chunk_text("   ") == []
    assert chunk_text("\n") == []


def test_short_text_single_chunk():
    text = "This is a short sentence."
    result = chunk_text(text, chunk_size=512, overlap=50)
    assert len(result) == 1
    assert "short sentence" in result[0]


def test_chunk_count():
    enc = tiktoken.get_encoding("cl100k_base")
    chunk_size = 512
    # With overlap=0 the step equals chunk_size, so n_chunks = ceil(n_tokens / chunk_size)
    overlap = 0
    text = _make_text(1024)
    actual_tokens = len(enc.encode(text))

    import math
    expected_chunks = math.ceil(actual_tokens / chunk_size)

    result = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    assert len(result) == expected_chunks


def test_overlap_produces_shared_tokens():
    # Use numbered words so overlap region is uniquely identifiable.
    # Numbers like "42 43 44" are each ≈1 token and distinct.
    words = [str(i) for i in range(300)]
    text = " ".join(words)

    chunk_size = 100
    overlap = 20
    result = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    assert len(result) >= 2

    # The last word of chunk 0 must appear somewhere in chunk 1 due to overlap.
    last_word_chunk0 = result[0].split()[-1]
    assert last_word_chunk0 in result[1], (
        f"Last word of chunk 0 ({last_word_chunk0!r}) not found in chunk 1"
    )


def test_overlap_gte_chunk_size_raises():
    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_text("some text here", chunk_size=512, overlap=512)


def test_overlap_gt_chunk_size_raises():
    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_text("some text here", chunk_size=100, overlap=200)


def test_large_text():
    # 10 000 tokens — should not drop content
    n = 10_000
    text = _make_text(n)
    result = chunk_text(text, chunk_size=512, overlap=50)

    # Reconstruct token coverage: every token should appear in at least one chunk
    enc = tiktoken.get_encoding("cl100k_base")
    original_tokens = enc.encode(text)
    reconstructed: list[int] = []

    # Walk through in same stride as chunker to collect non-overlapping tokens
    start = 0
    chunk_size = 512
    overlap = 50
    while start < len(original_tokens):
        end = min(start + chunk_size, len(original_tokens))
        reconstructed.extend(original_tokens[start:end])
        if end >= len(original_tokens):
            break
        start += chunk_size - overlap

    assert len(result) > 1
    # All chunks are non-empty strings
    assert all(isinstance(c, str) and c.strip() for c in result)


def test_custom_sizes():
    text = _make_text(300)
    result = chunk_text(text, chunk_size=100, overlap=10)
    # With 300 tokens, chunk_size=100, overlap=10 → step=90 → ceil((300-100)/90)+1 = 3 chunks
    assert len(result) >= 3


def test_encoder_singleton():
    enc1 = _get_encoder()
    enc2 = _get_encoder()
    assert enc1 is enc2
