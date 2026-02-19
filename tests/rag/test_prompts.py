"""
Tests for graphrag.rag.prompts — all pure, no mocks required.
"""
import pytest

from graphrag.rag.prompts import (
    build_system_prompt,
    format_context,
    NO_CONTEXT_SYSTEM_PROMPT,
    SYSTEM_PROMPT_TEMPLATE,
)
from graphrag.rag.retriever import RetrievedContext


def make_context(**kwargs) -> RetrievedContext:
    defaults = dict(
        chunk_text="Sample text content.",
        document_title="Test Document",
        document_id=1,
        document_url="http://paperless.test/documents/1/details",
        document_date="2024-01-15",
        correspondent="ACME Corp",
        document_type="Invoice",
        tags=["bills", "utilities"],
        entities=[{"name": "ACME Corp", "type": "ORG"}],
        score=0.90,
    )
    defaults.update(kwargs)
    return RetrievedContext(**defaults)


# ---------------------------------------------------------------------------
# build_system_prompt
# ---------------------------------------------------------------------------

def test_empty_context_returns_no_context_prompt():
    result = build_system_prompt([])
    assert result == NO_CONTEXT_SYSTEM_PROMPT


def test_url_appears_in_output():
    ctx = make_context(document_url="http://paperless.test/documents/42/details")
    result = build_system_prompt([ctx])
    assert "http://paperless.test/documents/42/details" in result


def test_braces_in_content_dont_crash():
    """Document content containing { } must not raise KeyError."""
    ctx = make_context(chunk_text='The value is {"key": "value", "amount": 100}')
    # Should not raise
    result = build_system_prompt([ctx])
    assert '{"key": "value"' in result


def test_nested_braces_dont_crash():
    """Deeply nested braces in content must not crash."""
    ctx = make_context(chunk_text="{{nested}} and {x!r} and {0} format-like strings")
    result = build_system_prompt([ctx])
    assert "{{nested}}" in result


def test_all_optional_fields_included():
    ctx = make_context(
        correspondent="BGE",
        document_type="Bill",
        tags=["utilities", "electric"],
        entities=[{"name": "BGE", "type": "ORG"}, {"name": "$142.50", "type": "MONEY"}],
    )
    result = build_system_prompt([ctx])
    assert "BGE" in result
    assert "Bill" in result
    assert "utilities" in result
    assert "electric" in result
    assert "MONEY" in result


def test_missing_optional_fields_omitted():
    ctx = make_context(
        correspondent="",
        document_url="",
        tags=[],
        document_type="",
    )
    result = build_system_prompt([ctx])
    # Missing correspondent/url/type/tags should not produce "From: " or "URL: " lines
    assert "From: \n" not in result
    assert "URL: \n" not in result
    assert "Tags: \n" not in result


def test_entity_truncated_to_10():
    entities = [{"name": f"Entity{i}", "type": "ORG"} for i in range(15)]
    ctx = make_context(entities=entities)
    result = build_system_prompt([ctx])
    # Entities 10-14 should NOT appear
    assert "Entity10" not in result
    assert "Entity14" not in result
    # Entities 0-9 should appear
    assert "Entity9" in result


def test_multi_document_separator():
    ctx1 = make_context(document_title="Doc One", chunk_text="First document content.")
    ctx2 = make_context(document_title="Doc Two", chunk_text="Second document content.")
    result = build_system_prompt([ctx1, ctx2])
    assert "---" in result
    assert "Doc One" in result
    assert "Doc Two" in result


def test_citation_instruction_present():
    ctx = make_context()
    result = build_system_prompt([ctx])
    assert "hyperlink" in result.lower() or "citation" in result.lower() or "[" in result


def test_template_has_single_context_placeholder():
    """SYSTEM_PROMPT_TEMPLATE should have exactly one {context} placeholder."""
    assert SYSTEM_PROMPT_TEMPLATE.count("{context}") == 1


def test_relevance_score_in_output():
    ctx = make_context(score=0.95)
    result = format_context([ctx])
    assert "0.950" in result
