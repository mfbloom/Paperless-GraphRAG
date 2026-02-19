"""
Tests for graphrag.scripts.explore.

Pure rendering tests need no mocks.
DB-layer tests mock get_session so no Neo4j is required.
"""
import io
import pytest
from unittest.mock import MagicMock, patch, call
from rich.console import Console

from graphrag.scripts.explore import (
    _render_header,
    _render_ontology_tree,
    _render_search_results,
    _fetch_ontology,
    _search_documents,
    _list_recent,
    _ENTITY_PREVIEW,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _render_to_str(renderable) -> str:
    """Render any Rich renderable to a plain string (no ANSI codes)."""
    buf = io.StringIO()
    c = Console(file=buf, highlight=False, no_color=True, width=120)
    c.print(renderable)
    return buf.getvalue()


def _make_doc(**overrides) -> dict:
    base = dict(
        id=42,
        title="BGE Electric January 2024",
        created="2024-01-15",
        url="http://paperless.test/documents/42/details",
        text_source="paperless",
        paperless_quality=0.89,
        ocr_quality=None,
        page_count=2,
        correspondent="BGE",
        document_type="Bill",
        tags=["utilities", "electric"],
        chunk_count=12,
        entities=[
            {"name": "BGE", "type": "ORG"},
            {"name": "January 2024", "type": "DATE"},
            {"name": "$142.50", "type": "MONEY"},
        ],
        related=[
            {"id": 41, "title": "BGE Electric December 2023", "shared": 3},
        ],
    )
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# _render_header — pure rendering tests
# ---------------------------------------------------------------------------

class TestRenderHeader:
    def test_title_and_id_present(self):
        doc = _make_doc()
        out = _render_to_str(_render_header(doc))
        assert "BGE Electric January 2024" in out
        assert "#42" in out

    def test_metadata_fields_shown(self):
        doc = _make_doc()
        out = _render_to_str(_render_header(doc))
        assert "2024-01-15" in out
        assert "BGE" in out          # correspondent
        assert "Bill" in out         # document_type
        assert "2" in out            # page_count
        assert "12" in out           # chunk_count
        assert "paperless" in out    # text_source

    def test_paperless_quality_shown(self):
        doc = _make_doc(paperless_quality=0.89)
        out = _render_to_str(_render_header(doc))
        assert "0.89" in out

    def test_ocr_quality_shown_when_present(self):
        doc = _make_doc(paperless_quality=0.75, ocr_quality=0.92, text_source="vision_ocr")
        out = _render_to_str(_render_header(doc))
        assert "0.75" in out
        assert "0.92" in out
        assert "ocr" in out

    def test_ocr_quality_absent_when_none(self):
        doc = _make_doc(ocr_quality=None)
        out = _render_to_str(_render_header(doc))
        # Only the paperless quality should appear; no arrow
        assert "→" not in out

    def test_tags_shown(self):
        doc = _make_doc(tags=["utilities", "electric"])
        out = _render_to_str(_render_header(doc))
        assert "utilities" in out
        assert "electric" in out

    def test_tags_omitted_when_empty(self):
        doc = _make_doc(tags=[])
        out = _render_to_str(_render_header(doc))
        assert "Tags" not in out

    def test_url_shown(self):
        doc = _make_doc(url="http://paperless.test/documents/42/details")
        out = _render_to_str(_render_header(doc))
        assert "paperless.test" in out

    def test_url_omitted_when_empty(self):
        doc = _make_doc(url="")
        out = _render_to_str(_render_header(doc))
        assert "URL" not in out

    def test_missing_correspondent_shows_dash(self):
        doc = _make_doc(correspondent="")
        out = _render_to_str(_render_header(doc))
        assert "—" in out

    def test_no_quality_shows_dash(self):
        doc = _make_doc(paperless_quality=None)
        out = _render_to_str(_render_header(doc))
        assert "—" in out


# ---------------------------------------------------------------------------
# _render_ontology_tree — pure rendering tests
# ---------------------------------------------------------------------------

class TestRenderOntologyTree:
    def test_root_contains_title_and_id(self):
        doc = _make_doc()
        out = _render_to_str(_render_ontology_tree(doc))
        assert "BGE Electric January 2024" in out
        assert "#42" in out

    def test_correspondent_shown(self):
        doc = _make_doc(correspondent="BGE")
        out = _render_to_str(_render_ontology_tree(doc))
        assert "Correspondent" in out
        assert "BGE" in out

    def test_correspondent_branch_absent_when_empty(self):
        doc = _make_doc(correspondent="")
        out = _render_to_str(_render_ontology_tree(doc))
        assert "Correspondent" not in out

    def test_document_type_shown(self):
        doc = _make_doc(document_type="Bill")
        out = _render_to_str(_render_ontology_tree(doc))
        assert "Type" in out
        assert "Bill" in out

    def test_tags_shown_sorted(self):
        doc = _make_doc(tags=["zebra", "apple", "mango"])
        out = _render_to_str(_render_ontology_tree(doc))
        assert "apple" in out
        assert "mango" in out
        assert "zebra" in out
        # Verify sorted order
        assert out.index("apple") < out.index("mango") < out.index("zebra")

    def test_entities_grouped_by_type(self):
        doc = _make_doc(entities=[
            {"name": "BGE", "type": "ORG"},
            {"name": "Pepco", "type": "ORG"},
            {"name": "January 2024", "type": "DATE"},
        ])
        out = _render_to_str(_render_ontology_tree(doc))
        assert "ORG" in out
        assert "DATE" in out
        assert "BGE" in out
        assert "Pepco" in out
        assert "January 2024" in out

    def test_entity_count_in_label(self):
        doc = _make_doc(entities=[
            {"name": "BGE", "type": "ORG"},
            {"name": "Pepco", "type": "ORG"},
        ])
        out = _render_to_str(_render_ontology_tree(doc))
        assert "Entities" in out
        assert "(2)" in out

    def test_entity_preview_truncates_long_list(self):
        many = [{"name": f"Entity{i}", "type": "ORG"} for i in range(_ENTITY_PREVIEW + 3)]
        doc = _make_doc(entities=many)
        out = _render_to_str(_render_ontology_tree(doc))
        assert "+3 more" in out
        # Only first _ENTITY_PREVIEW names shown under ORG
        assert "Entity0" in out
        assert f"Entity{_ENTITY_PREVIEW}" not in out  # index 5 is beyond preview

    def test_no_entities_shows_placeholder(self):
        doc = _make_doc(entities=[])
        out = _render_to_str(_render_ontology_tree(doc))
        assert "none indexed" in out

    def test_related_docs_shown(self):
        doc = _make_doc(related=[
            {"id": 41, "title": "BGE Electric December 2023", "shared": 3},
            {"id": 43, "title": "BGE Gas January 2024", "shared": 1},
        ])
        out = _render_to_str(_render_ontology_tree(doc))
        assert "#41" in out
        assert "BGE Electric December 2023" in out
        assert "3 shared entities" in out
        assert "#43" in out
        assert "1 shared entity" in out  # singular

    def test_no_related_shows_placeholder(self):
        doc = _make_doc(related=[])
        out = _render_to_str(_render_ontology_tree(doc))
        assert "Related Documents" in out
        assert "none" in out

    def test_null_entities_filtered(self):
        """Entities with None name/type must be silently dropped."""
        doc = _make_doc(entities=[
            {"name": None, "type": "ORG"},
            {"name": "BGE", "type": None},
            {"name": "Valid Corp", "type": "ORG"},
        ])
        # _render_ontology_tree receives already-filtered entities (filtering
        # is done in _fetch_ontology), but we verify the display is clean.
        out = _render_to_str(_render_ontology_tree(doc))
        assert "Valid Corp" in out


# ---------------------------------------------------------------------------
# _render_search_results — pure rendering tests
# ---------------------------------------------------------------------------

class TestRenderSearchResults:
    def test_columns_present(self):
        out = _render_to_str(_render_search_results([]))
        assert "#" in out
        assert "Title" in out
        assert "Date" in out
        assert "Correspondent" in out

    def test_rows_rendered(self):
        results = [
            {"id": 1, "title": "Doc One", "created": "2024-01-01", "correspondent": "ACME"},
            {"id": 2, "title": "Doc Two", "created": "2024-02-01", "correspondent": ""},
        ]
        out = _render_to_str(_render_search_results(results))
        assert "1" in out
        assert "Doc One" in out
        assert "ACME" in out
        assert "Doc Two" in out

    def test_missing_correspondent_renders_empty(self):
        results = [{"id": 1, "title": "No Corr", "created": "2024-01-01", "correspondent": None}]
        out = _render_to_str(_render_search_results(results))
        assert "No Corr" in out


# ---------------------------------------------------------------------------
# Bug regression: _search_documents must not pass query= to session.run()
# ---------------------------------------------------------------------------

class TestSearchDocumentsParameterName:
    def test_does_not_use_query_kwarg(self, mocker):
        """
        Regression for TypeError: Session.run() got multiple values for
        argument 'query'.  The Cypher parameter must be named $title_search,
        not $query, so it doesn't collide with session.run()'s own 'query' arg.
        """
        mock_session = MagicMock()
        mock_session.run.return_value = []
        mock_cm = MagicMock()
        mock_cm.__enter__ = MagicMock(return_value=mock_session)
        mock_cm.__exit__ = MagicMock(return_value=False)
        mocker.patch("graphrag.scripts.explore.get_session", return_value=mock_cm)

        _search_documents("BGE")

        assert mock_session.run.called
        _, kwargs = mock_session.run.call_args
        assert "query" not in kwargs, (
            "Passing query= to session.run() causes TypeError because "
            "'query' is already the name of session.run()'s first parameter."
        )
        assert "title_search" in kwargs


# ---------------------------------------------------------------------------
# _fetch_ontology — mocked session tests
# ---------------------------------------------------------------------------

def _make_mock_row(overrides=None):
    """Build a MagicMock that mimics a Neo4j Record."""
    data = {
        "title": "BGE Electric January 2024",
        "created": "2024-01-15",
        "url": "http://paperless.test/documents/42/details",
        "text_source": "paperless",
        "paperless_quality": 0.89,
        "ocr_quality": None,
        "page_count": 2,
        "correspondent": "BGE",
        "document_type": "Bill",
        "tags": ["utilities", "electric"],
        "entities": [
            {"name": "BGE", "type": "ORG"},
            {"name": "January 2024", "type": "DATE"},
        ],
        "chunk_count": 12,
    }
    if overrides:
        data.update(overrides)

    row = MagicMock()
    row.__getitem__ = lambda self, key: data[key]
    return row


def _mock_session_context(mocker, single_row, related_rows=None):
    """Patch get_session to return controlled data."""
    mock_session = MagicMock()

    result1 = MagicMock()
    result1.single.return_value = single_row

    result2 = MagicMock()
    result2.__iter__ = MagicMock(return_value=iter(related_rows or []))

    mock_session.run.side_effect = [result1, result2]

    mock_cm = MagicMock()
    mock_cm.__enter__ = MagicMock(return_value=mock_session)
    mock_cm.__exit__ = MagicMock(return_value=False)
    mocker.patch("graphrag.scripts.explore.get_session", return_value=mock_cm)
    return mock_session


class TestFetchOntology:
    def test_returns_none_for_missing_document(self, mocker):
        mock_session = MagicMock()
        result = MagicMock()
        result.single.return_value = None
        mock_session.run.return_value = result

        mock_cm = MagicMock()
        mock_cm.__enter__ = MagicMock(return_value=mock_session)
        mock_cm.__exit__ = MagicMock(return_value=False)
        mocker.patch("graphrag.scripts.explore.get_session", return_value=mock_cm)

        assert _fetch_ontology(999) is None

    def test_returns_none_when_title_is_none(self, mocker):
        row = _make_mock_row({"title": None})
        _mock_session_context(mocker, row)
        assert _fetch_ontology(42) is None

    def test_maps_fields_correctly(self, mocker):
        row = _make_mock_row()
        _mock_session_context(mocker, row)
        doc = _fetch_ontology(42)
        assert doc is not None
        assert doc["id"] == 42
        assert doc["title"] == "BGE Electric January 2024"
        assert doc["created"] == "2024-01-15"
        assert doc["correspondent"] == "BGE"
        assert doc["document_type"] == "Bill"
        assert doc["chunk_count"] == 12

    def test_filters_null_entities(self, mocker):
        row = _make_mock_row({
            "entities": [
                {"name": None, "type": "ORG"},
                {"name": "BGE", "type": None},
                {"name": "Valid Corp", "type": "ORG"},
            ]
        })
        _mock_session_context(mocker, row)
        doc = _fetch_ontology(42)
        assert doc is not None
        assert len(doc["entities"]) == 1
        assert doc["entities"][0]["name"] == "Valid Corp"

    def test_filters_null_tags(self, mocker):
        row = _make_mock_row({"tags": [None, "utilities", None, "electric"]})
        _mock_session_context(mocker, row)
        doc = _fetch_ontology(42)
        assert doc is not None
        assert doc["tags"] == ["utilities", "electric"]

    def test_related_documents_included(self, mocker):
        row = _make_mock_row()
        related_row = MagicMock()
        related_row.keys.return_value = ["id", "title", "shared"]
        related_row.values.return_value = [41, "BGE Electric December 2023", 3]
        related_row.__iter__ = MagicMock(return_value=iter([
            ("id", 41), ("title", "BGE Electric December 2023"), ("shared", 3)
        ]))

        # Use a real dict as the related row
        mock_related = {"id": 41, "title": "BGE Electric December 2023", "shared": 3}
        mock_session = MagicMock()
        result1 = MagicMock()
        result1.single.return_value = row
        result2 = [mock_related]
        mock_session.run.side_effect = [result1, iter(result2)]

        mock_cm = MagicMock()
        mock_cm.__enter__ = MagicMock(return_value=mock_session)
        mock_cm.__exit__ = MagicMock(return_value=False)
        mocker.patch("graphrag.scripts.explore.get_session", return_value=mock_cm)

        doc = _fetch_ontology(42)
        assert doc is not None
        assert len(doc["related"]) == 1
        assert doc["related"][0]["id"] == 41

    def test_none_optional_fields_default_to_empty(self, mocker):
        row = _make_mock_row({
            "created": None,
            "url": None,
            "text_source": None,
            "correspondent": None,
            "document_type": None,
            "page_count": None,
        })
        _mock_session_context(mocker, row)
        doc = _fetch_ontology(42)
        assert doc is not None
        assert doc["created"] == ""
        assert doc["url"] == ""
        assert doc["text_source"] == "paperless"
        assert doc["correspondent"] == ""
        assert doc["document_type"] == ""
        assert doc["page_count"] == 0


# ---------------------------------------------------------------------------
# _list_recent — mocked session
# ---------------------------------------------------------------------------

class TestListRecent:
    def test_passes_limit_to_query(self, mocker):
        mock_session = MagicMock()
        mock_session.run.return_value = []
        mock_cm = MagicMock()
        mock_cm.__enter__ = MagicMock(return_value=mock_session)
        mock_cm.__exit__ = MagicMock(return_value=False)
        mocker.patch("graphrag.scripts.explore.get_session", return_value=mock_cm)

        _list_recent(limit=10)

        _, kwargs = mock_session.run.call_args
        assert kwargs.get("limit") == 10

    def test_default_limit_is_25(self, mocker):
        mock_session = MagicMock()
        mock_session.run.return_value = []
        mock_cm = MagicMock()
        mock_cm.__enter__ = MagicMock(return_value=mock_session)
        mock_cm.__exit__ = MagicMock(return_value=False)
        mocker.patch("graphrag.scripts.explore.get_session", return_value=mock_cm)

        _list_recent()

        _, kwargs = mock_session.run.call_args
        assert kwargs.get("limit") == 25
