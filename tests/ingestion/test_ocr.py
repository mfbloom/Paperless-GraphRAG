"""
Tests for graphrag.ingestion.ocr.
Format detection and PIL conversion are pure; vision calls are mocked.
"""
import base64
import io
import json
import pytest
from PIL import Image

from graphrag.ingestion import ocr as ocr_module
from graphrag.ingestion.ocr import (
    _detect_format,
    _pil_to_jpeg_b64,
    _image_to_images,
    file_to_images,
    ocr_document,
)


# ---------------------------------------------------------------------------
# Format detection (pure)
# ---------------------------------------------------------------------------

def test_detect_pdf():
    assert _detect_format(b"%PDF-1.4 some pdf content") == "pdf"


def test_detect_jpeg():
    assert _detect_format(b"\xff\xd8\xff\xe0 jpeg content") == "image"


def test_detect_png():
    assert _detect_format(b"\x89PNG\r\n\x1a\n png content") == "image"


def test_detect_unknown():
    assert _detect_format(b"\x00\x01\x02\x03 random bytes") == "unknown"


# ---------------------------------------------------------------------------
# PIL conversion (pure)
# ---------------------------------------------------------------------------

def _make_test_image(mode: str = "RGB", size: tuple = (10, 10)) -> Image.Image:
    return Image.new(mode, size, color=(100, 150, 200) if mode == "RGB" else (100, 150, 200, 255))


def test_pil_to_jpeg_b64_rgb():
    img = _make_test_image("RGB")
    result = _pil_to_jpeg_b64(img)
    assert isinstance(result, str)
    # Must be valid base64
    decoded = base64.b64decode(result)
    # Must decode back to a valid JPEG
    reopened = Image.open(io.BytesIO(decoded))
    assert reopened.format == "JPEG"


def test_pil_to_jpeg_b64_rgba_converts():
    img = _make_test_image("RGBA")
    result = _pil_to_jpeg_b64(img)
    assert isinstance(result, str)
    decoded = base64.b64decode(result)
    reopened = Image.open(io.BytesIO(decoded))
    assert reopened.format == "JPEG"
    assert reopened.mode == "RGB"


def test_image_bytes_to_images():
    img = _make_test_image("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    result = _image_to_images(jpeg_bytes)
    assert len(result) == 1
    assert isinstance(result[0], str)
    # Verify it's valid base64 JPEG
    decoded = base64.b64decode(result[0])
    reopened = Image.open(io.BytesIO(decoded))
    assert reopened.format == "JPEG"


def test_unknown_format_returns_empty():
    result = file_to_images(b"\x00\x01\x02garbage bytes not a real format")
    assert result == []


# ---------------------------------------------------------------------------
# OCR mocked
# ---------------------------------------------------------------------------

def test_ocr_page_called_per_page(mocker):
    """ocr_document with a 2-page PDF should call _ocr_page twice."""
    # Mock file_to_images to return 2 fake page images
    fake_pages = ["base64page1==", "base64page2=="]
    mocker.patch.object(ocr_module, "file_to_images", return_value=fake_pages)

    # Mock _ocr_page to return predictable text
    mock_ocr_page = mocker.patch.object(
        ocr_module, "_ocr_page", side_effect=["Page one text.", "Page two text."]
    )

    result = ocr_document(b"%PDF-fake-content")
    assert mock_ocr_page.call_count == 2
    assert "Page one text." in result
    assert "Page two text." in result


def test_ocr_empty_pages_returns_empty(mocker):
    """file_to_images returning [] → ocr_document returns empty string."""
    mocker.patch.object(ocr_module, "file_to_images", return_value=[])
    result = ocr_document(b"anything")
    assert result == ""
