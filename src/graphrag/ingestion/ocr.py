"""
Vision-LLM OCR for Paperless-ngx documents.

Pipeline per document:
  1. Download the document file from the Paperless API (PDF or image)
  2. Render each page to a JPEG image at the configured DPI
  3. Send each page image to the Ollama vision model with an OCR prompt
  4. Concatenate per-page text and return

Supported input formats:
  - PDF  (multi-page via pypdfium2)
  - JPEG / PNG / TIFF / BMP  (single-page via Pillow directly)

Requires:
  - pypdfium2  (PDF rendering, bundled pdfium binary — no system deps)
  - pillow     (bitmap → JPEG conversion and direct image loading)
  - A vision-capable Ollama model pulled locally (e.g. llama3.2-vision)
"""
from __future__ import annotations

import base64
import io

import httpx
import pypdfium2 as pdfium
from PIL import Image

from graphrag.config import settings


_OCR_PROMPT = (
    "You are an OCR engine. Transcribe every word of text visible in this "
    "document page image exactly as it appears, preserving line breaks and "
    "paragraph structure. Do not summarise, interpret, or add any text that "
    "is not in the image. Output only the transcribed text."
)

# File signatures for format detection
_PDF_MAGIC = b"%PDF"
_IMAGE_MAGIC: dict[bytes, str] = {
    b"\xff\xd8\xff": "JPEG",
    b"\x89PNG":      "PNG",
    b"II*\x00":      "TIFF",  # little-endian TIFF
    b"MM\x00*":      "TIFF",  # big-endian TIFF
    b"BM":           "BMP",
    b"GIF8":         "GIF",
    b"RIFF":         "WEBP",  # approximate; WEBP starts with RIFF....WEBP
}


def _detect_format(data: bytes) -> str:
    """Return 'pdf', 'image', or 'unknown' based on file magic bytes."""
    if data[:4] == _PDF_MAGIC:
        return "pdf"
    for magic in _IMAGE_MAGIC:
        if data[:len(magic)] == magic:
            return "image"
    return "unknown"


def _pil_to_jpeg_b64(img: Image.Image) -> str:
    """Convert a PIL Image to a base64-encoded JPEG string."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# File → list of base64 JPEG images
# ---------------------------------------------------------------------------

def _pdf_to_images(
    pdf_bytes: bytes,
    dpi: int,
    max_pages: int,
) -> list[str]:
    """Render PDF pages to base64 JPEG strings."""
    scale = dpi / 72.0
    pdf = pdfium.PdfDocument(pdf_bytes)
    n_pages = min(len(pdf), max_pages)

    images: list[str] = []
    for i in range(n_pages):
        page = pdf[i]
        bitmap = page.render(scale=scale)
        pil_image = bitmap.to_pil()
        images.append(_pil_to_jpeg_b64(pil_image))

    return images


def _image_to_images(image_bytes: bytes) -> list[str]:
    """Load a single image file and return it as a one-element list of base64 JPEG."""
    img = Image.open(io.BytesIO(image_bytes))
    return [_pil_to_jpeg_b64(img)]


def file_to_images(
    file_bytes: bytes,
    dpi: int | None = None,
    max_pages: int | None = None,
) -> list[str]:
    """
    Convert a document file (PDF or image) into base64 JPEG page images.

    Args:
        file_bytes: Raw file content downloaded from Paperless.
        dpi:        Render resolution for PDFs (defaults to settings.ocr_dpi).
        max_pages:  Page cap for PDFs (defaults to settings.ocr_max_pages).

    Returns:
        List of base64 JPEG strings, one per page/image.
        Empty list if the format is not recognised.
    """
    dpi = dpi or settings.ocr_dpi
    max_pages = max_pages or settings.ocr_max_pages

    fmt = _detect_format(file_bytes)
    if fmt == "pdf":
        return _pdf_to_images(file_bytes, dpi, max_pages)
    if fmt == "image":
        return _image_to_images(file_bytes)
    return []


# ---------------------------------------------------------------------------
# Single-page OCR via Ollama vision model
# ---------------------------------------------------------------------------

def _ocr_page(image_b64: str) -> str:
    """
    Send one page image to the Ollama vision model and return the transcribed text.

    Returns:
        Transcribed text string, or empty string on failure.
    """
    url = f"{settings.ollama_url.rstrip('/')}/api/chat"
    payload = {
        "model": settings.vision_model,
        "messages": [
            {
                "role": "user",
                "content": _OCR_PROMPT,
                "images": [image_b64],
            }
        ],
        "stream": False,
        "options": {"temperature": 0},
    }

    with httpx.Client(timeout=settings.ollama_ocr_timeout) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()

    return data.get("message", {}).get("content", "").strip()


# ---------------------------------------------------------------------------
# Full document OCR
# ---------------------------------------------------------------------------

def ocr_document(file_bytes: bytes) -> str:
    """
    OCR an entire document (PDF or image) using the configured vision LLM.

    Args:
        file_bytes: Raw bytes downloaded from the Paperless download endpoint.

    Returns:
        Full transcribed text (pages joined by double newlines).
        Returns empty string if the format is unsupported or the LLM fails.
    """
    images = file_to_images(file_bytes)
    if not images:
        return ""

    page_texts: list[str] = []
    for image_b64 in images:
        text = _ocr_page(image_b64)
        if text:
            page_texts.append(text)

    return "\n\n".join(page_texts)
