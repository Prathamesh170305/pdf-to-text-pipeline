"""Digital-text extraction from PDFs that already have a text layer.

PyMuPDF is the workhorse — fast, accurate reading order, handles most PDFs.
pdfplumber is the fallback for tables and tricky layouts. We also expose a
per-page check for whether a page actually has extractable text, so the
orchestrator can route image-only pages to OCR.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Iterator

import fitz  # PyMuPDF
from PIL import Image


@dataclass
class PageText:
    page_number: int  # 1-indexed
    text: str
    source: str       # "pymupdf" | "pdfplumber" | "ocr:<engine>"
    char_count: int


def open_doc(pdf_bytes: bytes) -> fitz.Document:
    return fitz.open(stream=pdf_bytes, filetype="pdf")


def page_has_text(page: fitz.Page, min_chars: int = 20) -> bool:
    """Heuristic: a page is 'digital' if PyMuPDF extracts at least `min_chars`
    non-whitespace characters. Below that we treat it as scanned/image-only."""
    text = page.get_text("text") or ""
    return len([c for c in text if not c.isspace()]) >= min_chars


def render_page_image(page: fitz.Page, dpi: int = 300) -> Image.Image:
    """Rasterise a PDF page to a PIL image at the requested DPI for OCR."""
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    return Image.open(io.BytesIO(pix.tobytes("png")))


def extract_pymupdf(page: fitz.Page) -> str:
    # 'text' preserves reading order and is the most reliable mode for prose.
    return page.get_text("text") or ""


def extract_pdfplumber(pdf_bytes: bytes, page_index: int) -> str:
    """Fallback that handles tables and multi-column layouts better than
    PyMuPDF in some cases. Imported lazily to avoid the cost when unused."""
    import pdfplumber

    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        page = pdf.pages[page_index]
        text = page.extract_text(x_tolerance=2, y_tolerance=3) or ""
        # Also extract tables as TSV so they survive into the text output.
        tables = page.extract_tables()
        if tables:
            table_blocks = []
            for tbl in tables:
                rows = ["\t".join(c or "" for c in row) for row in tbl]
                table_blocks.append("\n".join(rows))
            text = (text + "\n\n" + "\n\n".join(table_blocks)).strip()
        return text


def iter_pages(pdf_bytes: bytes) -> Iterator[fitz.Page]:
    doc = open_doc(pdf_bytes)
    try:
        for page in doc:
            yield page
    finally:
        doc.close()
