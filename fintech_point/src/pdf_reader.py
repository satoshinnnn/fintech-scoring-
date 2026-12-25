"""Fast PDF ingestion and selective table extraction using PyMuPDF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pymupdf

from src.page_filter import PageContent


@dataclass
class PdfReadSummary:
    """Result of reading an annual report PDF."""

    source_name: str
    total_pages: int
    scanned_pages: int
    pages: list[PageContent]


def _open_document(source: str | Path | bytes, filename: str | None = None) -> tuple[pymupdf.Document, str]:
    if isinstance(source, (bytes, bytearray)):
        doc = pymupdf.open(stream=bytes(source), filetype="pdf")
        return doc, filename or "uploaded_report.pdf"
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    return pymupdf.open(path), path.name


def read_pdf_pages(
    source: str | Path | bytes,
    min_chars_per_page: int = 80,
    filename: str | None = None,
) -> PdfReadSummary:
    """Extract text per page from a PDF quickly without full-document table overhead."""
    doc, source_name = _open_document(source, filename=filename)
    pages: list[PageContent] = []
    scanned_count = 0

    try:
        for idx, page in enumerate(doc, start=1):
            text = (page.get_text("text", sort=True) or "").strip()
            char_count = len(text)
            is_scanned = char_count < min_chars_per_page
            if is_scanned:
                scanned_count += 1
            pages.append(
                PageContent(
                    page_number=idx,
                    text=text,
                    char_count=char_count,
                    is_scanned_suspect=is_scanned,
                )
            )
    finally:
        doc.close()

    return PdfReadSummary(
        source_name=source_name,
        total_pages=len(pages),
        scanned_pages=scanned_count,
        pages=pages,
    )


def enrich_pages_with_tables(
    source: str | Path | bytes,
    selected_pages: Iterable[PageContent],
    filename: str | None = None,
    max_tables_per_page: int = 4,
) -> None:
    """Extract markdown tables only for selected pages to keep processing fast."""
    pages_by_num = {p.page_number: p for p in selected_pages}
    if not pages_by_num:
        return

    doc, _ = _open_document(source, filename=filename)
    try:
        for pnum, page_content in pages_by_num.items():
            if pnum < 1 or pnum > len(doc):
                continue
            page = doc[pnum - 1]
            if not hasattr(page, "find_tables"):
                continue
            try:
                finder = page.find_tables()
                tables = getattr(finder, "tables", []) or []
            except Exception:
                continue

            md_tables: list[str] = []
            for tbl in tables[:max_tables_per_page]:
                try:
                    md = tbl.to_markdown()
                except Exception:
                    continue
                if md and md.strip():
                    md_tables.append(md.strip())
            page_content.tables_markdown = md_tables
    finally:
        doc.close()


def render_pages_as_jpeg(
    source: str | Path | bytes,
    page_numbers: Iterable[int],
    dpi: int = 120,
    jpg_quality: int = 80,
    filename: str | None = None,
) -> dict[int, bytes]:
    """Render selected 1-based PDF pages to JPEG bytes for multimodal reading."""
    targets = sorted(set(int(p) for p in page_numbers if int(p) >= 1))
    if not targets:
        return {}

    rendered: dict[int, bytes] = {}
    doc, _ = _open_document(source, filename=filename)
    try:
        for pnum in targets:
            if pnum > len(doc):
                continue
            page = doc[pnum - 1]
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            rendered[pnum] = pix.tobytes("jpeg", jpg_quality=jpg_quality)
    finally:
        doc.close()
    return rendered
