"""PDF text extraction and cleaning using PyMuPDF (image-safe, text-only)."""
from __future__ import annotations

import re
from dataclasses import dataclass

import fitz  # PyMuPDF

from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class PageText:
    """Cleaned text for a single PDF page (1-based page number)."""

    page_number: int
    text: str


_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_PAGE_NUMBER_LINE_RE = re.compile(r"^\s*(page\s*)?\d+\s*$", re.IGNORECASE)


def clean_text(raw: str) -> str:
    """Normalize whitespace and drop obvious noise lines.

    Removes blank lines, collapses repeated spaces, and strips lines that are
    just a page number. Does not attempt OCR — images/diagrams are ignored.
    """
    lines: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _PAGE_NUMBER_LINE_RE.match(stripped):
            continue
        stripped = _WHITESPACE_RE.sub(" ", stripped)
        lines.append(stripped)

    text = "\n".join(lines)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def extract_pages(pdf_bytes: bytes) -> list[PageText]:
    """Extract cleaned text per page from PDF bytes.

    Pages with no extractable text (e.g. pure image/diagram pages) are skipped
    and logged — they never raise. Returns only pages that yielded text.
    """
    pages: list[PageText] = []
    skipped = 0

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for index, page in enumerate(doc, start=1):
            try:
                raw = page.get_text("text")  # text layer only; images ignored
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Failed to read page %d: %s", index, exc)
                skipped += 1
                continue

            cleaned = clean_text(raw or "")
            if not cleaned:
                skipped += 1
                logger.info("Skipping page %d (no extractable text).", index)
                continue

            pages.append(PageText(page_number=index, text=cleaned))

    logger.info(
        "Extracted %d page(s) with text; skipped %d empty/image-only page(s).",
        len(pages),
        skipped,
    )
    return pages
