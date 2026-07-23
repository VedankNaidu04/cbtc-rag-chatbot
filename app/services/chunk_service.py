"""Split page text into overlapping character chunks with page metadata."""
from __future__ import annotations

from dataclasses import dataclass

from app.config import get_settings
from app.core.logging import get_logger
from app.services.pdf_service import PageText

logger = get_logger(__name__)


@dataclass
class Chunk:
    """A text chunk with traceability metadata."""

    chunk_id: str
    text: str
    page_number: int
    ordinal: int  # position of the chunk within the document (0-based)


def _split_page(text: str, size: int, overlap: int) -> list[str]:
    """Split a single page's text into overlapping windows of ``size`` chars."""
    if size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    if len(text) <= size:
        return [text] if text.strip() else []

    step = size - overlap
    chunks: list[str] = []
    for start in range(0, len(text), step):
        window = text[start : start + size].strip()
        if window:
            chunks.append(window)
        if start + size >= len(text):
            break
    return chunks


def chunk_pages(
    pages: list[PageText],
    document_id: str,
    size: int | None = None,
    overlap: int | None = None,
) -> list[Chunk]:
    """Chunk all pages of a document, preserving page numbers for citations."""
    settings = get_settings()
    size = size or settings.chunk_size
    overlap = overlap if overlap is not None else settings.chunk_overlap

    chunks: list[Chunk] = []
    ordinal = 0
    for page in pages:
        for piece in _split_page(page.text, size, overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"{document_id}:{ordinal}",
                    text=piece,
                    page_number=page.page_number,
                    ordinal=ordinal,
                )
            )
            ordinal += 1

    logger.info("Created %d chunk(s) for document %s.", len(chunks), document_id)
    return chunks
