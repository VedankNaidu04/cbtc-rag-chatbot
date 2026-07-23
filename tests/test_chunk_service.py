"""Unit tests for chunking (chunk_service)."""
from __future__ import annotations

from app.services.chunk_service import chunk_pages
from app.services.pdf_service import PageText


def test_chunk_pages_preserves_page_numbers():
    pages = [PageText(page_number=3, text="A" * 1200)]
    chunks = chunk_pages(pages, document_id="doc1", size=500, overlap=100)
    assert len(chunks) > 1
    assert all(c.page_number == 3 for c in chunks)
    assert all(c.chunk_id.startswith("doc1:") for c in chunks)


def test_chunk_ordinals_are_sequential():
    pages = [
        PageText(page_number=1, text="B" * 700),
        PageText(page_number=2, text="C" * 700),
    ]
    chunks = chunk_pages(pages, document_id="doc2", size=500, overlap=100)
    ordinals = [c.ordinal for c in chunks]
    assert ordinals == list(range(len(chunks)))


def test_short_page_is_single_chunk():
    pages = [PageText(page_number=1, text="Balise transmits position.")]
    chunks = chunk_pages(pages, document_id="doc3", size=500, overlap=100)
    assert len(chunks) == 1
    assert chunks[0].text == "Balise transmits position."
