"""Data access for documents and chunks (SQLite metadata)."""
from __future__ import annotations

from dataclasses import dataclass

from app.db.database import get_connection


@dataclass
class Document:
    """Metadata for an uploaded document."""

    id: str
    filename: str
    storage_uri: str
    status: str
    num_pages: int
    num_chunks: int
    upload_date: str


def create_document(
    *,
    doc_id: str,
    filename: str,
    storage_uri: str,
    num_pages: int,
    num_chunks: int,
    upload_date: str,
    status: str = "processed",
) -> None:
    """Insert a document row."""
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO documents
                (id, filename, storage_uri, status, num_pages, num_chunks, upload_date)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, filename, storage_uri, status, num_pages, num_chunks, upload_date),
        )


def add_chunks(chunks: list[tuple[str, str, int, int]]) -> None:
    """Bulk-insert chunk rows as (chunk_id, document_id, page_number, ordinal)."""
    if not chunks:
        return
    with get_connection() as conn:
        conn.executemany(
            """
            INSERT INTO chunks (chunk_id, document_id, page_number, ordinal)
            VALUES (?, ?, ?, ?)
            """,
            chunks,
        )


def list_documents() -> list[Document]:
    """Return all documents ordered by most recent upload."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM documents ORDER BY upload_date DESC"
        ).fetchall()
    return [Document(**dict(row)) for row in rows]


def get_document(doc_id: str) -> Document | None:
    """Return a single document by id, or None."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE id = ?", (doc_id,)
        ).fetchone()
    return Document(**dict(row)) if row else None


def delete_document(doc_id: str) -> bool:
    """Delete a document (and its chunks via cascade). Returns True if removed."""
    with get_connection() as conn:
        cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return cur.rowcount > 0
