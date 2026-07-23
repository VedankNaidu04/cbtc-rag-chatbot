"""RAG orchestration: document ingestion and grounded question answering."""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from app.core.logging import get_logger
from app.db import models
from app.services import (
    chunk_service,
    embedding_service,
    llm_service,
    pdf_service,
    retrieval_service,
)
from app.services.storage_service import get_storage_service
from app.services.vector_store import get_vector_store

logger = get_logger(__name__)


@dataclass
class IngestResult:
    """Summary of an ingestion run."""

    document_id: str
    filename: str
    num_pages: int
    num_chunks: int
    storage_uri: str


@dataclass
class Citation:
    """A source reference returned alongside an answer."""

    filename: str
    page_number: int
    score: float


@dataclass
class AnswerResult:
    """A grounded answer plus its supporting citations."""

    answer: str
    citations: list[Citation]


def ingest_pdf(filename: str, pdf_bytes: bytes) -> IngestResult:
    """Full ingestion pipeline: store -> extract -> chunk -> embed -> index."""
    document_id = uuid.uuid4().hex
    storage_key = f"{document_id}_{filename}"

    storage_uri = get_storage_service().save(storage_key, pdf_bytes)

    pages = pdf_service.extract_pages(pdf_bytes)
    if not pages:
        raise ValueError("No extractable text found in the PDF.")

    chunks = chunk_service.chunk_pages(pages, document_id)
    if not chunks:
        raise ValueError("PDF produced no text chunks.")

    vectors = embedding_service.embed_texts([c.text for c in chunks])

    records = [
        {
            "text": c.text,
            "document_id": document_id,
            "filename": filename,
            "page_number": c.page_number,
            "chunk_id": c.chunk_id,
        }
        for c in chunks
    ]
    get_vector_store().add_chunks(records, vectors)

    models.create_document(
        doc_id=document_id,
        filename=filename,
        storage_uri=storage_uri,
        num_pages=len(pages),
        num_chunks=len(chunks),
        upload_date=datetime.now(timezone.utc).isoformat(),
    )
    models.add_chunks(
        [(c.chunk_id, document_id, c.page_number, c.ordinal) for c in chunks]
    )

    logger.info(
        "Ingested %s: %d page(s), %d chunk(s).", filename, len(pages), len(chunks)
    )
    return IngestResult(
        document_id=document_id,
        filename=filename,
        num_pages=len(pages),
        num_chunks=len(chunks),
        storage_uri=storage_uri,
    )


def answer_question(question: str, top_k: int | None = None) -> AnswerResult:
    """Retrieve relevant chunks and generate a grounded, cited answer."""
    results = retrieval_service.retrieve(question, top_k)

    if not results:
        return AnswerResult(
            answer="I could not find this information in the provided documents.",
            citations=[],
        )

    context_blocks = [
        f"[{r.filename}, page {r.page_number}]\n{r.text}" for r in results
    ]
    answer = llm_service.generate_answer(question, context_blocks)

    # De-duplicate citations by (filename, page), keeping the best score.
    best: dict[tuple[str, int], float] = {}
    for r in results:
        key = (r.filename, r.page_number)
        if key not in best or r.score > best[key]:
            best[key] = r.score
    citations = [
        Citation(filename=fn, page_number=pg, score=score)
        for (fn, pg), score in best.items()
    ]
    citations.sort(key=lambda c: c.score, reverse=True)

    return AnswerResult(answer=answer, citations=citations)


def delete_document(document_id: str) -> bool:
    """Remove a document's vectors, storage object, and metadata."""
    document = models.get_document(document_id)
    if document is None:
        return False

    get_vector_store().delete_document(document_id)

    storage_key = f"{document_id}_{document.filename}"
    try:
        get_storage_service().delete(storage_key)
    except Exception as exc:  # pragma: no cover - best-effort cleanup
        logger.warning("Failed to delete stored object for %s: %s", document_id, exc)

    models.delete_document(document_id)
    logger.info("Deleted document %s (%s).", document_id, document.filename)
    return True
