"""Document management endpoints: list and delete."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app.db import models
from app.schemas.api import DeleteResponse, DocumentModel
from app.services import rag_service

router = APIRouter(tags=["documents"])


@router.get("/documents", response_model=list[DocumentModel])
async def list_documents() -> list[DocumentModel]:
    """List all ingested documents."""
    return [
        DocumentModel(
            id=d.id,
            filename=d.filename,
            status=d.status,
            num_pages=d.num_pages,
            num_chunks=d.num_chunks,
            upload_date=d.upload_date,
        )
        for d in models.list_documents()
    ]


@router.delete("/documents/{document_id}", response_model=DeleteResponse)
async def delete_document(document_id: str) -> DeleteResponse:
    """Delete a document and all of its vectors/metadata."""
    deleted = rag_service.delete_document(document_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )
    return DeleteResponse(document_id=document_id, deleted=True)
