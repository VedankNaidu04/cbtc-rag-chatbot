"""Health endpoint."""
from __future__ import annotations

from fastapi import APIRouter

from app.db import models
from app.schemas.api import HealthResponse
from app.services.vector_store import get_vector_store

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Report service status, document count, and vector count."""
    return HealthResponse(
        status="ok",
        documents=len(models.list_documents()),
        vectors=get_vector_store().count(),
    )
