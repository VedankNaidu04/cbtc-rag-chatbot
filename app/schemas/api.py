"""Pydantic request/response schemas for the API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    num_pages: int
    num_chunks: int
    storage_uri: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question")
    top_k: int | None = Field(
        default=None, ge=1, le=20, description="Number of chunks to retrieve"
    )


class CitationModel(BaseModel):
    filename: str
    page_number: int
    score: float


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationModel]


class DocumentModel(BaseModel):
    id: str
    filename: str
    status: str
    num_pages: int
    num_chunks: int
    upload_date: str


class DeleteResponse(BaseModel):
    document_id: str
    deleted: bool


class HealthResponse(BaseModel):
    status: str
    documents: int
    vectors: int


class MaintenanceRequest(BaseModel):
    air_temperature_k: float = Field(..., description="Air temperature [K]")
    process_temperature_k: float = Field(..., description="Process temperature [K]")
    rotational_speed_rpm: float = Field(..., description="Rotational speed [rpm]")
    torque_nm: float = Field(..., description="Torque [Nm]")
    tool_wear_min: float = Field(..., description="Tool wear [min]")


class MaintenanceResponse(BaseModel):
    maintenance_required: bool
    confidence: float
    recommended_action: str
