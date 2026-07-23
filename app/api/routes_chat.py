"""Chat endpoint: grounded question answering with citations."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app.core.logging import get_logger
from app.schemas.api import ChatRequest, ChatResponse, CitationModel
from app.services import rag_service

logger = get_logger(__name__)
router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Answer a question using retrieved CBTC documentation."""
    try:
        result = rag_service.answer_question(request.question, request.top_k)
    except Exception as exc:  # pragma: no cover - surfaced as 500
        logger.exception("Chat failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate an answer.",
        ) from exc

    return ChatResponse(
        answer=result.answer,
        citations=[
            CitationModel(
                filename=c.filename, page_number=c.page_number, score=c.score
            )
            for c in result.citations
        ],
    )
