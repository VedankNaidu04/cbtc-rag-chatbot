"""Semantic retrieval: embed a query and search the FAISS vector store."""
from __future__ import annotations

from app.config import get_settings
from app.services import embedding_service
from app.services.vector_store import SearchResult, get_vector_store


def retrieve(question: str, top_k: int | None = None) -> list[SearchResult]:
    """Return the most relevant chunks for a natural-language question."""
    k = top_k or get_settings().top_k
    query_vector = embedding_service.embed_query(question)
    return get_vector_store().search(query_vector, k)
