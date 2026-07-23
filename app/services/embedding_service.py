"""Sentence-Transformers embedding service (all-MiniLM-L6-v2)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from app.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@lru_cache
def _get_model():
    """Lazily load and cache the embedding model (heavy import isolated here)."""
    from sentence_transformers import SentenceTransformer

    settings = get_settings()
    logger.info("Loading embedding model: %s", settings.embedding_model)
    return SentenceTransformer(settings.embedding_model)


def embedding_dimension() -> int:
    """Return the dimensionality of the embedding vectors."""
    return int(_get_model().get_sentence_embedding_dimension())


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a list of texts into an L2-normalized float32 matrix.

    Normalization lets us use inner-product (cosine) similarity in FAISS.
    """
    if not texts:
        return np.empty((0, embedding_dimension()), dtype="float32")

    model = _get_model()
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype="float32")


def embed_query(text: str) -> np.ndarray:
    """Embed a single query string into a normalized (1, dim) float32 matrix."""
    return embed_texts([text])
