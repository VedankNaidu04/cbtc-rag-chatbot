"""FAISS vector store with per-vector metadata and document-level deletion.

Uses an IndexIDMap2 over IndexFlatIP so that:
  * cosine similarity is computed via inner product on normalized vectors, and
  * vectors can be removed by id when a document is deleted.

The index and its metadata sidecar are persisted to disk under FAISS_DIR.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass

import faiss
import numpy as np

from app.config import get_settings
from app.core.logging import get_logger
from app.services import embedding_service

logger = get_logger(__name__)

_INDEX_FILE = "index.faiss"
_META_FILE = "metadata.json"


@dataclass
class SearchResult:
    """A retrieved chunk with its similarity score and metadata."""

    score: float
    text: str
    document_id: str
    filename: str
    page_number: int
    chunk_id: str


class VectorStore:
    """Thread-safe FAISS-backed vector store persisted to disk."""

    def __init__(self, directory: str | None = None) -> None:
        settings = get_settings()
        self.directory = directory or settings.faiss_dir
        os.makedirs(self.directory, exist_ok=True)

        self._lock = threading.Lock()
        self._dim = embedding_service.embedding_dimension()
        self._index_path = os.path.join(self.directory, _INDEX_FILE)
        self._meta_path = os.path.join(self.directory, _META_FILE)

        # metadata: id (int) -> record dict; next_id: monotonic counter
        self._meta: dict[int, dict] = {}
        self._next_id: int = 0
        self._index: faiss.Index = self._load_or_create()

    # ----- persistence -----
    def _load_or_create(self) -> faiss.Index:
        if os.path.exists(self._index_path) and os.path.exists(self._meta_path):
            logger.info("Loading FAISS index from %s", self.directory)
            index = faiss.read_index(self._index_path)
            with open(self._meta_path, encoding="utf-8") as fh:
                payload = json.load(fh)
            self._meta = {int(k): v for k, v in payload.get("meta", {}).items()}
            self._next_id = int(payload.get("next_id", 0))
            return index

        logger.info("Creating new FAISS index (dim=%d)", self._dim)
        base = faiss.IndexFlatIP(self._dim)
        return faiss.IndexIDMap2(base)

    def _persist(self) -> None:
        faiss.write_index(self._index, self._index_path)
        payload = {
            "next_id": self._next_id,
            "meta": {str(k): v for k, v in self._meta.items()},
        }
        tmp = self._meta_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp, self._meta_path)

    # ----- write -----
    def add_chunks(self, records: list[dict], vectors: np.ndarray) -> int:
        """Add chunk records with their vectors. Returns number added.

        Each record must contain: text, document_id, filename, page_number,
        chunk_id.
        """
        if len(records) == 0:
            return 0
        if vectors.shape[0] != len(records):
            raise ValueError("records and vectors length mismatch")

        with self._lock:
            ids = np.arange(
                self._next_id, self._next_id + len(records), dtype="int64"
            )
            self._index.add_with_ids(vectors.astype("float32"), ids)
            for vid, record in zip(ids.tolist(), records):
                self._meta[vid] = record
            self._next_id += len(records)
            self._persist()

        logger.info("Added %d vector(s) to the store.", len(records))
        return len(records)

    # ----- read -----
    def search(self, query_vector: np.ndarray, top_k: int) -> list[SearchResult]:
        """Return the top_k most similar chunks for a (1, dim) query vector."""
        with self._lock:
            if self._index.ntotal == 0:
                return []
            k = min(top_k, self._index.ntotal)
            scores, ids = self._index.search(query_vector.astype("float32"), k)

        results: list[SearchResult] = []
        for score, vid in zip(scores[0].tolist(), ids[0].tolist()):
            if vid == -1:
                continue
            record = self._meta.get(int(vid))
            if record is None:
                continue
            results.append(
                SearchResult(
                    score=float(score),
                    text=record["text"],
                    document_id=record["document_id"],
                    filename=record["filename"],
                    page_number=int(record["page_number"]),
                    chunk_id=record["chunk_id"],
                )
            )
        return results

    # ----- delete -----
    def delete_document(self, document_id: str) -> int:
        """Remove all vectors belonging to a document. Returns count removed."""
        with self._lock:
            ids = [
                vid
                for vid, rec in self._meta.items()
                if rec.get("document_id") == document_id
            ]
            if not ids:
                return 0
            selector = np.array(ids, dtype="int64")
            self._index.remove_ids(selector)
            for vid in ids:
                self._meta.pop(vid, None)
            self._persist()

        logger.info("Removed %d vector(s) for document %s.", len(ids), document_id)
        return len(ids)

    def count(self) -> int:
        """Return the total number of vectors currently stored."""
        return int(self._index.ntotal)


_store: VectorStore | None = None
_store_lock = threading.Lock()


def get_vector_store() -> VectorStore:
    """Return a process-wide singleton VectorStore."""
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = VectorStore()
    return _store
