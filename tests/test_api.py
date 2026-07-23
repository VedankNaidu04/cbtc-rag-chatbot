"""API tests using FastAPI's TestClient with service layer mocked.

These tests avoid loading embedding models or calling AWS Bedrock by patching
the RAG service functions.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import rag_service
from app.services.rag_service import AnswerResult, Citation, IngestResult


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_root(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json()["service"] == "CBTC Knowledge Assistant"


def test_chat_grounded_answer(client, monkeypatch):
    def fake_answer(question, top_k=None):
        return AnswerResult(
            answer="ATP maintains safe train separation.",
            citations=[Citation(filename="cbtc.pdf", page_number=14, score=0.91)],
        )

    monkeypatch.setattr(rag_service, "answer_question", fake_answer)

    resp = client.post("/chat", json={"question": "What is ATP?"})
    assert resp.status_code == 200
    body = resp.json()
    assert "ATP" in body["answer"]
    assert body["citations"][0]["page_number"] == 14


def test_upload_rejects_non_pdf(client):
    resp = client.post(
        "/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 400


def test_upload_accepts_pdf(client, monkeypatch):
    def fake_ingest(filename, data):
        return IngestResult(
            document_id="abc123",
            filename=filename,
            num_pages=2,
            num_chunks=5,
            storage_uri="s3://bucket/abc123",
        )

    monkeypatch.setattr(rag_service, "ingest_pdf", fake_ingest)

    resp = client.post(
        "/upload",
        files={"file": ("cbtc.pdf", b"%PDF-1.4 fake", "application/pdf")},
    )
    assert resp.status_code == 200
    assert resp.json()["num_chunks"] == 5


def test_delete_missing_document(client, monkeypatch):
    monkeypatch.setattr(rag_service, "delete_document", lambda doc_id: False)
    resp = client.delete("/documents/nonexistent")
    assert resp.status_code == 404
