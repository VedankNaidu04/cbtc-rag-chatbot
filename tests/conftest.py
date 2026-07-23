"""Shared pytest fixtures and offline test configuration."""
from __future__ import annotations

import os
import tempfile

import pytest

# Configure environment BEFORE app modules read settings.
os.environ.setdefault("STORAGE_BACKEND", "local")
os.environ.setdefault("AWS_REGION", "us-east-1")


@pytest.fixture(autouse=True)
def _isolated_paths(monkeypatch, tmp_path):
    """Point all runtime paths at a temp directory and reset cached settings."""
    from app import config

    data_dir = tmp_path / "data"
    (data_dir / "pdfs").mkdir(parents=True, exist_ok=True)
    (data_dir / "faiss").mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("LOCAL_PDF_DIR", str(data_dir / "pdfs"))
    monkeypatch.setenv("FAISS_DIR", str(data_dir / "faiss"))
    monkeypatch.setenv("SQLITE_PATH", str(data_dir / "metadata.db"))
    monkeypatch.setenv("ML_MODEL_PATH", str(tmp_path / "model.joblib"))

    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()
