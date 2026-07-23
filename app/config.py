"""Application configuration loaded from environment variables (.env)."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central, env-driven settings for the CBTC Knowledge Assistant."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ----- AWS -----
    aws_region: str = "us-east-1"
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None

    # ----- Storage -----
    storage_backend: str = "local"  # "local" | "s3"
    s3_bucket: str = "cbtc-knowledge-assistant"
    s3_prefix: str = "documents/"

    # ----- Bedrock LLM -----
    bedrock_model_id: str = "anthropic.claude-3-5-sonnet-20240620-v1:0"
    bedrock_max_tokens: int = 1024
    bedrock_temperature: float = 0.1

    # ----- Embeddings -----
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # ----- Chunking -----
    chunk_size: int = 500
    chunk_overlap: int = 100

    # ----- Retrieval -----
    top_k: int = 4

    # ----- Paths -----
    data_dir: str = "data"
    faiss_dir: str = "data/faiss"
    local_pdf_dir: str = "data/pdfs"
    sqlite_path: str = "data/metadata.db"

    # ----- ML extension -----
    ml_model_path: str = "ml/maintenance_model.joblib"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
