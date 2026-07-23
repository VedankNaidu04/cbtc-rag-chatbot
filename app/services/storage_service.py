"""Document storage abstraction: Amazon S3 (boto3) with a local fallback.

The default backend is S3. A "local" backend is provided so the pipeline and
tests can run without AWS credentials. Selected via STORAGE_BACKEND.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod

from app.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class StorageService(ABC):
    """Interface for persisting and retrieving raw document bytes."""

    @abstractmethod
    def save(self, key: str, data: bytes) -> str:
        """Store bytes under ``key`` and return a locator (uri/path)."""

    @abstractmethod
    def load(self, key: str) -> bytes:
        """Return the bytes stored under ``key``."""

    @abstractmethod
    def delete(self, key: str) -> None:
        """Delete the object stored under ``key`` (no error if missing)."""


class S3StorageService(StorageService):
    """Amazon S3-backed storage using boto3."""

    def __init__(self) -> None:
        import boto3

        settings = get_settings()
        self._bucket = settings.s3_bucket
        self._prefix = settings.s3_prefix
        self._client = boto3.client(
            "s3",
            region_name=settings.aws_region,
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
        )

    def _full_key(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def save(self, key: str, data: bytes) -> str:
        full = self._full_key(key)
        self._client.put_object(Bucket=self._bucket, Key=full, Body=data)
        uri = f"s3://{self._bucket}/{full}"
        logger.info("Stored document in S3: %s", uri)
        return uri

    def load(self, key: str) -> bytes:
        full = self._full_key(key)
        obj = self._client.get_object(Bucket=self._bucket, Key=full)
        return obj["Body"].read()

    def delete(self, key: str) -> None:
        full = self._full_key(key)
        self._client.delete_object(Bucket=self._bucket, Key=full)
        logger.info("Deleted document from S3: s3://%s/%s", self._bucket, full)


class LocalStorageService(StorageService):
    """Local-filesystem storage (offline development / testing)."""

    def __init__(self, directory: str | None = None) -> None:
        settings = get_settings()
        self._dir = directory or settings.local_pdf_dir
        os.makedirs(self._dir, exist_ok=True)

    def _path(self, key: str) -> str:
        return os.path.join(self._dir, key)

    def save(self, key: str, data: bytes) -> str:
        path = self._path(key)
        os.makedirs(os.path.dirname(path) or self._dir, exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(data)
        logger.info("Stored document locally: %s", path)
        return path

    def load(self, key: str) -> bytes:
        with open(self._path(key), "rb") as fh:
            return fh.read()

    def delete(self, key: str) -> None:
        try:
            os.remove(self._path(key))
            logger.info("Deleted local document: %s", self._path(key))
        except FileNotFoundError:
            pass


_service: StorageService | None = None


def get_storage_service() -> StorageService:
    """Return a cached StorageService per the configured backend."""
    global _service
    if _service is None:
        backend = get_settings().storage_backend.lower()
        if backend == "local":
            _service = LocalStorageService()
        else:
            _service = S3StorageService()
        logger.info("Storage backend: %s", backend)
    return _service
