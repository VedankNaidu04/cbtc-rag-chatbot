"""FastAPI application entry point for the CBTC Knowledge Assistant."""
from __future__ import annotations

from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from fastapi import FastAPI

from app.api import (
    routes_chat,
    routes_documents,
    routes_health,
    routes_ml,
    routes_upload,
)
from app.core.logging import configure_logging, get_logger
from app.db.database import init_db

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Initialize resources on startup."""
    configure_logging()
    init_db()
    logger.info("CBTC Knowledge Assistant started.")
    yield
    logger.info("CBTC Knowledge Assistant shutting down.")


app = FastAPI(
    title="CBTC Knowledge Assistant",
    description=(
        "Retrieval-Augmented Generation over CBTC technical documentation, "
        "grounded with source citations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(routes_health.router)
app.include_router(routes_upload.router)
app.include_router(routes_chat.router)
app.include_router(routes_documents.router)
app.include_router(routes_ml.router)


@app.get("/", tags=["root"])
async def root() -> dict[str, str]:
    """Root endpoint with a pointer to the interactive docs."""
    return {"service": "CBTC Knowledge Assistant", "docs": "/docs"}
