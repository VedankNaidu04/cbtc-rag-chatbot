"""Predictive maintenance endpoint (classic ML extension)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app.core.logging import get_logger
from app.schemas.api import MaintenanceRequest, MaintenanceResponse

logger = get_logger(__name__)
router = APIRouter(tags=["ml"])


@router.post("/predict-maintenance", response_model=MaintenanceResponse)
async def predict_maintenance(request: MaintenanceRequest) -> MaintenanceResponse:
    """Predict whether equipment maintenance is required."""
    from ml.predict import predict as ml_predict

    try:
        result = ml_predict(request.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Maintenance model not trained. Run: python -m ml.train_maintenance",
        ) from exc
    except Exception as exc:  # pragma: no cover
        logger.exception("Maintenance prediction failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed.",
        ) from exc

    return MaintenanceResponse(**result)
