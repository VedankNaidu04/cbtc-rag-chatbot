"""Inference for the predictive-maintenance model."""
from __future__ import annotations

import os
from functools import lru_cache

import joblib
import numpy as np

from app.config import get_settings
from ml.features import FEATURE_ORDER


@lru_cache
def _load_bundle() -> dict:
    """Load and cache the serialized model bundle."""
    path = get_settings().ml_model_path
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return joblib.load(path)


def _recommended_action(required: bool, confidence: float) -> str:
    if not required:
        return "No action needed. Continue normal operation."
    if confidence >= 0.8:
        return "Schedule immediate maintenance; high failure risk."
    return "Plan maintenance soon and monitor equipment closely."


def predict(features: dict) -> dict:
    """Predict maintenance requirement from a feature dict.

    Returns keys: maintenance_required, confidence, recommended_action.
    """
    bundle = _load_bundle()
    pipeline = bundle["pipeline"]
    order = bundle.get("feature_order", FEATURE_ORDER)

    row = np.array([[float(features[name]) for name in order]], dtype="float64")
    proba = float(pipeline.predict_proba(row)[0, 1])
    required = proba >= 0.5

    return {
        "maintenance_required": bool(required),
        "confidence": round(proba if required else 1.0 - proba, 4),
        "recommended_action": _recommended_action(required, proba),
    }
