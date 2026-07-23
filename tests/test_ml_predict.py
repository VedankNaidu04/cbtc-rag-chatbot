"""Unit test for the predictive-maintenance ML pipeline (train + predict)."""
from __future__ import annotations

from ml import predict as predict_mod
from ml.train_maintenance import train


def test_train_and_predict(monkeypatch):
    # Train on the synthetic dataset (no real CSV present in tests).
    train()
    predict_mod._load_bundle.cache_clear()

    healthy = {
        "air_temperature_k": 298.0,
        "process_temperature_k": 306.0,
        "rotational_speed_rpm": 1600.0,
        "torque_nm": 30.0,
        "tool_wear_min": 10.0,
    }
    result = predict_mod.predict(healthy)

    assert set(result) == {
        "maintenance_required",
        "confidence",
        "recommended_action",
    }
    assert isinstance(result["maintenance_required"], bool)
    assert 0.0 <= result["confidence"] <= 1.0
    assert isinstance(result["recommended_action"], str)
