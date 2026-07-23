"""Shared constants for the predictive-maintenance ML module."""
from __future__ import annotations

# Feature order MUST be identical for training and inference.
FEATURE_ORDER: list[str] = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
