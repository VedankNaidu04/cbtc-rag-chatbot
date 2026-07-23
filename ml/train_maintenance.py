"""Train a predictive-maintenance classifier.

Uses the public AI4I 2020 Predictive Maintenance dataset if a CSV is present at
``ml/data/ai4i2020.csv`` (columns as published on the UCI repository). If the
file is absent, a synthetic dataset with realistic feature relationships is
generated so the pipeline is runnable offline.

Run:  python -m ml.train_maintenance
"""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import get_settings
from app.core.logging import get_logger
from ml.features import FEATURE_ORDER

logger = get_logger(__name__)

_REAL_CSV = os.path.join("ml", "data", "ai4i2020.csv")
_UCI_COLUMN_MAP = {
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "target",
}


def _load_real_dataset() -> pd.DataFrame:
    df = pd.read_csv(_REAL_CSV)
    df = df.rename(columns=_UCI_COLUMN_MAP)
    return df[[*FEATURE_ORDER, "target"]].dropna()


def _generate_synthetic_dataset(n: int = 8000, seed: int = 42) -> pd.DataFrame:
    """Generate a plausible synthetic maintenance dataset."""
    rng = np.random.default_rng(seed)
    air = rng.normal(300, 2.0, n)
    process = air + rng.normal(10, 1.0, n)
    speed = rng.normal(1500, 180, n)
    torque = rng.normal(40, 10, n).clip(3, 80)
    wear = rng.uniform(0, 250, n)

    # Failure likelihood rises with heat, torque, tool wear; strain from speed.
    strain = (
        0.03 * (process - 308)
        + 0.05 * (torque - 40)
        + 0.015 * (wear - 120)
        + 0.002 * (1500 - speed)
    )
    prob = 1.0 / (1.0 + np.exp(-strain))
    target = (rng.uniform(0, 1, n) < prob).astype(int)

    return pd.DataFrame(
        {
            "air_temperature_k": air,
            "process_temperature_k": process,
            "rotational_speed_rpm": speed,
            "torque_nm": torque,
            "tool_wear_min": wear,
            "target": target,
        }
    )


def load_dataset() -> pd.DataFrame:
    """Return the training dataset (real if available, else synthetic)."""
    if os.path.exists(_REAL_CSV):
        logger.info("Loading real dataset: %s", _REAL_CSV)
        return _load_real_dataset()
    logger.info("Real dataset not found; generating synthetic dataset.")
    return _generate_synthetic_dataset()


def train() -> str:
    """Train, evaluate, and serialize the model. Returns the model path."""
    settings = get_settings()
    df = load_dataset()

    x = df[FEATURE_ORDER].to_numpy(dtype="float64")
    y = df["target"].to_numpy(dtype="int64")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)

    proba = pipeline.predict_proba(x_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    logger.info("ROC-AUC: %.4f", roc_auc_score(y_test, proba))
    logger.info("\n%s", classification_report(y_test, preds, digits=3))

    os.makedirs(os.path.dirname(settings.ml_model_path) or ".", exist_ok=True)
    joblib.dump(
        {"pipeline": pipeline, "feature_order": FEATURE_ORDER},
        settings.ml_model_path,
    )
    logger.info("Saved model to %s", settings.ml_model_path)
    return settings.ml_model_path


if __name__ == "__main__":
    train()
