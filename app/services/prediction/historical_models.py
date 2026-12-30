from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from app.config import settings
from app.services.history_service import load_prediction_samples, save_model_training_run
from app.services.prediction.supervised import train_calibrated_classifier

_CACHE: dict[tuple[str, str], tuple[float, str, dict[str, Any]]] = {}
_CACHE_TTL_SECONDS = 300


def predict_from_history(
    model_name: str,
    symbol: str,
    horizons: tuple[str, ...],
    current_features: dict[str, float] | None,
) -> dict[str, Any]:
    predictions: dict[str, Any] = {}
    for horizon in horizons:
        samples = load_prediction_samples(model_name, symbol, horizon)
        if not current_features:
            predictions[horizon] = _unavailable(len(samples), "Current model features are incomplete.")
            continue
        signature = hashlib.sha256(json.dumps(
            [samples[-1]["sample_id"] if samples else None, len(samples)],
            sort_keys=True,
        ).encode("utf-8")).hexdigest()
        key = (model_name, symbol.upper() + ":" + horizon)
        cached = _CACHE.get(key)
        if cached and cached[0] > time.monotonic() and cached[1] == signature:
            predictions[horizon] = {**cached[2], "cached": True}
            continue
        if len(samples) < settings.prediction_min_train_samples:
            output = _unavailable(
                len(samples),
                f"Need at least {settings.prediction_min_train_samples} matured, timestamp-aligned outcomes; have {len(samples)}.",
            )
        else:
            frame = pd.DataFrame([item["features"] for item in samples])
            labels = pd.Series([item["label"] for item in samples])
            current = pd.DataFrame([current_features], columns=frame.columns)
            observation_times = pd.Series([item["observed_at_utc"] for item in samples])
            target_times = pd.Series([item["target_at_utc"] for item in samples])
            output = train_calibrated_classifier(
                frame, labels, minimum_samples=settings.prediction_min_train_samples,
                purge=1, prediction_features=current,
                class_names=("low", "medium", "high") if model_name == "event_sensitivity" else ("down", "neutral", "up"),
                observation_times=observation_times,
                target_times=target_times,
            )
            if output.get("model_run_id"):
                now = datetime.now(timezone.utc).isoformat()
                try:
                    save_model_training_run({
                        **output, "model_name": f"{model_name}:{horizon}",
                        "started_at_utc": now, "completed_at_utc": now,
                    })
                except Exception:
                    output = {
                        **output,
                        "persistence_warning": "Model output exists but its training-run metadata could not be persisted.",
                    }
        output = {
            **output,
            "horizon": horizon,
            "computed_at_utc": datetime.now(timezone.utc).isoformat(),
            "prediction_feature_age_note": "Historical model retraining is cached for up to five minutes; this is not a tick-by-tick prediction.",
        }
        _CACHE[key] = (time.monotonic() + _CACHE_TTL_SECONDS, signature, output)
        predictions[horizon] = output
    available = any(item.get("available") for item in predictions.values())
    return {
        "available": available,
        "status": "available" if available else "insufficient_training_data",
        "model": model_name,
        "predictions": predictions,
        "warning": "Direction probabilities are not probabilities of profitable trades.",
    }


def _unavailable(samples: int, message: str) -> dict[str, Any]:
    return {
        "available": False,
        "status": "insufficient_training_data",
        "message": message,
        "historical_samples": samples,
        "probabilities": None,
        "holdout_accuracy": None,
        "statistical_win_probability": None,
    }
