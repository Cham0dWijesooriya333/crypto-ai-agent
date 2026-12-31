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
            [
                samples[-1]["sample_id"] if samples else None,
                len(samples),
                current_features,
            ],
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
                status="collecting_training_data" if model_name == "news_impact" else "insufficient_training_data",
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
    status = "available" if available else (
        "collecting_training_data"
        if any(item.get("status") == "collecting_training_data" for item in predictions.values())
        else "insufficient_training_data"
    )
    return {
        "available": available,
        "status": status,
        "model": model_name,
        "predictions": predictions,
        "warning": "Direction probabilities are not probabilities of profitable trades.",
    }


def predict_many_from_history(
    model_name: str,
    symbol: str,
    horizons: tuple[str, ...],
    current_feature_rows: list[dict[str, float] | None],
    item_ids: list[str],
) -> list[dict[str, Any]]:
    if len(current_feature_rows) != len(item_ids):
        raise ValueError("Current feature rows and item IDs must have the same length.")
    outputs = [
        {"article_id": article_id, "predictions": {}}
        for article_id in item_ids
    ]
    for horizon in horizons:
        samples = load_prediction_samples(model_name, symbol, horizon)
        signature = hashlib.sha256(json.dumps(
            [
                samples[-1]["sample_id"] if samples else None,
                len(samples),
                current_feature_rows,
            ],
            sort_keys=True,
        ).encode("utf-8")).hexdigest()
        key = (model_name, symbol.upper() + ":batch:" + horizon)
        cached = _CACHE.get(key)
        if cached and cached[0] > time.monotonic() and cached[1] == signature:
            horizon_outputs = cached[2]["items"]
        else:
            horizon_outputs = _predict_many_for_horizon(
                model_name, symbol, horizon, samples, current_feature_rows,
            )
            _CACHE[key] = (
                time.monotonic() + _CACHE_TTL_SECONDS,
                signature,
                {"items": horizon_outputs},
            )
        for index, prediction in enumerate(horizon_outputs):
            outputs[index]["predictions"][horizon] = prediction
    return outputs


def _predict_many_for_horizon(
    model_name: str,
    symbol: str,
    horizon: str,
    samples: list[dict[str, Any]],
    current_feature_rows: list[dict[str, float] | None],
) -> list[dict[str, Any]]:
    if len(samples) < settings.prediction_min_train_samples:
        unavailable = _unavailable(
            len(samples),
            f"Need at least {settings.prediction_min_train_samples} matured, timestamp-aligned outcomes; have {len(samples)}.",
            status="collecting_training_data" if model_name == "news_impact" else "insufficient_training_data",
        )
        return [dict(unavailable) for _ in current_feature_rows]

    frame = pd.DataFrame([item["features"] for item in samples])
    labels = pd.Series([item["label"] for item in samples])
    valid_positions = [
        index for index, features in enumerate(current_feature_rows)
        if isinstance(features, dict) and features
    ]
    if not valid_positions:
        unavailable = _unavailable(len(samples), "Current item features are incomplete.")
        return [dict(unavailable) for _ in current_feature_rows]

    current = pd.DataFrame(
        [current_feature_rows[index] for index in valid_positions],
    ).reindex(columns=frame.columns)
    complete_mask = current.notna().all(axis=1)
    complete_positions = [
        valid_positions[index]
        for index, is_complete in enumerate(complete_mask.to_numpy())
        if is_complete
    ]
    current = current.loc[complete_mask]
    output_by_position: dict[int, dict[str, Any]] = {}
    if current.empty:
        unavailable = _unavailable(
            len(samples), "Current item features do not match the validated training inputs.",
        )
        output_by_position = {
            index: dict(unavailable) for index in valid_positions
        }
    else:
        observations = pd.Series([item["observed_at_utc"] for item in samples])
        targets = pd.Series([item["target_at_utc"] for item in samples])
        result = train_calibrated_classifier(
            frame, labels, minimum_samples=settings.prediction_min_train_samples,
            purge=1, prediction_features=current,
            observation_times=observations, target_times=targets,
        )
        batch = result.get("batch_probabilities")
        if result.get("available") and isinstance(batch, list) and len(batch) == len(complete_positions):
            for position, probabilities in zip(complete_positions, batch):
                prediction = {
                    key: value for key, value in result.items()
                    if key != "batch_probabilities"
                }
                prediction["probabilities"] = probabilities
                prediction["direction"] = max(probabilities, key=probabilities.get)
                output_by_position[position] = prediction
        else:
            prediction = {
                key: value for key, value in result.items()
                if key != "batch_probabilities"
            }
            output_by_position.update({
                position: dict(prediction)
                for position in valid_positions
            })

    unavailable_features = _unavailable(
        len(samples), "Current item features are incomplete.",
    )
    return [
        output_by_position.get(index, dict(unavailable_features))
        for index in range(len(current_feature_rows))
    ]


def _unavailable(
    samples: int, message: str, *, status: str = "insufficient_training_data",
) -> dict[str, Any]:
    return {
        "available": False,
        "status": status,
        "message": message,
        "historical_samples": samples,
        "probabilities": None,
        "holdout_accuracy": None,
        "statistical_win_probability": None,
    }
