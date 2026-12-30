from __future__ import annotations

from typing import Any
import uuid

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASS_NAMES = ("down", "neutral", "up")


def train_calibrated_classifier(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    minimum_samples: int,
    purge: int = 1,
    prediction_features: pd.DataFrame | None = None,
    class_names: tuple[str, str, str] = CLASS_NAMES,
    observation_times: pd.Series | None = None,
    target_times: pd.Series | None = None,
) -> dict[str, Any]:
    all_features = features.replace([np.inf, -np.inf], np.nan)
    latest_features = prediction_features if prediction_features is not None else all_features.tail(1)
    latest_features = latest_features.replace([np.inf, -np.inf], np.nan).dropna()
    if latest_features.empty:
        return _unavailable(0, "Latest feature row is incomplete; no current prediction was emitted.")
    dataset = all_features.dropna()
    labels = labels.reindex(dataset.index)
    valid = labels.notna()
    dataset = dataset.loc[valid]
    labels = labels.loc[valid].astype(int)
    if len(dataset) < minimum_samples:
        return _unavailable(len(dataset), f"Need at least {minimum_samples} labeled chronological samples; have {len(dataset)}.")

    n = len(dataset)
    train_end = int(n * 0.60)
    calibration_end = int(n * 0.80)
    calibration_start = train_end
    test_start = calibration_end
    if observation_times is not None and target_times is not None:
        observed = pd.to_datetime(observation_times.reindex(dataset.index), utc=True, errors="coerce")
        targets = pd.to_datetime(target_times.reindex(dataset.index), utc=True, errors="coerce")
        train_indices = dataset.index[:train_end]
        calibration_indices = dataset.index[calibration_start:calibration_end]
        calibration_boundary = observed.iloc[calibration_start]
        test_boundary = observed.iloc[test_start]
        if pd.isna(calibration_boundary) or pd.isna(test_boundary):
            return _unavailable(len(dataset), "Observation timestamps are incomplete; temporal leakage could not be excluded.")
        train_indices = train_indices[targets.loc[train_indices] <= calibration_boundary]
        calibration_indices = calibration_indices[targets.loc[calibration_indices] <= test_boundary]
        x_train, y_train = dataset.loc[train_indices], labels.loc[train_indices]
        x_cal, y_cal = dataset.loc[calibration_indices], labels.loc[calibration_indices]
    else:
        train_stop = train_end - max(1, purge)
        calibration_stop = calibration_end - max(1, purge)
        x_train, y_train = dataset.iloc[:train_stop], labels.iloc[:train_stop]
        x_cal, y_cal = dataset.iloc[calibration_start:calibration_stop], labels.iloc[calibration_start:calibration_stop]
    x_test, y_test = dataset.iloc[test_start:], labels.iloc[test_start:]
    if len(x_cal) < 30 or len(x_test) < 30 or y_train.nunique() != 3 or y_cal.nunique() != 3:
        return _unavailable(len(dataset), "Chronological train, calibration, and holdout windows need sufficient samples from all three classes.")

    candidates = {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1500, class_weight="balanced")
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=160, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0,
            random_state=17,
        ),
    }
    fitted: list[tuple[str, Any, Any, Any, float, Any]] = []
    for name, model in candidates.items():
        try:
            model.fit(x_train, y_train)
            raw_cal = _aligned_probabilities(model, x_cal)
            raw_test = _aligned_probabilities(model, x_test)
            raw_latest = _aligned_probabilities(model, latest_features)
            calibrator = LogisticRegression(max_iter=1000)
            calibrator.fit(np.log(np.clip(raw_cal, 1e-6, 1)).reshape(len(raw_cal), -1), y_cal)
            calibrated_cal = _aligned_calibrated(calibrator, raw_cal)
            calibrated_test = _aligned_calibrated(calibrator, raw_test)
            score = float(log_loss(y_cal, calibrated_cal, labels=[0, 1, 2]))
            fitted.append((name, model, calibrator, calibrated_test, score, raw_latest))
        except (ValueError, KeyError, IndexError):
            continue
    if not fitted:
        return _unavailable(len(dataset), "No candidate model could be trained and calibrated on the available chronological samples.")
    name, model, calibrator, calibrated_test, _, raw_latest = min(fitted, key=lambda row: row[4])
    y_test = y_test.astype(int)
    prediction = np.argmax(calibrated_test, axis=1)
    latest = _aligned_calibrated(calibrator, raw_latest)[0]
    return {
        "available": True,
        "status": "validated",
        "model": name,
        "class_order": list(class_names),
        "probabilities": {class_names[index]: round(float(latest[index]), 6) for index in range(3)},
        "holdout_accuracy": round(float(accuracy_score(y_test, prediction)), 4),
        "holdout_balanced_accuracy": round(float(balanced_accuracy_score(y_test, prediction)), 4),
        "holdout_log_loss": round(float(log_loss(y_test, calibrated_test, labels=[0, 1, 2])), 5),
        "historical_samples": n,
        "training_samples": len(x_train),
        "calibration_samples": len(x_cal),
        "holdout_samples": len(x_test),
        "model_run_id": str(uuid.uuid4()),
        "validation_method": "Chronological 60/20/20 train-calibration-holdout; overlapping label boundary purged; model selected on calibration only.",
    }


def _aligned_probabilities(model: Any, values: pd.DataFrame) -> np.ndarray:
    raw = model.predict_proba(values)
    result = np.zeros((len(values), 3), dtype=float)
    for index, label in enumerate(model.classes_):
        result[:, int(label)] = raw[:, index]
    return result


def _aligned_calibrated(calibrator: LogisticRegression, probabilities: np.ndarray) -> np.ndarray:
    return calibrator.predict_proba(np.log(np.clip(probabilities, 1e-6, 1)).reshape(len(probabilities), -1))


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
