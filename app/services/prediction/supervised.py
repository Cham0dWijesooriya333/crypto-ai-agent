from __future__ import annotations

from typing import Any
import uuid

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    log_loss, precision_recall_fscore_support,
)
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
    observed = None
    targets = None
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

    candidate_factories = {
        "logistic_regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1500, class_weight="balanced")
        ),
        "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(
            max_iter=160, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0,
            random_state=17,
        ),
    }
    cv_scores = {
        name: _walk_forward_log_loss(
            factory, x_train, y_train, purge=purge,
            observation_times=observed.reindex(x_train.index) if observed is not None else None,
            target_times=targets.reindex(x_train.index) if targets is not None else None,
        )
        for name, factory in candidate_factories.items()
    }
    valid_cv_scores = {name: score for name, score in cv_scores.items() if score is not None}
    if valid_cv_scores:
        selected_name = min(valid_cv_scores, key=valid_cv_scores.get)
        selection_method = "expanding walk-forward log loss within training partition"
    else:
        selected_name = "logistic_regression"
        selection_method = "logistic-regression fallback; insufficient internal walk-forward folds"

    model = candidate_factories[selected_name]()
    try:
        model.fit(x_train, y_train)
        raw_cal = _aligned_probabilities(model, x_cal)
        raw_test = _aligned_probabilities(model, x_test)
        raw_latest = _aligned_probabilities(model, latest_features)
        calibrator = LogisticRegression(max_iter=1000)
        calibrator.fit(np.log(np.clip(raw_cal, 1e-6, 1)).reshape(len(raw_cal), -1), y_cal)
        calibrated_test = _aligned_calibrated(calibrator, raw_test)
        calibrated_latest_rows = _aligned_calibrated(calibrator, raw_latest)
        latest = calibrated_latest_rows[0]
    except (ValueError, KeyError, IndexError):
        return _unavailable(len(dataset), "The selected model could not be fit and calibrated on the chronological partitions.")

    if not np.isfinite(latest).all() or abs(float(latest.sum()) - 1.0) > 1e-5:
        return _unavailable(len(dataset), "The calibrated probability distribution was invalid; no prediction was emitted.")

    y_test = y_test.astype(int)
    test_metrics = _classification_metrics(y_test.to_numpy(), calibrated_test, class_names)
    majority_label = int(y_train.mode().iloc[0])
    baseline_metrics = {
        "majority_class": _hard_prediction_metrics(
            y_test.to_numpy(), np.full(len(y_test), majority_label), class_names,
        ),
    }
    if class_names == CLASS_NAMES:
        baseline_metrics["always_neutral"] = _hard_prediction_metrics(
            y_test.to_numpy(), np.ones(len(y_test), dtype=int), class_names,
        )
        momentum_column = x_test["return_1"] if "return_1" in x_test else pd.Series(0.0, index=x_test.index)
        momentum_values = pd.to_numeric(momentum_column, errors="coerce").fillna(0).to_numpy()
        baseline_metrics["simple_momentum"] = _hard_prediction_metrics(
            y_test.to_numpy(), np.where(momentum_values > 0, 2, 0), class_names,
        )
    direction = class_names[int(np.argmax(latest))]
    return {
        "available": True,
        "status": "validated",
        "model": selected_name,
        "model_version": f"technical-{selected_name}-v1",
        "class_order": list(class_names),
        "direction": direction,
        "probabilities": {
            class_names[index]: round(float(latest[index]), 6) for index in range(3)
        },
        "batch_probabilities": (
            [
                {
                    class_names[index]: round(float(row[index]), 6)
                    for index in range(3)
                }
                for row in calibrated_latest_rows
            ]
            if len(calibrated_latest_rows) > 1 else None
        ),
        "calibration_status": "platt_multinomial",
        "model_selection": {
            "method": selection_method,
            "walk_forward_log_loss": cv_scores,
        },
        **test_metrics,
        "baseline_metrics": baseline_metrics,
        "historical_samples": n,
        "training_samples": len(x_train),
        "calibration_samples": len(x_cal),
        "holdout_samples": len(x_test),
        "model_reliability": {
            "status": "evaluated_not_proven",
            "calibration_status": "platt_multinomial",
            "holdout_samples": len(x_test),
            "note": "Reliability describes measured holdout behavior; it is not a guarantee of future performance.",
        },
        "model_run_id": str(uuid.uuid4()),
        "validation_method": "Chronological 60/20/20 train-calibration-untouched-holdout; candidate selection uses expanding walk-forward folds inside the training partition; overlapping label boundaries are purged.",
        "statistical_win_probability": None,
    }


def _walk_forward_log_loss(
    factory: Any,
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    purge: int,
    observation_times: pd.Series | None,
    target_times: pd.Series | None,
) -> float | None:
    count = len(features)
    minimum_train = max(30, int(count * 0.5))
    middle = int(count * 0.75)
    folds = [(minimum_train, middle), (middle, count)]
    losses: list[float] = []
    for validation_start, validation_end in folds:
        if validation_end - validation_start < 10:
            continue
        training_indices = features.index[:validation_start]
        if observation_times is not None and target_times is not None:
            boundary = observation_times.iloc[validation_start]
            training_indices = training_indices[
                target_times.loc[training_indices] <= boundary
            ]
        else:
            training_indices = training_indices[:max(0, len(training_indices) - max(1, purge))]
        x_fold = features.loc[training_indices]
        y_fold = labels.loc[training_indices]
        if len(x_fold) < 30 or y_fold.nunique() < 2:
            continue
        x_validation = features.iloc[validation_start:validation_end]
        y_validation = labels.iloc[validation_start:validation_end].astype(int)
        try:
            model = factory()
            model.fit(x_fold, y_fold)
            probabilities = _aligned_probabilities(model, x_validation)
            losses.append(float(log_loss(y_validation, probabilities, labels=[0, 1, 2])))
        except (ValueError, KeyError, IndexError):
            continue
    return float(np.mean(losses)) if losses else None


def _classification_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    class_names: tuple[str, str, str],
) -> dict[str, Any]:
    predictions = np.argmax(probabilities, axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1, 2], zero_division=0,
    )
    one_hot = np.eye(3, dtype=float)[labels]
    class_reliability: dict[str, Any] = {}
    for index, name in enumerate(class_names):
        class_probabilities = probabilities[:, index]
        class_labels = one_hot[:, index]
        bins: list[dict[str, Any]] = []
        ece = 0.0
        bin_indices = np.minimum((class_probabilities * 10).astype(int), 9)
        for bin_index in range(10):
            selected = bin_indices == bin_index
            if not np.any(selected):
                continue
            mean_probability = float(class_probabilities[selected].mean())
            observed_frequency = float(class_labels[selected].mean())
            count = int(selected.sum())
            ece += count / len(labels) * abs(mean_probability - observed_frequency)
            bins.append({
                "samples": count,
                "mean_probability": round(mean_probability, 4),
                "observed_frequency": round(observed_frequency, 4),
            })
        class_reliability[name] = {
            "expected_calibration_error": round(float(ece), 5),
            "bins": bins,
        }
    return {
        "holdout_accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "holdout_balanced_accuracy": round(float(balanced_accuracy_score(labels, predictions)), 4),
        "holdout_macro_f1": round(float(f1_score(labels, predictions, labels=[0, 1, 2], average="macro", zero_division=0)), 4),
        "holdout_log_loss": round(float(log_loss(labels, probabilities, labels=[0, 1, 2])), 5),
        "holdout_brier_score": round(float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))), 5),
        "holdout_confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1, 2]).tolist(),
        "holdout_class_metrics": {
            name: {
                "precision": round(float(precision[index]), 4),
                "recall": round(float(recall[index]), 4),
                "f1": round(float(f1[index]), 4),
                "support": int(support[index]),
            }
            for index, name in enumerate(class_names)
        },
        "holdout_reliability": class_reliability,
    }


def _hard_prediction_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: tuple[str, str, str],
) -> dict[str, Any]:
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1, 2], zero_division=0,
    )
    return {
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(labels, predictions)), 4),
        "macro_f1": round(float(f1_score(labels, predictions, labels=[0, 1, 2], average="macro", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1, 2]).tolist(),
        "class_metrics": {
            name: {
                "precision": round(float(precision[index]), 4),
                "recall": round(float(recall[index]), 4),
                "f1": round(float(f1[index]), 4),
                "support": int(support[index]),
            }
            for index, name in enumerate(class_names)
        },
    }
def _aligned_probabilities(model: Any, values: pd.DataFrame) -> np.ndarray:
    raw = model.predict_proba(values)
    result = np.zeros((len(values), 3), dtype=float)
    for index, label in enumerate(model.classes_):
        result[:, int(label)] = raw[:, index]
    return result


def _aligned_calibrated(calibrator: LogisticRegression, probabilities: np.ndarray) -> np.ndarray:
    raw = calibrator.predict_proba(
        np.log(np.clip(probabilities, 1e-6, 1)).reshape(len(probabilities), -1)
    )
    return raw[:, [int(np.where(calibrator.classes_ == label)[0][0]) for label in range(3)]]


def _unavailable(samples: int, message: str) -> dict[str, Any]:
    return {
        "available": False,
        "status": "insufficient_training_data",
        "message": message,
        "historical_samples": samples,
        "probabilities": None,
        "calibration_status": "unavailable",
        "holdout_accuracy": None,
        "holdout_balanced_accuracy": None,
        "holdout_macro_f1": None,
        "holdout_log_loss": None,
        "holdout_brier_score": None,
        "statistical_win_probability": None,
    }
