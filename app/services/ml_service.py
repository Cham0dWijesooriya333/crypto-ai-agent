from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "rsi_14", "return_1", "return_3", "volume_change", "macd_histogram",
    "ema_9", "ema_20", "ema_21", "ema_50", "ema_200", "atr_pct",
    "adx_14", "momentum_10_pct", "volatility_20_pct", "volume_ratio_20",
]


def train_and_predict(data: pd.DataFrame) -> dict[str, Any]:
    work = data.copy()
    work["target"] = (work["close"].shift(-1) > work["close"]).astype(int)
    train = work.iloc[:-1].dropna(subset=FEATURES + ["target"])
    latest = work.iloc[[-1]].dropna(subset=FEATURES)
    if len(train) < 150 or latest.empty:
        return {
            "available": False,
            "message": "At least 150 clean historical samples are required for chronological training, calibration, and holdout evaluation.",
            "statistical_win_probability": None,
        }

    train_end = int(len(train) * 0.6)
    calibration_end = int(len(train) * 0.8)
    x_train, y_train = train[FEATURES].iloc[:train_end - 1], train["target"].iloc[:train_end - 1]
    x_cal, y_cal = train[FEATURES].iloc[train_end:calibration_end - 1], train["target"].iloc[train_end:calibration_end - 1]
    x_test, y_test = train[FEATURES].iloc[calibration_end:], train["target"].iloc[calibration_end:]
    if y_train.nunique() < 2 or y_cal.nunique() < 2 or len(x_test) < 20:
        return {
            "available": False,
            "message": "Historical windows need both direction classes and at least 20 holdout samples for calibrated evaluation.",
            "statistical_win_probability": None,
        }

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1200, class_weight="balanced"))
    model.fit(x_train, y_train)
    class_index = list(model.classes_).index(1)
    raw_calibration = model.predict_proba(x_cal)[:, class_index]
    raw_test = model.predict_proba(x_test)[:, class_index]

    # Fit Platt scaling only on the middle, chronologically later calibration window.
    calibrator = LogisticRegression(max_iter=1200)
    calibrator.fit(_logit(raw_calibration).reshape(-1, 1), y_cal)
    calibrated_test = calibrator.predict_proba(_logit(raw_test).reshape(-1, 1))[:, 1]
    calibrated_latest = calibrator.predict_proba(
        _logit(model.predict_proba(latest[FEATURES])[:, class_index]).reshape(-1, 1)
    )[0, 1]
    holdout_accuracy = float(accuracy_score(y_test, calibrated_test >= 0.5))
    balanced = float(balanced_accuracy_score(y_test, calibrated_test >= 0.5))
    return {
        "available": True,
        "model": "standardized logistic-regression classifier with Platt calibration",
        "probability_up": round(float(calibrated_latest), 4),
        "probability_down": round(float(1 - calibrated_latest), 4),
        "model_confidence": round(float(max(calibrated_latest, 1 - calibrated_latest)), 4),
        "direction": "bullish" if calibrated_latest >= 0.55 else "bearish" if calibrated_latest <= 0.45 else "neutral",
        "holdout_accuracy": round(holdout_accuracy, 4),
        "holdout_balanced_accuracy": round(balanced, 4),
        "holdout_brier_score": round(float(brier_score_loss(y_test, calibrated_test)), 4),
        "historical_samples": int(len(train)),
        "training_samples": int(len(x_train)),
        "calibration_samples": int(len(x_cal)),
        "holdout_samples": int(len(x_test)),
        "validation_method": "Chronological 60% train / 20% Platt calibration / 20% holdout; one boundary sample purged at each split; no random shuffling.",
        "statistical_win_probability": None,
        "warning": "Calibrated probability estimates next-candle direction only. It is not the probability of a profitable trade; no validated trading-strategy backtest is available.",
    }


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))
