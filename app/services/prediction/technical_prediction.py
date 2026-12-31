from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from app.config import settings
from app.services.indicators import TECHNICAL_MODEL_FEATURES
from app.services.prediction.supervised import train_calibrated_classifier

FEATURES = list(TECHNICAL_MODEL_FEATURES)
HORIZONS = {"5m": 1, "15m": 1, "30m": 1, "1h": 1, "4h": 1, "1d": 1}


def predict_technical_horizons(
    data: Mapping[str, pd.DataFrame] | pd.DataFrame | None,
) -> dict[str, Any]:
    if isinstance(data, pd.DataFrame):
        frames = {"15m": data}
    else:
        frames = data or {}
    predictions: dict[str, Any] = {}
    fee_slippage = 2 * (settings.prediction_fee_bps + settings.prediction_slippage_bps) / 10_000
    for horizon, steps in HORIZONS.items():
        source = frames.get(horizon)
        if source is None or source.empty:
            predictions[horizon] = {
                "available": False,
                "status": "missing_timeframe_data",
                "message": f"No completed {horizon} candles were available for this prediction.",
                "probabilities": None,
                "calibration_status": "unavailable",
                "horizon": horizon,
            }
            continue
        work = source.copy().sort_values("timestamp").reset_index(drop=True)
        if not set(FEATURES).issubset(work.columns) or "close" not in work:
            predictions[horizon] = {
                "available": False,
                "status": "missing_features",
                "message": f"Required causal features are unavailable for {horizon}.",
                "probabilities": None,
                "calibration_status": "unavailable",
                "horizon": horizon,
            }
            continue
        future_return = work["close"].shift(-steps) / work["close"] - 1
        volatility_threshold = work["atr_pct"].fillna(0).clip(lower=0) / 100 * np.sqrt(steps)
        threshold = np.maximum(fee_slippage, volatility_threshold)
        labels = pd.Series(
            np.select(
                [future_return < -threshold, future_return > threshold],
                [0, 2], default=1,
            ),
            index=work.index,
            dtype="Int64",
        )
        labels.iloc[-steps:] = pd.NA
        features = work[FEATURES].replace([np.inf, -np.inf], np.nan)
        result = train_calibrated_classifier(
            features, labels, minimum_samples=settings.prediction_min_train_samples,
            purge=steps, prediction_features=features.tail(1),
        )
        predictions[horizon] = {
            **result,
            "horizon": horizon,
            "source_timeframe": horizon,
            "target_threshold_pct": round(float(threshold.iloc[-1]) * 100, 8),
            "target_threshold_source": "max(configured round-trip fee+slippage floor, ATR-based volatility threshold)",
            "last_training_target_timestamp_utc": work.iloc[-1]["timestamp"].isoformat(),
        }
    available_horizons = [name for name, result in predictions.items() if result.get("available")]
    return {
        "available": bool(available_horizons),
        "status": "available" if available_horizons else "insufficient_training_data",
        "available_horizons": available_horizons,
        "timeframes": list(HORIZONS),
        "predictions": predictions,
        "warning": "Each forecast uses completed candles from its matching source timeframe. Three-class direction probabilities are not probabilities of profitable trades.",
    }
