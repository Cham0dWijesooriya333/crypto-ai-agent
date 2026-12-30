from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.config import settings
from app.services.prediction.supervised import train_calibrated_classifier

FEATURES = [
    "rsi_14", "return_1", "return_3", "volume_change", "macd_histogram",
    "ema_9", "ema_20", "ema_21", "ema_50", "ema_200", "atr_pct",
    "adx_14", "momentum_10_pct", "volatility_20_pct", "volume_ratio_20",
]
HORIZONS = {"15m": 1, "1h": 4, "4h": 16}


def predict_technical_horizons(data: pd.DataFrame | None) -> dict[str, Any]:
    if data is None or data.empty:
        return {"available": False, "status": "missing_15m_data", "predictions": {}}
    work = data.copy().sort_values("timestamp").reset_index(drop=True)
    if not set(FEATURES).issubset(work.columns) or "close" not in work:
        return {"available": False, "status": "missing_features", "predictions": {}}
    predictions: dict[str, Any] = {}
    fee_slippage = 2 * (settings.prediction_fee_bps + settings.prediction_slippage_bps) / 10_000
    for horizon, steps in HORIZONS.items():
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
            "target_threshold_source": "max(configured round-trip fee+slippage floor, ATR-based volatility threshold)",
            "last_training_timestamp_utc": work.iloc[-1]["timestamp"].isoformat(),
        }
    return {
        "available": any(item.get("available") for item in predictions.values()),
        "status": "available" if any(item.get("available") for item in predictions.values()) else "insufficient_training_data",
        "timeframe": "15m",
        "predictions": predictions,
        "warning": "Three-class direction probabilities are not probabilities of profitable trades.",
    }
