from __future__ import annotations

from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from app.config import settings
from app.services.prediction.historical_models import predict_from_history

HORIZON_MINUTES = {"15m": 15, "1h": 60, "4h": 240}


def orderflow_features(snapshot: dict[str, Any]) -> dict[str, float] | None:
    delta = snapshot.get("volume_delta", {})
    depth = snapshot.get("orderbook", {})
    open_interest = snapshot.get("open_interest", {})
    funding = snapshot.get("funding", {})
    inputs = {
        "volume_delta_ratio": delta.get("volume_delta_ratio"),
        "orderbook_depth_ratio": depth.get("orderbook_depth_ratio"),
        "open_interest_delta_pct": open_interest.get("open_interest_delta_pct"),
        "funding_rate": funding.get("funding_rate"),
    }
    if not all(isinstance(value, (int, float)) for value in inputs.values()):
        return None
    return {key: float(value) for key, value in inputs.items()}


def build_orderflow_training_samples(
    snapshots: list[dict[str, Any]], candles: pd.DataFrame, symbol: str,
) -> list[dict[str, Any]]:
    if candles.empty or "timestamp" not in candles or "close" not in candles:
        return []
    completed = candles.sort_values("timestamp").reset_index(drop=True)
    close_times = pd.to_datetime(completed["timestamp"], utc=True) + pd.Timedelta(minutes=15)
    close_ns = close_times.astype("int64").to_numpy()
    closes = pd.to_numeric(completed["close"], errors="coerce").to_numpy(dtype=float)
    cost_floor = 2 * (settings.prediction_fee_bps + settings.prediction_slippage_bps) / 10_000
    samples = []
    for snapshot in snapshots:
        features = orderflow_features(snapshot)
        if features is None:
            continue
        observed = pd.to_datetime(snapshot.get("observed_at_utc"), utc=True, errors="coerce")
        try:
            reference = float(snapshot.get("reference_price"))
        except (TypeError, ValueError):
            continue
        if pd.isna(observed) or not np.isfinite(reference) or reference <= 0:
            continue
        base_index = int(np.searchsorted(close_ns, observed.value, side="right") - 1)
        if base_index < 0:
            continue
        atr_pct = _finite_number(completed.iloc[base_index].get("atr_pct")) or 0.0
        for horizon, minutes in HORIZON_MINUTES.items():
            target_time = observed + pd.Timedelta(minutes=minutes)
            target_index = int(np.searchsorted(close_ns, target_time.value, side="left"))
            if target_index >= len(closes) or target_index <= base_index:
                continue
            actual_price = closes[target_index]
            if not np.isfinite(actual_price) or actual_price <= 0:
                continue
            actual_return = actual_price / reference - 1
            threshold = max(cost_floor, max(0.0, atr_pct) / 100 * np.sqrt(minutes / 15))
            label = 0 if actual_return < -threshold else 2 if actual_return > threshold else 1
            sample_id = str(snapshot.get("snapshot_id") or (
                f"{symbol.upper()}:{snapshot['observed_at_utc']}"
            ))
            samples.append({
                "model_name": "orderflow_impact",
                "symbol": symbol.upper(),
                "horizon": horizon,
                "sample_id": sample_id,
                "observed_at_utc": observed.isoformat(),
                "target_at_utc": close_times.iloc[target_index].isoformat(),
                "features": features,
                "label": label,
                "actual_return": float(actual_return),
            })
    return samples


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
        return number if np.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def predict_orderflow(symbol: str, latest_features: dict[str, float] | None = None) -> dict[str, Any]:
    return predict_from_history(
        "orderflow_impact", symbol, ("5m", "15m", "1h", "4h"), latest_features
    )
