from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from app.config import settings
from app.services.history_service import (
    list_prediction_outcomes,
    pending_predictions_for_outcomes,
    save_prediction_outcome,
)

# Outcomes are aligned to completed 15m candles; 5m predictions need a separate 5m price series.
HORIZON_MINUTES = {"15m": 15, "1h": 60, "4h": 240, "24h": 1440}


def record_matured_outcomes(symbol: str, candles: pd.DataFrame) -> int:
    if candles.empty or "timestamp" not in candles or "close" not in candles:
        return 0
    work = candles.sort_values("timestamp").reset_index(drop=True)
    closes_at = pd.to_datetime(work["timestamp"], utc=True) + pd.Timedelta(minutes=15)
    close_ns = closes_at.astype("int64").to_numpy()
    prices = pd.to_numeric(work["close"], errors="coerce").to_numpy(dtype=float)
    now = datetime.now(timezone.utc)
    cost_floor = 2 * (settings.prediction_fee_bps + settings.prediction_slippage_bps) / 10_000
    saved = 0
    for prediction in pending_predictions_for_outcomes(symbol):
        horizon_minutes = HORIZON_MINUTES.get(prediction["horizon"])
        payload = prediction["payload"]
        baseline = payload.get("reference_price")
        if horizon_minutes is None or not isinstance(baseline, (int, float)) or baseline <= 0:
            continue
        predicted_at = pd.to_datetime(prediction["predicted_at_utc"], utc=True, errors="coerce")
        if pd.isna(predicted_at):
            continue
        target_time = predicted_at + timedelta(minutes=horizon_minutes)
        if target_time.to_pydatetime() > now:
            continue
        target_index = int(np.searchsorted(close_ns, target_time.value, side="left"))
        if target_index >= len(prices) or not np.isfinite(prices[target_index]) or prices[target_index] <= 0:
            continue
        actual_price = float(prices[target_index])
        actual_return = actual_price / float(baseline) - 1
        actual_class = "down" if actual_return < -cost_floor else "up" if actual_return > cost_floor else "neutral"
        probabilities = payload.get("probabilities")
        predicted_class = (
            max(("down", "neutral", "up"), key=lambda name: probabilities.get(name, -1))
            if isinstance(probabilities, dict) and any(name in probabilities for name in ("down", "neutral", "up"))
            else None
        )
        save_prediction_outcome({
            "prediction_id": prediction["prediction_id"],
            "model_name": prediction["model_name"],
            "horizon": prediction["horizon"],
            "target_at_utc": closes_at.iloc[target_index].isoformat(),
            "actual_price": actual_price,
            "actual_return": actual_return,
            "outcome_label": actual_class,
            "predicted_class": predicted_class,
            "recorded_at_utc": now.isoformat(),
        })
        saved += 1
    return saved


def performance_summary(symbol: str | None = None, limit: int = 500) -> dict[str, Any]:
    outcomes = list_prediction_outcomes(symbol, limit)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in outcomes:
        groups.setdefault((row["model_name"], row["horizon"]), []).append(row)
    metrics = []
    for (model, horizon), rows in sorted(groups.items()):
        comparable = [row for row in rows if row.get("predicted_class")]
        accuracy = (
            sum(row["predicted_class"] == row["outcome_label"] for row in comparable) / len(comparable)
            if comparable else None
        )
        metrics.append({
            "model": model,
            "horizon": horizon,
            "matured_outcomes": len(rows),
            "directional_accuracy": accuracy,
            "status": "measured" if comparable else "outcomes_available_predictions_missing",
            "warning": "Metrics are based on matured recorded predictions and realized candle outcomes; they are not win rates.",
        })
    return {"symbol": symbol.upper() if symbol else None, "outcomes": outcomes, "metrics": metrics}
