from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

import numpy as np
import pandas as pd

from app.config import settings
from app.services.history_service import (
    list_prediction_outcomes,
    pending_predictions_for_outcomes,
    save_prediction_outcome,
)

HORIZON_MINUTES = {
    "5m": 5, "15m": 15, "30m": 30, "1h": 60,
    "4h": 240, "1d": 1440, "24h": 1440,
}
CANDLE_MINUTES = {
    "1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "2h": 120, "4h": 240, "6h": 360,
    "12h": 720, "1d": 1440,
}


def record_matured_outcomes(
    symbol: str, candles: pd.DataFrame | Mapping[str, pd.DataFrame],
) -> int:
    candle_frames = {"15m": candles} if isinstance(candles, pd.DataFrame) else candles
    prepared: dict[str, tuple[pd.Series, np.ndarray, np.ndarray]] = {}
    for timeframe, frame in candle_frames.items():
        duration = CANDLE_MINUTES.get(timeframe)
        if (
            duration is None or frame is None or frame.empty
            or "timestamp" not in frame or "close" not in frame
        ):
            continue
        work = frame.sort_values("timestamp").reset_index(drop=True)
        closes_at = pd.to_datetime(work["timestamp"], utc=True) + pd.Timedelta(minutes=duration)
        close_ns = closes_at.astype("int64").to_numpy()
        prices = pd.to_numeric(work["close"], errors="coerce").to_numpy(dtype=float)
        prepared[timeframe] = (closes_at, close_ns, prices)
    if not prepared:
        return 0
    now = datetime.now(timezone.utc)
    cost_floor = 2 * (settings.prediction_fee_bps + settings.prediction_slippage_bps) / 10_000
    saved = 0
    for prediction in pending_predictions_for_outcomes(symbol):
        horizon_minutes = HORIZON_MINUTES.get(prediction["horizon"])
        payload = prediction["payload"]
        if horizon_minutes is None:
            continue
        preferred_frame = (
            str(payload.get("source_timeframe") or prediction["horizon"])
            if prediction["model_name"] == "technical" else "15m"
        )
        source_timeframe = preferred_frame if preferred_frame in prepared else None
        if source_timeframe is None and horizon_minutes >= 15:
            source_timeframe = "15m" if "15m" in prepared else None
        if source_timeframe is None:
            usable = [
                (CANDLE_MINUTES[name], name) for name in prepared
                if CANDLE_MINUTES[name] <= horizon_minutes
            ]
            source_timeframe = min(usable)[1] if usable else None
        if source_timeframe is None:
            continue
        closes_at, close_ns, prices = prepared[source_timeframe]
        baseline = payload.get("reference_price")
        if not isinstance(baseline, (int, float)) or baseline <= 0:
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
        threshold_pct = payload.get("target_threshold_pct")
        threshold = (
            float(threshold_pct) / 100
            if isinstance(threshold_pct, (int, float)) and np.isfinite(threshold_pct)
            else cost_floor
        )
        actual_class = "down" if actual_return < -threshold else "up" if actual_return > threshold else "neutral"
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
