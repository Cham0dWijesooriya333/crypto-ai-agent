from __future__ import annotations

from typing import Any

from app.services.prediction.historical_models import predict_from_history


def predict_announcement_impact(symbol: str, latest_features: dict[str, float] | None = None) -> dict[str, Any]:
    return predict_from_history(
        "announcement_impact", symbol, ("15m", "1h", "4h", "24h"), latest_features
    )
