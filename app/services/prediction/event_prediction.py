from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.services.prediction.historical_models import predict_from_history


def event_features(events: list[dict[str, Any]]) -> dict[str, float] | None:
    if not events:
        return None
    category_features: dict[str, float] = {}
    categories = {
        "release", "regulation", "fork_swap", "token_unlock", "listing",
        "governance", "product_release", "mainnet",
    }
    valid_events = []
    now = datetime.now(timezone.utc)
    for event in events:
        event_at = event.get("event_at_utc")
        if not event_at or event.get("event_date_estimated") is True:
            continue
        try:
            parsed = datetime.fromisoformat(str(event_at).replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        hours_until = (parsed.astimezone(timezone.utc) - now).total_seconds() / 3600
        if hours_until < 0:
            continue
        metadata = event.get("provider_metadata") if isinstance(event.get("provider_metadata"), dict) else {}
        raw_categories = metadata.get("categories") or []
        key = "_".join(str(raw_categories[0]).lower().replace("/", " ").split()) if raw_categories else "other"
        category_features[f"category_{key}"] = 1.0
        category_features["date_estimated"] = float(bool(event.get("event_date_estimated")))
        category_features["hours_until_event"] = max(0.0, hours_until)
        category_features["asset_relevance"] = float(event.get("asset_relevance") or 0)
        valid_events.append(event)
    if not valid_events:
        return None
    for category in categories:
        category_features.setdefault(f"category_{category}", 0.0)
    return category_features


def predict_event_sensitivity(symbol: str, latest_features: dict[str, float] | None = None) -> dict[str, Any]:
    result = predict_from_history(
        "event_sensitivity", symbol, ("4h", "24h"), latest_features
    )
    result["interpretation"] = "Potential volatility sensitivity only; this does not predict return direction."
    return result
