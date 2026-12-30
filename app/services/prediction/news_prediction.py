from __future__ import annotations

from typing import Any

from app.services.prediction.historical_models import predict_from_history
from app.services.prediction.news_impact_model import NEWS_HORIZONS, latest_news_features


def predict_news_impact(
    symbol: str, articles: list[dict[str, Any]], indicators: dict[str, Any],
) -> dict[str, Any]:
    features = latest_news_features(articles, indicators)
    return predict_from_history("news_impact", symbol, tuple(NEWS_HORIZONS), features)
