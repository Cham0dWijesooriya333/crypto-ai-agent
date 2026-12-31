from __future__ import annotations

from typing import Any

from app.services.prediction.historical_models import (
    predict_from_history, predict_many_from_history,
)
from app.services.prediction.news_impact_model import (
    NEWS_HORIZONS, latest_news_features, news_features_by_article,
)


def predict_news_impact(
    symbol: str, articles: list[dict[str, Any]], indicators: dict[str, Any],
) -> dict[str, Any]:
    features = latest_news_features(articles, indicators)
    return predict_from_history("news_impact", symbol, tuple(NEWS_HORIZONS), features)


def predict_news_impact_per_article(
    symbol: str,
    articles: list[dict[str, Any]],
    indicators: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    article_ids = [str(article.get("article_id") or index) for index, article in enumerate(articles)]
    features = news_features_by_article(articles, indicators)
    predictions = predict_many_from_history(
        "news_impact", symbol, tuple(NEWS_HORIZONS), features, article_ids,
    )
    return {
        prediction["article_id"]: prediction["predictions"]
        for prediction in predictions
    }
