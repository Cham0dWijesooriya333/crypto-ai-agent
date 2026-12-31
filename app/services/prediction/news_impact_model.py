from __future__ import annotations

from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from app.config import settings

NEWS_HORIZONS = {"15m": 1, "1h": 4, "4h": 16, "24h": 96}
EVENT_CATEGORIES = (
    "etf_development", "regulation", "exchange_listing", "exchange_delisting",
    "hack_or_exploit", "whale_activity", "institutional_investment", "partnership",
    "token_unlock", "network_upgrade", "protocol_development",
    "macroeconomic_development", "market_liquidation", "exchange_outage", "other",
)
SOURCE_QUALITY_SCORE = {
    "official": 1.0, "established_media": 0.8, "aggregator": 0.6,
    "discovery_index": 0.4,
}


def build_news_training_samples(
    articles: list[dict[str, Any]], candles: pd.DataFrame, symbol: str,
) -> list[dict[str, Any]]:
    if candles.empty or "timestamp" not in candles or "close" not in candles:
        return []
    completed = candles.sort_values("timestamp").reset_index(drop=True).copy()
    timestamps = pd.to_datetime(completed["timestamp"], utc=True)
    close_times = timestamps + pd.Timedelta(minutes=15)
    close_ns = close_times.astype("int64").to_numpy()
    closes = pd.to_numeric(completed["close"], errors="coerce").to_numpy(dtype=float)
    samples: list[dict[str, Any]] = []
    cost_floor = 2 * (settings.prediction_fee_bps + settings.prediction_slippage_bps) / 10_000
    for article in articles:
        if article.get("source_id") in {"binance_announcements", "coinmarketcal"}:
            continue
        sentiment = article.get("sentiment_probabilities") or article.get("sentiment_distribution")
        if not isinstance(sentiment, dict) or not sentiment:
            continue
        published = pd.to_datetime(article.get("published_at_utc"), utc=True, errors="coerce")
        if pd.isna(published):
            continue
        base_idx = int(np.searchsorted(close_ns, published.value, side="right") - 1)
        if base_idx < 0:
            continue
        feature_data = _news_features(article, completed.iloc[base_idx])
        if feature_data is None:
            continue
        base_price = closes[base_idx]
        if not np.isfinite(base_price) or base_price <= 0:
            continue
        atr_pct = _number(completed.iloc[base_idx].get("atr_pct")) or 0.0
        for horizon, steps in NEWS_HORIZONS.items():
            target_time = published + timedelta(minutes=15 * steps)
            target_idx = int(np.searchsorted(close_ns, target_time.value, side="left"))
            if target_idx >= len(closes) or target_idx <= base_idx:
                continue
            future_price = closes[target_idx]
            if not np.isfinite(future_price) or future_price <= 0:
                continue
            actual_return = future_price / base_price - 1
            threshold = max(cost_floor, max(0.0, atr_pct) / 100 * np.sqrt(steps))
            label = 0 if actual_return < -threshold else 2 if actual_return > threshold else 1
            samples.append({
                "model_name": "news_impact",
                "symbol": symbol.upper(),
                "horizon": horizon,
                "sample_id": str(article.get("article_id")),
                "observed_at_utc": published.isoformat(),
                "target_at_utc": close_times.iloc[target_idx].isoformat(),
                "features": feature_data,
                "label": label,
                "actual_return": float(actual_return),
            })
    return samples


def latest_news_features(articles: list[dict[str, Any]], indicators: dict[str, Any]) -> dict[str, float] | None:
    return next(
        (features for features in news_features_by_article(articles, indicators) if features),
        None,
    )


def news_features_by_article(
    articles: list[dict[str, Any]], indicators: dict[str, Any],
) -> list[dict[str, float] | None]:
    return [
        _news_features(article, indicators)
        if article.get("sentiment_probabilities") or article.get("sentiment_distribution")
        else None
        for article in articles
    ]


def _news_features(article: dict[str, Any], indicators: Any) -> dict[str, float] | None:
    sentiment = article.get("sentiment_probabilities") or article.get("sentiment_distribution")
    if not isinstance(sentiment, dict):
        return None
    features = {
        "sentiment_positive": _number(sentiment.get("positive")) or 0.0,
        "sentiment_negative": _number(sentiment.get("negative")) or 0.0,
        "sentiment_neutral": _number(sentiment.get("neutral")) or 0.0,
        "sentiment_finbert": float(article.get("sentiment_method") == settings.news_model_name),
        "sentiment_vader": float(article.get("sentiment_method") == "VADER lexicon"),
        "asset_relevance": _number(article.get("asset_relevance")) or 0.0,
        "source_quality": SOURCE_QUALITY_SCORE.get(str(article.get("source_quality")), 0.0),
        "news_novelty": 1.0 if article.get("novelty") == "new_in_current_collection" else 0.0,
    }
    category = str(article.get("event_category", "other"))
    features.update({f"event_{name}": float(category == name) for name in EVENT_CATEGORIES})
    for indicator in ("rsi_14", "atr_pct", "volatility_20_pct", "volume_ratio_20", "return_1", "return_3"):
        value = indicators.get(indicator) if isinstance(indicators, dict) else getattr(indicators, indicator, None)
        numeric = _number(value)
        features[f"technical_{indicator}"] = numeric if numeric is not None else float("nan")
    if any(not np.isfinite(value) for value in features.values()):
        return None
    if sum(features[key] for key in ("sentiment_positive", "sentiment_negative", "sentiment_neutral")) <= 0:
        return None
    return features


def _number(value: Any) -> float | None:
    try:
        number = float(value)
        return number if np.isfinite(number) else None
    except (TypeError, ValueError):
        return None
