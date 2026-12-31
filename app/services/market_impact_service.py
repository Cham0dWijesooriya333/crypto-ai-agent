from __future__ import annotations

import asyncio
import copy
import logging
import time
from datetime import datetime, timezone
from typing import Any

from app.config import settings
from app.services.indicators import add_indicators, latest_indicator_values
from app.services.market_data_service import completed_candles, get_candles, get_ticker
from app.services.news import collect_news
from app.services.history_service import (
    save_news_collection, save_orderflow_snapshot, save_prediction_samples,
)
from app.services.orderflow.binance_orderflow_service import collect_orderflow
from app.services.prediction.news_impact_model import build_news_training_samples
from app.services.prediction.news_prediction import (
    predict_news_impact, predict_news_impact_per_article,
)
from app.services.prediction.orderflow_prediction import orderflow_features, predict_orderflow
from app.services.prediction.technical_prediction import predict_technical_horizons
from app.schemas import MarketImpactResponse

logger = logging.getLogger("crypto-ai-agent.market-impact")
_CACHE: dict[tuple[str, int, int], tuple[float, dict[str, Any]]] = {}
_IN_FLIGHT: dict[tuple[str, int, int], asyncio.Task] = {}
_CACHE_LOCK = asyncio.Lock()


async def get_market_impact(
    symbol: str, lookback_hours: int = 72, limit: int = 40,
) -> dict[str, Any]:
    key = (symbol.upper(), lookback_hours, limit)
    async with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached and cached[0] > time.monotonic():
            return copy.deepcopy(cached[1])
        task = _IN_FLIGHT.get(key)
        if task is None:
            task = asyncio.create_task(
                _collect_market_impact(symbol, lookback_hours, limit),
            )
            _IN_FLIGHT[key] = task
    try:
        result = await asyncio.shield(task)
    finally:
        if task.done():
            async with _CACHE_LOCK:
                if _IN_FLIGHT.get(key) is task:
                    _IN_FLIGHT.pop(key, None)
    async with _CACHE_LOCK:
        _CACHE[key] = (
            time.monotonic() + max(30, settings.news_collection_interval_seconds),
            result,
        )
    return copy.deepcopy(result)


async def _collect_market_impact(
    symbol: str, lookback_hours: int, limit: int,
) -> dict[str, Any]:
    collection = await collect_news(symbol, lookback_hours, limit)
    warnings: list[str] = []
    try:
        await asyncio.to_thread(save_news_collection, collection)
    except Exception as exc:
        logger.exception("Could not persist market-impact news for %s", symbol)
        warnings.append(f"News history persistence failed ({type(exc).__name__}).")

    article_rows = collection.get("articles", [])
    indicators: dict[str, Any] = {}
    market_price: float | None = None
    technical_prediction: dict[str, Any] = {
        "available": False,
        "status": "market_data_unavailable",
        "predictions": {},
    }
    overall_prediction: dict[str, Any] = {
        "available": False,
        "status": "market_data_unavailable",
        "predictions": {},
    }
    per_article_predictions: dict[str, dict[str, Any]] = {}
    try:
        candles = await get_candles(symbol, "15m", settings.default_candle_limit)
        candles = completed_candles(candles, "15m")
        if len(candles) < 220:
            raise ValueError(
                f"Only {len(candles)} completed candles are available; 220 are required for indicators.",
            )
        enriched = await asyncio.to_thread(add_indicators, candles)
        indicators = latest_indicator_values(enriched)
        market_price = float(enriched.iloc[-1]["close"])
        technical_prediction = await asyncio.to_thread(
            predict_technical_horizons, {"15m": enriched},
        )
        samples = await asyncio.to_thread(
            build_news_training_samples, article_rows, enriched, symbol,
        )
        if samples:
            await asyncio.to_thread(save_prediction_samples, samples)
        collection["training_samples_added"] = len(samples)
        overall_prediction = await asyncio.to_thread(
            predict_news_impact, symbol, article_rows, indicators,
        )
        per_article_predictions = await asyncio.to_thread(
            predict_news_impact_per_article, symbol, article_rows, indicators,
        )
    except Exception as exc:
        logger.exception("Market-impact ML preparation failed for %s", symbol)
        warnings.append(f"Market-impact ML unavailable ({type(exc).__name__}).")
        collection["ml_error"] = warnings[-1]

    orderflow = await _collect_orderflow(symbol, market_price, warnings)
    articles = [
        _article_payload(symbol, article, per_article_predictions.get(
            str(article.get("article_id")), {},
        ))
        for article in article_rows
    ]
    summary = _summary(articles, collection)
    response = {
        "status": collection.get("scan_status", "partial"),
        "symbol": symbol,
        "retrieved_at_utc": collection.get(
            "retrieved_at_utc", datetime.now(timezone.utc).isoformat(),
        ),
        "refresh_interval_seconds": max(30, settings.news_collection_interval_seconds),
        "scan_status": collection.get("scan_status", "partial"),
        "summary": summary,
        "articles": articles,
        "source_status": collection.get("source_status", []),
        "sentiment_model": collection.get("sentiment_model", {}),
        "overall_prediction": overall_prediction,
        "technical_prediction": technical_prediction,
        "orderflow": orderflow,
        "data_warnings": warnings,
        "market_context": collection.get("market_context", {}),
        "deduplicated_count": collection.get("deduplicated_count", 0),
        "training_samples_added": collection.get("training_samples_added", 0),
    }
    return MarketImpactResponse.model_validate(response).model_dump(mode="json")


async def _collect_orderflow(
    symbol: str, candle_price: float | None, warnings: list[str],
) -> dict[str, Any]:
    try:
        price = candle_price
        try:
            ticker = await get_ticker(symbol)
            ticker_price = ticker.get("last")
            if isinstance(ticker_price, (int, float)):
                price = float(ticker_price)
        except Exception as exc:
            logger.warning(
                "Ticker unavailable for market-impact order-flow reference for %s (%s).",
                symbol, type(exc).__name__,
            )
            warnings.append(
                "Ticker unavailable for order-flow reference; the latest completed candle price was used."
            )
        if price is None:
            return {"available": False, "status": "market_price_unavailable"}
        snapshot = await collect_orderflow(symbol, float(price))
        try:
            await asyncio.to_thread(save_orderflow_snapshot, snapshot)
        except Exception as exc:
            logger.exception("Could not persist market-impact order flow for %s", symbol)
            warnings.append(f"Order-flow history persistence failed ({type(exc).__name__}).")
        flow_model = await asyncio.to_thread(
            predict_orderflow, symbol, orderflow_features(snapshot),
        )
        return {
            "available": bool(snapshot.get("available")),
            "status": snapshot.get("status", "unavailable"),
            "observed_at_utc": snapshot.get("observed_at_utc"),
            "source": snapshot.get("source"),
            "source_status": snapshot.get("source_status", {}),
            "volume_delta": snapshot.get("volume_delta", {}),
            "orderbook": snapshot.get("orderbook", {}),
            "open_interest": snapshot.get("open_interest", {}),
            "funding": snapshot.get("funding", {}),
            "ml_prediction": flow_model,
        }
    except Exception as exc:
        logger.exception("Order-flow intelligence unavailable for %s", symbol)
        warnings.append(f"Order-flow data unavailable ({type(exc).__name__}).")
        return {
            "available": False,
            "status": "temporarily_unavailable",
            "source": "Binance public market data",
        }


def _article_payload(
    symbol: str, article: dict[str, Any], predictions: dict[str, Any],
) -> dict[str, Any]:
    by_horizon: dict[str, Any] = {}
    direction_by_horizon: dict[str, str] = {}
    statuses: list[str] = []
    for horizon, result in predictions.items():
        probabilities = result.get("probabilities")
        available = bool(
            result.get("available")
            and isinstance(probabilities, dict)
            and all(name in probabilities for name in ("down", "neutral", "up"))
        )
        by_horizon[horizon] = {
            "available": available,
            "status": result.get("status", "unavailable"),
            "probabilities": probabilities if available else None,
            "direction": result.get("direction") if available else None,
            "model": result.get("model"),
            "calibration_status": result.get("calibration_status", "unavailable"),
            "historical_samples": result.get("historical_samples", 0),
            "holdout_samples": result.get("holdout_samples"),
            "message": result.get("message"),
        }
        direction_by_horizon[horizon] = (
            result.get("direction") if available else "unavailable"
        )
        statuses.append(
            result.get("calibration_status", "unavailable") if available
            else result.get("status", "unavailable")
        )
    confidence_status = (
        "calibrated" if statuses and all(status == "platt_multinomial" for status in statuses)
        else "collecting_training_data" if "collecting_training_data" in statuses
        else "unavailable"
    )
    sentiment = article.get("sentiment", "unknown")
    category = article.get("event_category", "other")
    relevance = article.get("asset_relevance")
    explanation = (
        f"Headline tone: {sentiment}; category: {category.replace('_', ' ')}; "
        f"asset relevance: {relevance if relevance is not None else 'unknown'}. "
        "The historical model uses headline, source and technical features; this is an association, not proof of causation."
    )
    return {
        "symbol": symbol,
        "article_id": article["article_id"],
        "headline": article["title"],
        "description": article.get("description", ""),
        "source": article.get("source", "Unknown"),
        "source_id": article.get("source_id", "unknown"),
        "original_url": article["url"],
        "published_at_utc": article.get("published_at_utc"),
        "retrieved_at_utc": article.get("retrieved_at_utc", ""),
        "category": category,
        "sentiment": sentiment,
        "sentiment_method": article.get("sentiment_method", "unavailable"),
        "sentiment_score": article.get("sentiment_score"),
        "asset_relevance": relevance,
        "freshness": article.get("freshness", "unknown"),
        "impact": article.get("impact", "unknown"),
        "source_quality": article.get("source_quality", "unrated"),
        "impact_prediction": by_horizon,
        "prediction_horizons": direction_by_horizon,
        "confidence_status": confidence_status,
        "explanation": explanation,
    }


def _summary(articles: list[dict[str, Any]], collection: dict[str, Any]) -> dict[str, Any]:
    counts = {
        sentiment: sum(article["sentiment"] == sentiment for article in articles)
        for sentiment in ("positive", "negative", "neutral")
    }
    classified = sum(counts.values())
    sentiment_percentages = None
    if classified:
        sentiment_percentages = {
            name: round(count / classified * 100, 1)
            for name, count in counts.items()
        }
        last_classified = next(
            name for name in reversed(tuple(counts)) if counts[name]
        )
        sentiment_percentages[last_classified] = round(
            100 - sum(
                percentage for name, percentage in sentiment_percentages.items()
                if name != last_classified
            ),
            1,
        )
    return {
        "total_relevant_articles": len(articles),
        **counts,
        "high_impact_events": sum(article["impact"] == "high" for article in articles),
        "deduplicated_articles": collection.get("deduplicated_count", 0),
        "sentiment_percentages": sentiment_percentages,
        "latest_update_utc": collection.get("retrieved_at_utc"),
    }
