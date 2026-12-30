from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import ValidationError

from app.config import settings
from app.services.news.base_collector import CollectorResult
from app.services.news.binance_announcements import collect_binance_announcements
from app.services.news.coinmarketcal_collector import collect_coinmarketcal
from app.services.news.cryptopanic_collector import collect_cryptopanic
from app.services.news.gdelt_collector import collect_gdelt
from app.services.news.news_classifier import classify_articles
from app.services.news.news_deduplicator import deduplicate_articles
from app.services.news.news_normalizer import NewsArticle
from app.services.news.rss_collector import collect_all_rss

_CACHE: dict[tuple[str, int, int], tuple[float, dict[str, Any]]] = {}
_CACHE_LOCK = asyncio.Lock()
_IN_FLIGHT: dict[tuple[str, int, int], asyncio.Task] = {}


async def collect_news(symbol: str, lookback_hours: int = 24, limit: int = 40) -> dict[str, Any]:
    safe_limit = max(1, min(int(limit), 40))
    key = (symbol.upper(), lookback_hours, safe_limit)
    async with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached and cached[0] > time.monotonic():
            return cached[1]
        task = _IN_FLIGHT.get(key)
        if task is None:
            task = asyncio.create_task(_collect_news_uncached(symbol, lookback_hours, safe_limit))
            _IN_FLIGHT[key] = task
    try:
        return await asyncio.shield(task)
    finally:
        if task.done():
            async with _CACHE_LOCK:
                if _IN_FLIGHT.get(key) is task:
                    _IN_FLIGHT.pop(key, None)


async def _collect_news_uncached(symbol: str, lookback_hours: int, limit: int) -> dict[str, Any]:
    key = (symbol.upper(), lookback_hours, limit)
    tasks = [
        collect_all_rss(),
        collect_gdelt(symbol, lookback_hours),
        collect_binance_announcements(),
        collect_cryptopanic(symbol),
        collect_coinmarketcal(symbol),
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    source_results: list[CollectorResult] = []
    malformed_articles = 0
    for index, result in enumerate(results):
        if isinstance(result, CollectorResult):
            source_results.append(result)
        elif isinstance(result, list):
            source_results.extend(item for item in result if isinstance(item, CollectorResult))
        elif isinstance(result, Exception):
            source_results.append(CollectorResult(
                f"collector_{index}", "error",
                message=f"Collector failed ({type(result).__name__}).",
            ))

    normalized: list[NewsArticle] = []
    for source_result in source_results:
        for raw in source_result.articles:
            try:
                normalized.append(NewsArticle.model_validate(raw))
            except (ValidationError, TypeError, ValueError):
                malformed_articles += 1
    unique = deduplicate_articles(normalized)
    cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
    candidate_articles = []
    excluded_unverifiable = 0
    for article in unique:
        if article.source_id in {"coinmarketcal", "binance_announcements"}:
            candidate_articles.append(article)
        elif article.published_at_utc:
            published = datetime.fromisoformat(article.published_at_utc.replace("Z", "+00:00"))
            if published >= cutoff:
                candidate_articles.append(article)
            else:
                excluded_unverifiable += 1
        else:
            excluded_unverifiable += 1
    annotated, sentiment_model = await asyncio.to_thread(classify_articles, candidate_articles, symbol)
    relevant = [article for article in annotated if article.asset_relevance and article.asset_relevance > 0]
    relevant.sort(
        key=lambda item: (item.published_at_utc or item.retrieved_at_utc),
        reverse=True,
    )
    recent_news: list[NewsArticle] = []
    announcements: list[NewsArticle] = []
    scheduled_events: list[NewsArticle] = []
    for article in relevant:
        if article.source_id == "coinmarketcal":
            scheduled_events.append(article)
        elif article.source_id == "binance_announcements":
            announcements.append(article)
        elif article.published_at_utc:
            published = datetime.fromisoformat(article.published_at_utc.replace("Z", "+00:00"))
            if published >= cutoff:
                recent_news.append(article)
    selected_articles = (recent_news + announcements + scheduled_events)[:limit]
    payload = {
        "symbol": symbol.upper(),
        "lookback_hours": lookback_hours,
        "retrieved_at_utc": max(
            (result.retrieved_at_utc for result in source_results),
            default=None,
        ),
        "articles": [article.model_dump() for article in selected_articles],
        "recent_news": [article.model_dump() for article in recent_news[:limit]],
        "announcements": [article.model_dump() for article in announcements[:limit]],
        "scheduled_events": [article.model_dump() for article in scheduled_events[:limit]],
        "source_status": [{
            "source": result.source,
            "status": result.status,
            "article_count": len(result.articles),
            "message": result.message,
            "retrieved_at_utc": result.retrieved_at_utc,
        } for result in source_results],
        "deduplicated_count": max(0, len(normalized) - len(unique)),
        "malformed_article_count": malformed_articles,
        "excluded_old_or_undated_news_count": excluded_unverifiable,
        "sentiment_model": sentiment_model,
        "impact_prediction": {
            "status": "insufficient_training_data",
            "message": "No news-price impact prediction is emitted until historical articles have matured labels and passed chronological validation.",
            "predictions": {},
        },
    }
    async with _CACHE_LOCK:
        _CACHE[key] = (time.monotonic() + max(30, settings.news_collection_interval_seconds), payload)
    return payload
