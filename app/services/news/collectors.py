from __future__ import annotations

import asyncio
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import ValidationError

from app.config import settings
from app.services.asset_registry import resolve_asset_symbol
from app.services.history_service import load_news_source_statuses
from app.services.news.base_collector import CollectorResult, failed_collector
from app.services.news.binance_announcements import collect_binance_announcements
from app.services.news.coinmarketcal_collector import collect_coinmarketcal
from app.services.news.cryptopanic_collector import collect_cryptopanic
from app.services.news.gdelt_collector import collect_gdelt
from app.services.news.news_classifier import _asset_relevance, classify_articles
from app.services.news.news_deduplicator import deduplicate_articles
from app.services.news.news_normalizer import NewsArticle
from app.services.news.public_context_collectors import collect_defillama_context, collect_fear_greed
from app.services.news.rss_collector import collect_all_rss, collect_rss

_CACHE: dict[tuple[str, int, int], tuple[float, dict[str, Any]]] = {}
_CACHE_LOCK = asyncio.Lock()
_IN_FLIGHT: dict[tuple[str, int, int], asyncio.Task] = {}
_EXTENDED_WINDOW_HOURS = 168
_EXTENSION_THRESHOLD = 5

SOURCE_ACCESS_NOTES = {
    "coindesk": "Free public RSS; feed availability may vary.",
    "cointelegraph": "Free public RSS; feed availability may vary.",
    "decrypt": "Free public RSS; feed availability may vary.",
    "theblock": "Free public RSS; feed availability may vary.",
    "cryptoslate": "Free public RSS; feed availability may vary.",
    "gdelt": "Free public search API; can be temporarily rate-limited or unreachable.",
    "binance_announcements": "Free public Binance announcement page; timestamps may not be exposed.",
    "sec": "Free SEC press-release RSS; broad regulatory context is filtered for crypto relevance.",
    "federal_reserve": "Free Federal Reserve RSS; broad macro context is filtered for market relevance.",
    "alternative_me": "Free Fear & Greed index; broad-market context only.",
    "defillama": "Free public network TVL data; not a news feed.",
    "cryptopanic": "Optional aggregator; disabled by default and requires a provider key if enabled.",
    "coinmarketcal": "Optional event calendar; disabled by default and requires a provider key if enabled.",
}
SOURCE_DISPLAY_NAMES = {
    "coindesk": "CoinDesk",
    "cointelegraph": "Cointelegraph",
    "decrypt": "Decrypt",
    "theblock": "The Block",
    "cryptoslate": "CryptoSlate",
    "gdelt": "GDELT",
    "binance_announcements": "Binance announcements",
    "sec": "SEC",
    "federal_reserve": "Federal Reserve",
    "alternative_me": "Alternative.me",
    "defillama": "DefiLlama",
    "cryptopanic": "CryptoPanic",
    "coinmarketcal": "CoinMarketCal",
}

_SEC_FEED = ("sec", "SEC Press Releases", "https://www.sec.gov/news/pressreleases.rss")
_FED_FEED = ("federal_reserve", "Federal Reserve", "https://www.federalreserve.gov/feeds/press_all.xml")


async def collect_news(symbol: str, lookback_hours: int = 72, limit: int = 40) -> dict[str, Any]:
    resolved = resolve_asset_symbol(symbol)
    safe_lookback = max(1, min(int(lookback_hours), _EXTENDED_WINDOW_HOURS))
    safe_limit = max(1, min(int(limit), 40))
    key = (resolved, safe_lookback, safe_limit)
    async with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached and cached[0] > time.monotonic():
            return cached[1]
        task = _IN_FLIGHT.get(key)
        if task is None:
            task = asyncio.create_task(_collect_news_uncached(resolved, safe_lookback, safe_limit))
            _IN_FLIGHT[key] = task
    try:
        return await asyncio.shield(task)
    finally:
        if task.done():
            async with _CACHE_LOCK:
                if _IN_FLIGHT.get(key) is task:
                    _IN_FLIGHT.pop(key, None)


async def _collect_news_uncached(symbol: str, lookback_hours: int, limit: int) -> dict[str, Any]:
    tasks = [
        collect_all_rss(),
        collect_gdelt(symbol, lookback_hours),
        collect_binance_announcements(),
        collect_cryptopanic(symbol),
        collect_coinmarketcal(symbol),
        collect_rss(*_SEC_FEED, headers={"User-Agent": "PrimeEdgeCrypto/1.0"}),
        collect_rss(*_FED_FEED),
        collect_fear_greed(),
        collect_defillama_context(symbol),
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
            source_results.append(failed_collector(f"collector_{index}", result, "Source collection failed"))

    normalized: list[NewsArticle] = []
    for source_result in source_results:
        for raw in source_result.articles:
            try:
                normalized.append(NewsArticle.model_validate(raw))
            except (ValidationError, TypeError, ValueError):
                malformed_articles += 1
    now = datetime.now(timezone.utc)
    unique = deduplicate_articles(normalized)
    initial_cutoff = now - timedelta(hours=lookback_hours)
    initial_matches = sum(
        _asset_relevance(article, symbol) > 0
        and article.published_at_utc is not None
        and datetime.fromisoformat(article.published_at_utc.replace("Z", "+00:00")) >= initial_cutoff
        for article in unique
    )
    gdelt_index = next(
        (index for index, result in enumerate(source_results) if result.source == "gdelt"),
        None,
    )
    if initial_matches < _EXTENSION_THRESHOLD and gdelt_index is not None:
        gdelt_result = source_results[gdelt_index]
        if gdelt_result.status in {"ok", "no_items"}:
            extended_result = await collect_gdelt(symbol, _EXTENDED_WINDOW_HOURS)
            combined = deduplicate_articles([
                NewsArticle.model_validate(raw)
                for raw in gdelt_result.articles + extended_result.articles
            ])
            extension_succeeded = extended_result.status in {"ok", "no_items"}
            source_results[gdelt_index] = CollectorResult(
                source="gdelt",
                status=extended_result.status if extension_succeeded else gdelt_result.status,
                articles=[article.model_dump() for article in combined],
                message=extended_result.message,
                retrieved_at_utc=(
                    extended_result.retrieved_at_utc if extension_succeeded
                    else gdelt_result.retrieved_at_utc
                ),
                http_status=extended_result.http_status if extension_succeeded else gdelt_result.http_status,
                last_error=extended_result.last_error,
                query_used="; ".join(
                    value for value in (
                        gdelt_result.query_used,
                        f"extended to 168h: {extended_result.query_used}" if extended_result.query_used else None,
                    ) if value
                ),
                articles_found=(
                    (gdelt_result.articles_found or len(gdelt_result.articles))
                    + (extended_result.articles_found or len(extended_result.articles))
                ),
            )
            normalized.extend(NewsArticle.model_validate(raw) for raw in extended_result.articles)
            unique = deduplicate_articles(normalized)
    collection_cutoff = now - timedelta(hours=_EXTENDED_WINDOW_HOURS)
    candidates: list[NewsArticle] = []
    excluded_unverifiable = 0
    for article in unique:
        if article.source_id in {"coinmarketcal", "binance_announcements"}:
            candidates.append(article)
        elif article.published_at_utc:
            published = datetime.fromisoformat(article.published_at_utc.replace("Z", "+00:00"))
            if collection_cutoff <= published <= now + timedelta(minutes=5):
                candidates.append(article)
            else:
                excluded_unverifiable += 1
        else:
            excluded_unverifiable += 1

    annotated, sentiment_model = await asyncio.to_thread(classify_articles, candidates, symbol)
    relevant = [article for article in annotated if article.asset_relevance and article.asset_relevance > 0]
    market_context_articles = [
        article for article in annotated if article.relevance_scope == "market_context"
    ]
    relevant.sort(
        key=lambda item: (
            item.relevance_score or 0.0,
            item.published_at_utc or item.retrieved_at_utc,
        ),
        reverse=True,
    )
    market_context_articles.sort(
        key=lambda item: (item.published_at_utc or item.retrieved_at_utc),
        reverse=True,
    )
    primary_cutoff = now - timedelta(hours=lookback_hours)
    recent_news: list[NewsArticle] = []
    older_news: list[NewsArticle] = []
    announcements: list[NewsArticle] = []
    scheduled_events: list[NewsArticle] = []
    for article in relevant:
        if article.source_id == "coinmarketcal":
            scheduled_events.append(article)
        elif article.source_id == "binance_announcements":
            announcements.append(article)
        elif article.published_at_utc:
            published = datetime.fromisoformat(article.published_at_utc.replace("Z", "+00:00"))
            if published >= primary_cutoff:
                article.provider_metadata = {
                    **article.provider_metadata, "news_window_hours": lookback_hours,
                    "extended_window": False,
                }
                recent_news.append(article)
            else:
                article.provider_metadata = {
                    **article.provider_metadata, "news_window_hours": _EXTENDED_WINDOW_HOURS,
                    "extended_window": True,
                }
                older_news.append(article)

    use_extended = len(recent_news) < _EXTENSION_THRESHOLD
    extended_news = older_news if use_extended else []
    selected_articles = (recent_news + extended_news + announcements + scheduled_events)[:limit]
    per_source_matches = {
        source.source: sum(article.source_id == source.source for article in relevant)
        for source in source_results
    }
    per_source_context_matches = {
        source.source: sum(
            article.source_id == source.source for article in market_context_articles
        )
        for source in source_results
    }
    try:
        previous_statuses = await asyncio.to_thread(load_news_source_statuses)
    except (OSError, sqlite3.Error):
        previous_statuses = {}
    source_status = [
        _source_status(
            result,
            per_source_matches.get(result.source, 0),
            previous_statuses.get(result.source),
            per_source_context_matches.get(result.source, 0),
        )
        for result in source_results
    ]
    context = {
        result.source: result.context
        for result in source_results if result.context
    }
    payload = {
        "symbol": symbol,
        "lookback_hours": lookback_hours,
        "extended_window_hours": _EXTENDED_WINDOW_HOURS if use_extended else None,
        "retrieved_at_utc": now.isoformat(),
        "articles": [article.model_dump() for article in selected_articles],
        "market_context_articles": [
            article.model_dump() for article in market_context_articles[:limit]
        ],
        "recent_news": [article.model_dump() for article in recent_news[:limit]],
        "extended_news": [article.model_dump() for article in extended_news[:limit]],
        "announcements": [article.model_dump() for article in announcements[:limit]],
        "scheduled_events": [article.model_dump() for article in scheduled_events[:limit]],
        "source_status": source_status,
        "scan_status": _scan_status(source_status),
        "market_context": context,
        "deduplicated_count": max(0, len(normalized) - len(unique)),
        "malformed_article_count": malformed_articles,
        "excluded_old_or_undated_news_count": excluded_unverifiable,
        "sentiment_model": sentiment_model,
        "impact_prediction": {
            "status": "collecting_training_data",
            "message": "Actual article labels are accumulating; UP/DOWN/NEUTRAL probabilities appear only after mature, chronologically validated samples are available.",
            "predictions": {},
        },
    }
    async with _CACHE_LOCK:
        _CACHE[(symbol, lookback_hours, limit)] = (
            time.monotonic() + max(30, settings.news_collection_interval_seconds),
            payload,
        )
    return payload


def _source_status(
    result: CollectorResult,
    matching_articles: int,
    previous: dict[str, Any] | None,
    market_context_matches: int = 0,
) -> dict[str, Any]:
    internal_status = result.status.lower()
    if internal_status == "disabled":
        status = "DISABLED"
    elif internal_status == "not_configured":
        status = "API_KEY_REQUIRED"
    elif internal_status == "unsupported_asset":
        status = "NOT_SUPPORTED"
    elif internal_status in {"timeout", "rate_limited", "connection_error", "invalid_response", "temporarily_unavailable"}:
        status = internal_status.upper()
    elif internal_status == "error":
        status = "TEMPORARILY_UNAVAILABLE"
    elif matching_articles or market_context_matches or result.context:
        status = "SUCCESS_WITH_RESULTS"
    else:
        status = "SUCCESS_NO_MATCHES"

    current_success = status.startswith("SUCCESS_")
    previous_success = previous.get("last_successful_scan") if isinstance(previous, dict) else None
    last_success = result.retrieved_at_utc if current_success else previous_success
    published_times = [
        article.get("published_at_utc")
        for article in result.articles
        if article.get("published_at_utc")
    ]
    freshness = "unknown"
    if published_times:
        latest = max(published_times)
        try:
            age = datetime.now(timezone.utc) - datetime.fromisoformat(latest.replace("Z", "+00:00"))
            freshness = "within_72h" if age <= timedelta(hours=72) else "within_7d" if age <= timedelta(days=7) else "older"
        except ValueError:
            freshness = "unparseable"
    elif result.context:
        freshness = "context_timestamped" if result.context.get("observed_at_utc") else "context_timestamp_unavailable"
    elif result.source == "binance_announcements" and result.articles:
        freshness = "publication_time_unavailable"

    return {
        "source": result.source,
        "source_name": SOURCE_DISPLAY_NAMES.get(result.source, result.source),
        "status": status,
        "http_status": result.http_status,
        "articles_found": result.articles_found if result.articles_found is not None else len(result.articles),
        "matching_articles": matching_articles,
        "market_context_matches": market_context_matches,
        "last_successful_scan": last_success,
        "last_successful_fetch_utc": last_success,
        "last_error": result.last_error or (result.message if not current_success else None),
        "data_freshness": freshness,
        "query_used": result.query_used,
        "access_note": SOURCE_ACCESS_NOTES.get(result.source, "Provider-specific access."),
        "message": result.message,
        "retrieved_at_utc": result.retrieved_at_utc,
    }


def _scan_status(source_status: list[dict[str, Any]]) -> str:
    success = [item for item in source_status if str(item.get("status", "")).startswith("SUCCESS_")]
    failures = [
        item for item in source_status
        if item.get("status") not in {"DISABLED", "API_KEY_REQUIRED", "NOT_SUPPORTED"}
        and not str(item.get("status", "")).startswith("SUCCESS_")
    ]
    if not success:
        return "failed" if failures else "not_configured"
    if failures:
        return "partial_failure"
    if any(item.get("matching_articles", 0) for item in success):
        return "success_with_matches"
    return "success_no_matches"
