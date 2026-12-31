from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import Any

import feedparser

from app.config import settings
from app.services.news.base_collector import CollectorResult, failed_collector, fetch_text
from app.services.news.news_normalizer import normalize_article

RSS_FEEDS = (
    ("coindesk", "CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("cointelegraph", "Cointelegraph", "https://cointelegraph.com/rss"),
    ("decrypt", "Decrypt", "https://decrypt.co/feed"),
    ("theblock", "The Block", "https://www.theblock.co/rss.xml"),
    ("cryptoslate", "CryptoSlate", "https://cryptoslate.com/feed/"),
)
_RSS_CACHE: tuple[float, list[CollectorResult]] | None = None
_RSS_LOCK = asyncio.Lock()
_RSS_IN_FLIGHT: asyncio.Task | None = None


def _entry_value(entry: Any, *keys: str) -> str:
    for key in keys:
        value = entry.get(key) if hasattr(entry, "get") else None
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _entry_url(entry: Any) -> str:
    link = _entry_value(entry, "link")
    if link:
        return link
    links = entry.get("links", []) if hasattr(entry, "get") else []
    for item in links:
        if isinstance(item, dict) and item.get("href"):
            return str(item["href"])
    return ""


def _entry_published_at(entry: Any) -> str | None:
    for key in ("published_parsed", "updated_parsed", "created_parsed"):
        parsed = entry.get(key) if hasattr(entry, "get") else None
        if parsed:
            try:
                return datetime(*parsed[:6], tzinfo=timezone.utc).isoformat()
            except (TypeError, ValueError, OverflowError):
                continue
    return _entry_value(entry, "published", "updated", "created") or None


def _entry_description(entry: Any) -> str:
    description = _entry_value(entry, "summary", "description")
    if description:
        return description
    content = entry.get("content", []) if hasattr(entry, "get") else []
    for item in content:
        if isinstance(item, dict) and isinstance(item.get("value"), str):
            return item["value"]
    return ""


async def collect_rss(
    source_id: str,
    source: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
) -> CollectorResult:
    try:
        body = await fetch_text(
            url, headers=headers, timeout=settings.news_provider_timeout_seconds,
        )
        parsed = await asyncio.to_thread(feedparser.parse, body)
        entries = parsed.entries or []
        if parsed.bozo and not entries:
            raise ValueError("Feed response was not valid RSS or Atom.")

        articles = []
        for entry in entries[:settings.news_source_max_articles_per_provider]:
            raw = {
                "title": _entry_value(entry, "title"),
                "description": _entry_description(entry),
                "url": _entry_url(entry),
                "published_at": _entry_published_at(entry),
            }
            article = normalize_article(raw, source_id=source_id, source=source)
            if article:
                articles.append(article.model_dump())

        if entries and not articles:
            return CollectorResult(
                source_id,
                "invalid_response",
                message="Feed entries were returned but none had a usable title and article URL.",
                http_status=200,
                articles_found=len(entries),
            )
        return CollectorResult(
            source_id,
            "ok" if articles else "no_items",
            articles,
            message="Feed parsed with recoverable warnings." if parsed.bozo else None,
            http_status=200,
            articles_found=len(entries),
        )
    except Exception as exc:
        return failed_collector(source_id, exc, "RSS feed could not be fetched or parsed")


async def collect_all_rss() -> list[CollectorResult]:
    global _RSS_CACHE, _RSS_IN_FLIGHT
    async with _RSS_LOCK:
        if _RSS_CACHE and _RSS_CACHE[0] > time.monotonic():
            return _RSS_CACHE[1]
        if _RSS_IN_FLIGHT is None:
            _RSS_IN_FLIGHT = asyncio.create_task(_fetch_all_rss())
        task = _RSS_IN_FLIGHT
    try:
        result = await task
        async with _RSS_LOCK:
            _RSS_CACHE = (
                time.monotonic() + max(60, settings.news_collection_interval_seconds),
                result,
            )
        return result
    finally:
        if task.done():
            async with _RSS_LOCK:
                if _RSS_IN_FLIGHT is task:
                    _RSS_IN_FLIGHT = None


async def _fetch_all_rss() -> list[CollectorResult]:
    return await asyncio.gather(*(
        collect_rss(source_id, source, url)
        for source_id, source, url in RSS_FEEDS
    ))
