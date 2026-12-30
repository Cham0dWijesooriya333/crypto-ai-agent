from __future__ import annotations

import asyncio
import time
import xml.etree.ElementTree as ET
from typing import Any

from app.config import settings
from app.services.news.base_collector import CollectorResult, fetch_text
from app.services.news.news_normalizer import normalize_article

RSS_FEEDS = (
    ("coindesk", "CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("cointelegraph", "Cointelegraph", "https://cointelegraph.com/rss"),
    ("theblock", "The Block", "https://www.theblock.co/rss.xml"),
)
_RSS_CACHE: tuple[float, list[CollectorResult]] | None = None
_RSS_LOCK = asyncio.Lock()
_RSS_IN_FLIGHT: asyncio.Task | None = None


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _child_text(element: ET.Element, *names: str) -> str:
    wanted = {name.lower() for name in names}
    for child in element.iter():
        if _local_name(child.tag) in wanted and child.text:
            return child.text.strip()
    return ""


async def collect_rss(source_id: str, source: str, url: str) -> CollectorResult:
    try:
        xml = await fetch_text(url)
        root = ET.fromstring(xml)
        articles: list[dict[str, Any]] = []
        for element in root.iter():
            if _local_name(element.tag) not in {"item", "entry"}:
                continue
            link = _child_text(element, "link")
            if not link:
                for child in element:
                    if _local_name(child.tag) == "link":
                        link = child.attrib.get("href", "")
                        break
            articles.append({
                "title": _child_text(element, "title"),
                "description": _child_text(element, "description", "summary", "content"),
                "url": link,
                "published_at": _child_text(element, "pubdate", "published", "updated", "date"),
            })
        return CollectorResult(source_id, "ok", [
            item.model_dump() for raw in articles
            if (item := normalize_article(raw, source_id=source_id, source=source))
        ])
    except (OSError, ValueError, ET.ParseError):
        return CollectorResult(source_id, "error", message="RSS feed could not be parsed.")
    except Exception as exc:
        return CollectorResult(source_id, "error", message=f"RSS fetch failed ({type(exc).__name__}).")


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
