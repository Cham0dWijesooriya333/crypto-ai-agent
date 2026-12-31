from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from app.config import settings
from app.services.asset_registry import asset_aliases, resolve_asset_symbol
from app.services.news.base_collector import CollectorResult, failed_collector, fetch_json
from app.services.news.news_normalizer import normalize_article

API_URL = "https://api.gdeltproject.org/api/v2/doc/doc"


async def collect_gdelt(symbol: str, lookback_hours: int = 24) -> CollectorResult:
    pair = resolve_asset_symbol(symbol)
    aliases = asset_aliases(pair)
    search_terms = []
    for alias in aliases:
        value = f'"{alias}"' if " " in alias or len(alias) > 4 else alias
        if value not in search_terms:
            search_terms.append(value)
    query = f"({' OR '.join(search_terms)}) AND (cryptocurrency OR crypto OR blockchain OR token)"
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=lookback_hours)
    params = {
        "query": query,
        "mode": "ArtList",
        "format": "json",
        "maxrecords": settings.news_source_max_articles_per_provider,
        "sort": "HybridRel",
        "startdatetime": start.strftime("%Y%m%d%H%M%S"),
        "enddatetime": now.strftime("%Y%m%d%H%M%S"),
    }
    try:
        body = await fetch_json(API_URL, params=params, timeout=settings.news_gdelt_timeout_seconds)
        if not isinstance(body, dict) or not isinstance(body.get("articles"), list):
            raise ValueError("GDELT returned an unsupported Article List response.")
        rows = body["articles"]
        normalized = []
        for raw in rows:
            if not isinstance(raw, dict):
                continue
            item = normalize_article({
                "title": raw.get("title"),
                "url": raw.get("url"),
                "published_at": raw.get("seendate"),
                "description": raw.get("snippet") or "",
                "metadata": {"domain": raw.get("domain"), "language": raw.get("language")},
            }, source_id="gdelt", source=str(raw.get("domain") or "GDELT"))
            if item:
                normalized.append(item.model_dump())
        return CollectorResult(
            "gdelt", "ok", normalized, http_status=200, query_used=query,
            articles_found=len(rows),
        )
    except Exception as exc:
        return failed_collector("gdelt", exc, "GDELT query failed")
