from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from app.services.news.base_collector import CollectorResult, fetch_json
from app.services.news.news_normalizer import normalize_article

API_URL = "https://api.gdeltproject.org/api/v2/doc/doc"


async def collect_gdelt(symbol: str, lookback_hours: int = 24) -> CollectorResult:
    base = symbol.split("/", 1)[0].upper()
    query = f'"{base}" AND (cryptocurrency OR crypto)'
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=lookback_hours)
    params = {
        "query": query,
        "mode": "ArtList",
        "format": "json",
        "maxrecords": 50,
        "sort": "HybridRel",
        "startdatetime": start.strftime("%Y%m%d%H%M%S"),
        "enddatetime": now.strftime("%Y%m%d%H%M%S"),
    }
    try:
        body = await fetch_json(API_URL, params=params)
        rows = body.get("articles", []) if isinstance(body, dict) else []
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
        return CollectorResult("gdelt", "ok", normalized)
    except Exception as exc:
        return CollectorResult("gdelt", "error", message=f"GDELT query failed ({type(exc).__name__}).")
