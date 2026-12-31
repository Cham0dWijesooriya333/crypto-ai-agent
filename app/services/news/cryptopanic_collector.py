from __future__ import annotations

from typing import Any

from app.config import settings
from app.services.news.base_collector import CollectorResult, failed_collector, fetch_json
from app.services.news.news_normalizer import normalize_article

API_URL = "https://cryptopanic.com/api/v1/posts/"


async def collect_cryptopanic(symbol: str) -> CollectorResult:
    if not settings.cryptopanic_enabled:
        return CollectorResult("cryptopanic", "disabled")
    if not settings.cryptopanic_api_key:
        return CollectorResult("cryptopanic", "not_configured", message="CryptoPanic API key is not configured.")
    base = symbol.split("/", 1)[0].upper()
    try:
        body = await fetch_json(API_URL, params={
            "auth_token": settings.cryptopanic_api_key,
            "currencies": base,
            "public": "true",
        }, timeout=settings.news_provider_timeout_seconds)
        rows = body.get("results", []) if isinstance(body, dict) else []
        if not isinstance(rows, list):
            raise ValueError("CryptoPanic returned no results array.")
        normalized = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            currencies = row.get("currencies") or []
            raw: dict[str, Any] = {
                "title": row.get("title"),
                "url": row.get("url"),
                "published_at": row.get("published_at"),
                "currencies": currencies,
                "metadata": {
                    "panic_score": row.get("panic_score"),
                    "votes": row.get("votes"),
                    "kind": row.get("kind"),
                },
            }
            item = normalize_article(raw, source_id="cryptopanic", source="CryptoPanic")
            if item:
                normalized.append(item.model_dump())
        return CollectorResult("cryptopanic", "ok", normalized, http_status=200)
    except Exception as exc:
        return failed_collector("cryptopanic", exc, "CryptoPanic request failed")
