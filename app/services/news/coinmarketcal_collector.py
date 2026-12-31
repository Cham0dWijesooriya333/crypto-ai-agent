from __future__ import annotations

from typing import Any

from app.config import settings
from app.services.news.base_collector import CollectorResult, failed_collector, fetch_json
from app.services.news.news_normalizer import normalize_article

API_URL = "https://api.coinmarketcal.com/v2/events"
KNOWN_SLUGS = {
    "ADA": "cardano", "AVAX": "avalanche", "BNB": "binance-coin",
    "BTC": "bitcoin", "DOGE": "dogecoin", "DOT": "polkadot",
    "ETH": "ethereum", "LINK": "chainlink", "SOL": "solana", "XRP": "xrp",
}


async def collect_coinmarketcal(symbol: str, max_pages: int = 3) -> CollectorResult:
    if not settings.coinmarketcal_enabled:
        return CollectorResult("coinmarketcal", "disabled")
    if not settings.coinmarketcal_api_key:
        return CollectorResult("coinmarketcal", "not_configured", message="CoinMarketCal API key is not configured.")
    base = symbol.split("/", 1)[0].upper()
    slug = KNOWN_SLUGS.get(base)
    if not slug:
        return CollectorResult(
            "coinmarketcal", "unsupported_asset",
            message=f"No verified CoinMarketCal slug is configured for {base}.",
        )
    cursor: str | None = None
    records: list[dict[str, Any]] = []
    try:
        for _ in range(max(1, max_pages)):
            params: dict[str, Any] = {"coins": slug, "limit": 100}
            if cursor:
                params["cursor"] = cursor
            body = await fetch_json(
                API_URL, params=params, headers={"x-api-key": settings.coinmarketcal_api_key},
                timeout=settings.news_provider_timeout_seconds,
            )
            if not isinstance(body, dict):
                raise ValueError("CoinMarketCal returned an unsupported response shape.")
            rows = body.get("data", [])
            if not isinstance(rows, list):
                raise ValueError("CoinMarketCal response is missing its data array.")
            records.extend(row for row in rows if isinstance(row, dict))
            meta = body.get("meta") if isinstance(body.get("meta"), dict) else {}
            cursor = meta.get("cursor")
            if not cursor:
                break

        normalized = []
        for event in records:
            coins = event.get("coins") or []
            raw = {
                "title": event.get("title"),
                "description": event.get("description"),
                "url": event.get("url"),
                "event_at": event.get("date"),
                "displayedDate": event.get("displayedDate"),
                "isEstimated": event.get("isEstimated"),
                "currencies": [
                    coin.get("symbol") for coin in coins
                    if isinstance(coin, dict) and coin.get("symbol")
                ],
                "metadata": {
                    "event_id": event.get("id"),
                    "slug": event.get("slug"),
                    "categories": event.get("categories", []),
                    "impact": event.get("impact"),
                    "date_type": event.get("dateType"),
                },
            }
            item = normalize_article(raw, source_id="coinmarketcal", source="CoinMarketCal")
            if item:
                normalized.append(item.model_dump())
        return CollectorResult("coinmarketcal", "ok", normalized, http_status=200)
    except Exception as exc:
        return failed_collector("coinmarketcal", exc, "CoinMarketCal request failed")
