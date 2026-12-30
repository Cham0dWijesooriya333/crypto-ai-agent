from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from app.config import settings
from app.services.news.base_collector import fetch_json

BASE_URL = "https://open-api-v4.coinglass.com"
_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_LOCK = asyncio.Lock()


async def _endpoint(name: str, path: str, params: dict[str, Any]) -> dict[str, Any]:
    try:
        body = await fetch_json(f"{BASE_URL}{path}", params=params, headers={"CG-API-KEY": settings.coinglass_api_key})
        if not isinstance(body, dict) or str(body.get("code")) != "0":
            message = body.get("msg") if isinstance(body, dict) else "Unsupported response."
            return {"status": "provider_error", "message": str(message or "CoinGlass did not return code 0."), "data": None}
        return {"status": "available", "data": body.get("data"), "endpoint": path, "name": name}
    except httpx.HTTPStatusError as exc:
        status = "plan_or_permission_denied" if exc.response.status_code in {401, 403} else f"http_{exc.response.status_code}"
        return {"status": status, "message": "CoinGlass endpoint is unavailable for this API key or plan.", "endpoint": path}
    except (httpx.TimeoutException, httpx.NetworkError, ValueError) as exc:
        return {"status": "error", "message": f"CoinGlass request failed ({type(exc).__name__}).", "endpoint": path}


async def collect_coinglass_metrics(symbol: str) -> dict[str, Any]:
    if not settings.coinglass_enabled:
        return {"enabled": False, "status": "disabled", "source": "CoinGlass"}
    if not settings.coinglass_api_key:
        return {"enabled": True, "status": "not_configured", "source": "CoinGlass"}
    base = symbol.split("/", 1)[0].upper()
    async with _CACHE_LOCK:
        cached = _CACHE.get(base)
        if cached and cached[0] > time.monotonic():
            return cached[1]

    end = datetime.now(timezone.utc)
    start = end - timedelta(hours=24)
    window = {"start_time": int(start.timestamp() * 1000), "end_time": int(end.timestamp() * 1000)}
    requests = await asyncio.gather(
        _endpoint("taker_buy_sell", "/api/futures/taker-buy-sell-volume/exchange-list", {
            "symbol": base, "range": "24h",
        }),
        _endpoint("orderbook_depth", "/api/futures/orderbook/aggregated-ask-bids-history", {
            "symbol": base, "interval": "4h", "range": 1,
        }),
        _endpoint("open_interest", "/api/futures/open-interest/aggregated-history", {
            "symbol": base, "interval": "4h", **window,
        }),
        _endpoint("liquidations", "/api/futures/liquidation/aggregated-history", {
            "symbol": base, "interval": "4h", **window,
        }),
    )
    metrics = {
        "enabled": True,
        "status": "available" if any(item["status"] == "available" for item in requests) else "unavailable",
        "source": "CoinGlass aggregated multi-exchange API; endpoint permissions vary by account plan.",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": {item.get("name", f"endpoint_{index}"): item for index, item in enumerate(requests)},
    }
    async with _CACHE_LOCK:
        _CACHE[base] = (time.monotonic() + max(30, settings.orderflow_collection_interval_seconds), metrics)
    return metrics
