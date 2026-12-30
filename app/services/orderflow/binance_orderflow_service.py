from __future__ import annotations

import asyncio
from collections import defaultdict
from datetime import datetime, timezone
import time
from typing import Any

import httpx

from app.config import settings
from app.services.orderflow.coinglass_service import collect_coinglass_metrics
from app.services.orderflow.orderflow_features import assemble_orderflow
from app.services.orderflow.binance_orderflow_stream import stream_snapshot

BINANCE_FUTURES = "https://fapi.binance.com"
_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_LOCK = asyncio.Lock()


def _binance_symbol(symbol: str) -> str:
    return symbol.replace("/", "").split(":", 1)[0].upper()


async def _get(client: httpx.AsyncClient, path: str, params: dict[str, Any]) -> Any:
    response = await client.get(f"{BINANCE_FUTURES}{path}", params=params)
    response.raise_for_status()
    return response.json()


async def collect_binance_orderflow(symbol: str, current_price: float, limit: int = 1000) -> dict[str, Any]:
    if not settings.binance_market_data_enabled:
        return {"available": False, "status": "disabled", "source": "Binance USD-M"}
    market_symbol = _binance_symbol(symbol)
    stream = stream_snapshot(symbol, current_price)
    if stream:
        requests = await _fetch_derivative_snapshots(market_symbol)
        trades = stream["trades"]
        depth = stream["orderbook"]
        open_interest_rows, premium, ratio_rows = requests
        raw_delta_bars = stream["delta_bars"]
        price_series = stream["price_series"]
        transport = "Binance USD-M /market aggTrade + /public depth WebSocket; sequence synchronized"
        source_status = stream["source_status"]
    else:
        requests = await _fetch_public_snapshots(market_symbol, limit)
        trades, depth, open_interest_rows, premium, ratio_rows = requests
        raw_delta_bars = _trade_delta_bars(trades) if isinstance(trades, list) else []
        price_series = []
        transport = "Binance USD-M public REST snapshot; WebSocket is warming up, stale, or unavailable"
        source_status = {}

    return await _assemble_binance_result(
        symbol, current_price, trades, depth, open_interest_rows, premium,
        ratio_rows, raw_delta_bars, price_series, transport, source_status,
    )


async def _fetch_public_snapshots(market_symbol: str, limit: int):
    async with httpx.AsyncClient(timeout=httpx.Timeout(15, connect=8)) as client:
        requests = await asyncio.gather(
            _get(client, "/fapi/v1/aggTrades", {"symbol": market_symbol, "limit": min(max(limit, 1), 1000)}),
            _get(client, "/fapi/v1/depth", {"symbol": market_symbol, "limit": 1000}),
            return_exceptions=True,
        )
    trades, depth = requests
    derivative = await _fetch_derivative_snapshots(market_symbol)
    return trades, depth, *derivative


async def _fetch_derivative_snapshots(market_symbol: str):
    async with httpx.AsyncClient(timeout=httpx.Timeout(15, connect=8)) as client:
        requests = await asyncio.gather(
            _get(client, "/futures/data/openInterestHist", {"symbol": market_symbol, "period": "5m", "limit": 2}),
            _get(client, "/fapi/v1/premiumIndex", {"symbol": market_symbol}),
            _get(client, "/futures/data/globalLongShortAccountRatio", {
                "symbol": market_symbol, "period": "5m", "limit": 2,
            }),
            return_exceptions=True,
        )
    return requests


async def _assemble_binance_result(
    symbol: str, current_price: float, trades: Any, depth: Any,
    open_interest_rows: Any, premium: Any, ratio_rows: Any,
    delta_bars: list[float], price_series: list[float],
    transport: str, stream_status: dict[str, Any],
) -> dict[str, Any]:
    request_values = (trades, depth, open_interest_rows, premium, ratio_rows)
    names = ("trades", "orderbook", "open_interest", "funding", "long_short_ratio")
    statuses = {
        name: "error" if isinstance(value, Exception) else "available"
        for name, value in zip(names, request_values)
    }
    trades, depth, open_interest_rows, premium, ratio_rows = [
        value if not isinstance(value, Exception) else []
        for value in request_values
    ]
    depth = depth if isinstance(depth, dict) else {}
    premium = premium if isinstance(premium, dict) else {}
    ratio: float | None = None
    current_oi: float | None = None
    previous_oi: float | None = None
    try:
        ratio = float(ratio_rows[-1]["longShortRatio"]) if ratio_rows else None
        if len(open_interest_rows) >= 2:
            previous_oi = float(open_interest_rows[-2]["sumOpenInterest"])
            current_oi = float(open_interest_rows[-1]["sumOpenInterest"])
    except (KeyError, TypeError, ValueError):
        pass
    raw = {
        "source": "Binance USD-M native flow; single-exchange, not cross-exchange aggregated",
        "source_status": {
            "trades": "available" if trades else "empty",
            "orderbook": "available" if depth.get("bids") and depth.get("asks") else "empty",
            "open_interest": "available" if current_oi is not None and previous_oi is not None else "insufficient_history",
            "funding": "available" if premium.get("lastFundingRate") is not None else "unavailable",
            "long_short_ratio": "available" if ratio is not None else "unavailable",
            "transport": transport,
        },
        "trades": trades,
        "orderbook": {
            "bids": [[float(p), float(q)] for p, q in depth.get("bids", [])],
            "asks": [[float(p), float(q)] for p, q in depth.get("asks", [])],
        },
        "open_interest": current_oi,
        "previous_open_interest": previous_oi,
        "funding_rate": _float_or_none(premium.get("lastFundingRate")),
        "long_short_ratio": ratio,
        "delta_bars": delta_bars,
        "price_series": price_series,
        "liquidations": [],
        "liquidation_source": "unavailable",
    }
    raw["source_status"].update({
        f"{name}_request": status for name, status in statuses.items()
    })
    raw["source_status"].update(stream_status)
    result = assemble_orderflow(raw, symbol, current_price)
    result["source_status"].update(raw["source_status"])
    result["binance_rest_retrieved_at_utc"] = datetime.now(timezone.utc).isoformat()
    return result


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _trade_delta_bars(trades: list[dict[str, Any]]) -> list[float]:
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for trade in trades:
        try:
            groups[int(trade["T"]) // 60_000].append(trade)
        except (KeyError, TypeError, ValueError):
            continue
    deltas = []
    for minute in sorted(groups):
        buys = 0.0
        sells = 0.0
        for trade in groups[minute]:
            quantity = _float_or_none(trade.get("q")) or 0.0
            if trade.get("m") is True:
                sells += quantity
            elif trade.get("m") is False:
                buys += quantity
        deltas.append(buys - sells)
    return deltas


async def collect_orderflow(symbol: str, current_price: float) -> dict[str, Any]:
    key = symbol.upper()
    async with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached and cached[0] > time.monotonic():
            return cached[1]
    result = await _collect_orderflow_uncached(symbol, current_price)
    async with _CACHE_LOCK:
        _CACHE[key] = (
            time.monotonic() + max(10, settings.orderflow_collection_interval_seconds),
            result,
        )
    return result


async def _collect_orderflow_uncached(symbol: str, current_price: float) -> dict[str, Any]:
    binance_result, coinglass = await asyncio.gather(
        collect_binance_orderflow(symbol, current_price),
        collect_coinglass_metrics(symbol),
        return_exceptions=True,
    )
    if isinstance(binance_result, Exception):
        result: dict[str, Any] = {
            "symbol": symbol, "available": False, "status": "binance_error",
            "source": "Binance USD-M", "error": type(binance_result).__name__,
            "source_status": {"binance": "error"},
        }
    else:
        result = binance_result
    if isinstance(coinglass, Exception):
        result["coinglass"] = {
            "enabled": settings.coinglass_enabled, "status": "error",
            "message": f"CoinGlass collection failed ({type(coinglass).__name__}).",
        }
    else:
        result["coinglass"] = coinglass
        result["coinglass_analysis"] = analyze_coinglass_payload(coinglass)
    result["available"] = bool(result.get("available"))
    return result


def analyze_coinglass_payload(payload: dict[str, Any]) -> dict[str, Any]:
    metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}

    def rows(name: str) -> list[dict[str, Any]]:
        data = metrics.get(name, {}).get("data")
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        if isinstance(data, dict):
            return [data]
        return []

    orderbook_rows = rows("orderbook_depth")
    orderbook_last = orderbook_rows[-1] if orderbook_rows else {}
    bid = _float_or_none(orderbook_last.get("aggregated_bids_usd"))
    ask = _float_or_none(orderbook_last.get("aggregated_asks_usd"))
    total_depth = (bid or 0) + (ask or 0)
    oi_rows = rows("open_interest")
    oi_delta = None
    if len(oi_rows) >= 2:
        latest_oi = _float_or_none(oi_rows[-1].get("close"))
        prior_oi = _float_or_none(oi_rows[-2].get("close"))
        if latest_oi is not None and prior_oi is not None:
            oi_delta = latest_oi - prior_oi
    liquidation_rows = rows("liquidations")
    liquidation_totals = {
        "long_usd": sum(_float_or_none(row.get("aggregated_long_liquidation_usd")) or 0 for row in liquidation_rows) if liquidation_rows else None,
        "short_usd": sum(_float_or_none(row.get("aggregated_short_liquidation_usd")) or 0 for row in liquidation_rows) if liquidation_rows else None,
    }
    if liquidation_totals["long_usd"] is not None and liquidation_totals["short_usd"] is not None:
        liquidation_totals["total_usd"] = liquidation_totals["long_usd"] + liquidation_totals["short_usd"]
    else:
        liquidation_totals["total_usd"] = None
    taker_data = metrics.get("taker_buy_sell", {}).get("data")
    if not isinstance(taker_data, dict):
        taker_data = {}
    buy = _float_or_none(taker_data.get("buy_vol_usd"))
    sell = _float_or_none(taker_data.get("sell_vol_usd"))
    return {
        "aggregated_futures_taker_delta_usd": {
            "available": buy is not None and sell is not None,
            "value": buy - sell if buy is not None and sell is not None else None,
            "unit": "USD",
            "window": "24h",
            "source": "CoinGlass multi-exchange futures taker volume",
        },
        "aggregated_orderbook_depth": {
            "available": bid is not None and ask is not None,
            "bid_depth_usd": bid,
            "ask_depth_usd": ask,
            "depth_delta_usd": bid - ask if bid is not None and ask is not None else None,
            "depth_ratio": (bid - ask) / total_depth if bid is not None and ask is not None and total_depth else None,
            "source": "CoinGlass multi-exchange futures order book",
            "warning": "Resting orders can be cancelled or moved; this is not executed flow.",
        },
        "aggregated_open_interest_delta": {
            "available": oi_delta is not None,
            "value": oi_delta,
            "source": "CoinGlass aggregated futures OI",
        },
        "aggregated_liquidations": liquidation_totals | {
            "available": bool(liquidation_rows),
            "source": "CoinGlass aggregated futures liquidations",
        },
        "spot_cvd": {"available": False, "status": "endpoint_not_requested"},
        "futures_cvd": {"available": False, "status": "time_series_not_requested"},
        "footprint": {"available": False, "status": "not_available_from_selected_endpoints"},
    }
