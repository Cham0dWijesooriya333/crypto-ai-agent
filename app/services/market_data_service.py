from __future__ import annotations
import asyncio
import time
from typing import Any, Callable

from app.services.binance_service import fetch_ohlcv, fetch_ticker

_CACHE: dict[tuple[Any, ...], tuple[float, Any]] = {}
_IN_FLIGHT: dict[tuple[Any, ...], asyncio.Task] = {}
_CACHE_LOCK = asyncio.Lock()


async def _cached_call(key: tuple[Any, ...], ttl_seconds: int, function: Callable, *args):
    async with _CACHE_LOCK:
        now = time.monotonic()
        cached = _CACHE.get(key)
        if cached and cached[0] > now:
            return cached[1].copy() if hasattr(cached[1], "copy") else dict(cached[1])
        task = _IN_FLIGHT.get(key)
        if task is None:
            task = asyncio.create_task(asyncio.to_thread(function, *args))
            _IN_FLIGHT[key] = task

    try:
        value = await asyncio.shield(task)
    finally:
        if task.done():
            async with _CACHE_LOCK:
                if _IN_FLIGHT.get(key) is task:
                    if not task.cancelled() and task.exception() is None:
                        _CACHE[key] = (time.monotonic() + ttl_seconds, task.result())
                    _IN_FLIGHT.pop(key, None)
    return value.copy() if hasattr(value, "copy") else dict(value)


async def get_candles(symbol: str, timeframe: str, limit: int):
    return await _cached_call(
        ("candles", symbol, timeframe, limit), 15, fetch_ohlcv, symbol, timeframe, limit
    )


async def get_ticker(symbol: str):
    return await _cached_call(("ticker", symbol), 5, fetch_ticker, symbol)


def serialize_candles(frame, max_items: int = 180) -> list[dict]:
    rows = frame.tail(max_items)
    result = []
    for row in rows.itertuples(index=False):
        result.append({
            "time": row.timestamp.isoformat(),
            "open": round(float(row.open), 10),
            "high": round(float(row.high), 10),
            "low": round(float(row.low), 10),
            "close": round(float(row.close), 10),
            "volume": round(float(row.volume), 6),
        })
    return result
