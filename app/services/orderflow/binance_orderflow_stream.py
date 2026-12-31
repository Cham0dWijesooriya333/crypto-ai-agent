from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict, deque
from typing import Any

import httpx

from app.config import settings

logger = logging.getLogger("crypto-ai-agent.binance-orderflow-stream")
FUTURES_WS = "wss://fstream.binance.com"
FUTURES_REST = "https://fapi.binance.com"
_STATES: dict[str, dict[str, Any]] = {}
_TASKS: list[asyncio.Task] = []


def _market_symbol(symbol: str) -> str:
    return symbol.replace("/", "").split(":", 1)[0].lower()


def _state(symbol: str) -> dict[str, Any]:
    return _STATES.setdefault(symbol.upper(), {
        "trades": deque(maxlen=1500),
        "bids": {},
        "asks": {},
        "last_update_id": None,
        "trade_updated_at": None,
        "depth_updated_at": None,
        "trade_status": "connecting",
        "depth_status": "connecting",
    })


async def _trade_stream(symbol: str) -> None:
    try:
        import websockets
    except ImportError:
        _state(symbol)["trade_status"] = "websockets_dependency_missing"
        return
    state = _state(symbol)
    uri = f"{FUTURES_WS}/market/ws/{_market_symbol(symbol)}@aggTrade"
    delay = 1
    while True:
        try:
            async with websockets.connect(uri, ping_interval=20, close_timeout=5) as websocket:
                state["trade_status"] = "connected"
                delay = 1
                async for message in websocket:
                    payload = json.loads(message)
                    trade = payload.get("data", payload)
                    if not isinstance(trade, dict) or trade.get("q") is None or trade.get("m") is None:
                        continue
                    state["trades"].append(trade)
                    state["trade_updated_at"] = time.time()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            state["trade_status"] = f"reconnecting:{type(exc).__name__}"
            logger.warning("Binance aggTrade stream for %s disconnected (%s).", symbol, type(exc).__name__)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)


async def _depth_receiver(websocket: Any, queue: asyncio.Queue) -> None:
    try:
        async for message in websocket:
            payload = json.loads(message)
            event = payload.get("data", payload)
            if isinstance(event, dict) and event.get("u") is not None:
                await queue.put(event)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        await queue.put(exc)
    else:
        await queue.put(ConnectionError("Binance depth WebSocket closed."))


def _apply_book_side(book: dict[str, float], updates: list[list[str]]) -> None:
    for price_text, quantity_text in updates:
        price = float(price_text)
        quantity = float(quantity_text)
        if quantity == 0:
            book.pop(price, None)
        else:
            book[price] = quantity


async def _fetch_depth_snapshot(symbol: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=httpx.Timeout(10, connect=5)) as client:
        response = await client.get(
            f"{FUTURES_REST}/fapi/v1/depth",
            params={"symbol": _market_symbol(symbol).upper(), "limit": 1000},
        )
        response.raise_for_status()
        body = response.json()
    if not isinstance(body, dict) or "lastUpdateId" not in body:
        raise ValueError("Binance depth snapshot response was invalid.")
    return body


async def _depth_stream(symbol: str) -> None:
    try:
        import websockets
    except ImportError:
        _state(symbol)["depth_status"] = "websockets_dependency_missing"
        return
    state = _state(symbol)
    uri = f"{FUTURES_WS}/public/ws/{_market_symbol(symbol)}@depth@100ms"
    delay = 1
    while True:
        receiver: asyncio.Task | None = None
        try:
            async with websockets.connect(uri, ping_interval=20, close_timeout=5) as websocket:
                queue: asyncio.Queue = asyncio.Queue(maxsize=4000)
                receiver = asyncio.create_task(_depth_receiver(websocket, queue))
                snapshot = await _fetch_depth_snapshot(symbol)
                bids = {float(price): float(size) for price, size in snapshot.get("bids", [])}
                asks = {float(price): float(size) for price, size in snapshot.get("asks", [])}
                last_update_id = int(snapshot["lastUpdateId"])
                synchronized = False
                while True:
                    event = await queue.get()
                    if isinstance(event, Exception):
                        raise event
                    first_id = int(event.get("U", event.get("u")))
                    final_id = int(event["u"])
                    if final_id <= last_update_id:
                        continue
                    if not synchronized:
                        if first_id > last_update_id + 1:
                            raise ValueError("Initial Binance depth event skipped the snapshot sequence.")
                        if final_id < last_update_id + 1:
                            continue
                        synchronized = True
                    elif event.get("pu") is not None and int(event["pu"]) != last_update_id:
                        raise ValueError("Binance depth update sequence gap detected.")
                    _apply_book_side(bids, event.get("b", []))
                    _apply_book_side(asks, event.get("a", []))
                    last_update_id = final_id
                    state.update({
                        "bids": bids,
                        "asks": asks,
                        "last_update_id": last_update_id,
                        "depth_updated_at": time.time(),
                        "depth_status": "synchronized",
                    })
                    delay = 1
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            state["depth_status"] = f"resynchronizing:{type(exc).__name__}"
            logger.warning("Binance depth stream for %s resynchronizing (%s).", symbol, type(exc).__name__)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)
        finally:
            if receiver:
                if not receiver.done():
                    receiver.cancel()
                await asyncio.gather(receiver, return_exceptions=True)


def start_binance_streams(symbols: list[str]) -> None:
    if not settings.binance_market_data_enabled:
        return
    for symbol in symbols:
        normalized = symbol.upper()
        existing = [task for task in _TASKS if not task.done() and normalized in task.get_name()]
        if existing:
            continue
        _state(normalized)
        _TASKS.extend([
            asyncio.create_task(_trade_stream(normalized), name=f"binance-trades:{normalized}"),
            asyncio.create_task(_depth_stream(normalized), name=f"binance-depth:{normalized}"),
        ])


def stream_snapshot(symbol: str, current_price: float, max_age_seconds: int = 10) -> dict[str, Any] | None:
    state = _STATES.get(symbol.upper())
    if not state or not state.get("trades") or not state.get("bids") or not state.get("asks"):
        return None
    now = time.time()
    trade_age = now - state.get("trade_updated_at", 0)
    depth_age = now - state.get("depth_updated_at", 0)
    if trade_age > max_age_seconds or depth_age > max_age_seconds:
        return None
    trades = list(state["trades"])
    trade_deltas: dict[int, float] = defaultdict(float)
    price_series: dict[int, float] = {}
    for trade in trades:
        minute = int(trade["T"]) // 60_000
        quantity = float(trade["q"])
        trade_deltas[minute] += -quantity if trade["m"] else quantity
        price_series[minute] = float(trade["p"])
    minutes = sorted(trade_deltas)
    return {
        "trades": trades,
        "orderbook": {
            "bids": [[price, quantity] for price, quantity in state["bids"].items()],
            "asks": [[price, quantity] for price, quantity in state["asks"].items()],
        },
        "delta_bars": [trade_deltas[minute] for minute in minutes],
        "price_series": [price_series[minute] for minute in minutes],
        "source": "Binance USD-M public WebSocket streams",
        "source_status": {
            "trades": "available",
            "orderbook": state["depth_status"],
            "trade_age_seconds": round(trade_age, 2),
            "depth_age_seconds": round(depth_age, 2),
            "last_update_id": state["last_update_id"],
        },
        "current_price": current_price,
    }


async def stop_binance_streams() -> None:
    for task in _TASKS:
        task.cancel()
    if _TASKS:
        await asyncio.gather(*_TASKS, return_exceptions=True)
    _TASKS.clear()
    _STATES.clear()
