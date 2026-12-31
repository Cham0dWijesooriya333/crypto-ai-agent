from __future__ import annotations
import pandas as pd

from app.config import settings


def _exchange():
    if not settings.binance_market_data_enabled:
        raise RuntimeError("Binance public market data is disabled by BINANCE_MARKET_DATA_ENABLED.")
    import ccxt

    # Public Binance USD-M Futures endpoints only. No API key or order permissions.
    exchange = ccxt.binanceusdm({
        "enableRateLimit": True,
        "timeout": 25000,
        "options": {"defaultType": "future"},
    })
    return exchange


def _resolve_symbol(exchange, symbol: str) -> str:
    exchange.load_markets()
    if symbol in exchange.markets:
        return symbol
    # CCXT versions can expose USD-M contracts with a settlement suffix, e.g. BTC/USDT:USDT.
    if "/" in symbol and ":" not in symbol:
        base, quote = symbol.split("/", 1)
        candidate = f"{base}/{quote}:{quote}"
        if candidate in exchange.markets:
            return candidate
    raise ValueError(f"{symbol} is not a supported Binance USD-M Futures market symbol.")


def fetch_ohlcv(symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    exchange = _exchange()
    try:
        market_symbol = _resolve_symbol(exchange, symbol)
        market = exchange.market(market_symbol)
        if not market.get("active", True):
            raise ValueError(f"{symbol} is not currently active on Binance USD-M Futures.")
        rows = exchange.fetch_ohlcv(market_symbol, timeframe=timeframe, limit=limit)
    finally:
        exchange.close()

    if not rows:
        raise ValueError(f"Binance returned no candles for {symbol} ({timeframe}).")
    frame = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    for column in ["open", "high", "low", "close", "volume"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.dropna().drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)


def fetch_ticker(symbol: str) -> dict:
    exchange = _exchange()
    try:
        market_symbol = _resolve_symbol(exchange, symbol)
        ticker = exchange.fetch_ticker(market_symbol)
        return {
            "symbol": symbol,
            "last": _as_float(ticker.get("last")),
            "percentage": _as_float(ticker.get("percentage")),
            "quote_volume": _as_float(ticker.get("quoteVolume")),
            "high": _as_float(ticker.get("high")),
            "low": _as_float(ticker.get("low")),
            "timestamp": ticker.get("timestamp"),
        }
    finally:
        exchange.close()


def _as_float(value):
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None
