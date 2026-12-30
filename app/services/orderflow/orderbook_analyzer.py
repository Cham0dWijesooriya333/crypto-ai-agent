from __future__ import annotations

from typing import Any


def analyze_orderbook(
    bids: list[list[float]], asks: list[list[float]], current_price: float,
    band_pct: float = 1.0,
) -> dict[str, Any]:
    if current_price <= 0 or band_pct <= 0:
        raise ValueError("Current price and order-book band must be positive.")
    lower = current_price * (1 - band_pct / 100)
    upper = current_price * (1 + band_pct / 100)
    bid_depth = sum(price * quantity for price, quantity in bids if lower <= price <= current_price and quantity > 0)
    ask_depth = sum(price * quantity for price, quantity in asks if current_price <= price <= upper and quantity > 0)
    total = bid_depth + ask_depth
    delta = bid_depth - ask_depth
    return {
        "available": bool(bids and asks),
        "band_pct": band_pct,
        "bid_depth_usd": bid_depth,
        "ask_depth_usd": ask_depth,
        "orderbook_depth_delta_usd": delta,
        "orderbook_depth_ratio": delta / total if total else None,
        "unit": "USD notional within price band",
        "source": "Binance USD-M order-book snapshot",
        "warning": "Resting orders can be cancelled or moved; depth is not executed trade volume.",
    }
