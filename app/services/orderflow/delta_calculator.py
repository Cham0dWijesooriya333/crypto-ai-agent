from __future__ import annotations

from typing import Any


def calculate_trade_delta(trades: list[dict[str, Any]]) -> dict[str, Any]:
    buy_volume = 0.0
    sell_volume = 0.0
    normalized = 0.0
    for trade in trades:
        try:
            amount = float(trade.get("q", trade.get("amount", 0)))
            if amount <= 0:
                continue
            buyer_is_maker = trade.get("m")
            side = trade.get("side")
            aggressor_buy = not buyer_is_maker if isinstance(buyer_is_maker, bool) else side == "buy"
            if aggressor_buy:
                buy_volume += amount
            else:
                sell_volume += amount
        except (TypeError, ValueError):
            continue
    delta = buy_volume - sell_volume
    total = buy_volume + sell_volume
    if total:
        normalized = delta / total
    return {
        "available": bool(trades),
        "status": "available" if trades else "unavailable",
        "taker_buy_volume": buy_volume,
        "taker_sell_volume": sell_volume,
        "bar_volume_delta": delta,
        "volume_delta_ratio": normalized,
        "unit": "base_asset",
        "trade_count": len(trades),
        "source": "Binance USD-M aggTrades",
    }


def cumulative_volume_delta(bar_deltas: list[float], starting_value: float = 0.0) -> dict[str, Any]:
    values: list[float] = []
    current = starting_value
    for delta in bar_deltas:
        current += float(delta)
        values.append(current)
    return {
        "available": bool(values),
        "values": values,
        "latest": values[-1] if values else None,
        "bars": len(values),
        "source": "Binance-derived; cumulative window starts at first supplied bar",
    }
