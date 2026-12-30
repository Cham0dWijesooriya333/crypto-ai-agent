from __future__ import annotations

from typing import Any


def analyze_open_interest(current: float | None, previous: float | None) -> dict[str, Any]:
    if current is None or previous is None or previous == 0:
        return {"available": False, "status": "insufficient_data", "source": "Binance USD-M"}
    return {
        "available": True,
        "open_interest": current,
        "open_interest_delta": current - previous,
        "open_interest_delta_pct": (current - previous) / abs(previous) * 100,
        "source": "Binance USD-M",
    }


def analyze_funding_rate(rate: float | None) -> dict[str, Any]:
    if rate is None:
        return {"available": False, "status": "unavailable", "source": "Binance USD-M"}
    return {
        "available": True,
        "funding_rate": rate,
        "interpretation": "positive" if rate > 0 else "negative" if rate < 0 else "neutral",
        "source": "Binance USD-M",
        "warning": "Funding is a snapshot and can change before settlement.",
    }


def analyze_long_short_ratio(ratio: float | None) -> dict[str, Any]:
    if ratio is None:
        return {"available": False, "status": "unavailable", "source": "Binance USD-M"}
    return {
        "available": True,
        "long_short_ratio": ratio,
        "source": "Binance USD-M global account ratio",
        "warning": "Account ratio is not position size or executed volume.",
    }
