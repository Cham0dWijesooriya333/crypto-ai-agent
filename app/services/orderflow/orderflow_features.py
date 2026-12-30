from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.services.orderflow.cvd_analyzer import analyze_cvd
from app.services.orderflow.derivatives_analyzer import analyze_funding_rate, analyze_long_short_ratio, analyze_open_interest
from app.services.orderflow.delta_calculator import calculate_trade_delta, cumulative_volume_delta
from app.services.orderflow.liquidation_analyzer import summarize_liquidations
from app.services.orderflow.orderbook_analyzer import analyze_orderbook


def assemble_orderflow(raw: dict[str, Any], symbol: str, current_price: float) -> dict[str, Any]:
    trades = raw.get("trades") if isinstance(raw.get("trades"), list) else []
    book = raw.get("orderbook") if isinstance(raw.get("orderbook"), dict) else {}
    delta = calculate_trade_delta(trades)
    depth = analyze_orderbook(
        book.get("bids", []), book.get("asks", []), current_price,
        float(raw.get("depth_band_pct", 1.0)),
    ) if book.get("bids") is not None and book.get("asks") is not None else {
        "available": False, "source": raw.get("orderbook_source", "unavailable"),
    }
    bars = raw.get("delta_bars") if isinstance(raw.get("delta_bars"), list) else []
    cvd = cumulative_volume_delta([float(item) for item in bars])
    price_series = raw.get("price_series") if isinstance(raw.get("price_series"), list) else []
    cvd_series = cvd["values"]
    cvd_analysis = analyze_cvd(price_series, cvd_series) if len(price_series) == len(cvd_series) else {
        "available": False, "status": "insufficient_aligned_history",
    }
    liquidations = summarize_liquidations(raw.get("liquidations", []), raw.get("liquidation_source", "unavailable"))
    result = {
        "symbol": symbol,
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_price": current_price,
        "status": "available" if delta["available"] or depth.get("available") else "unavailable",
        "available": bool(delta["available"] or depth.get("available")),
        "source": raw.get("source", "Binance-native"),
        "source_status": raw.get("source_status", {}),
        "volume_delta": delta,
        "cvd": cvd,
        "cvd_analysis": cvd_analysis,
        "orderbook": depth,
        "open_interest": analyze_open_interest(raw.get("open_interest"), raw.get("previous_open_interest")),
        "funding": analyze_funding_rate(raw.get("funding_rate")),
        "long_short_ratio": analyze_long_short_ratio(raw.get("long_short_ratio")),
        "liquidations": liquidations,
        "spot_cvd": raw.get("spot_cvd") or {"available": False, "status": "unavailable"},
        "futures_cvd": raw.get("futures_cvd") or {"available": False, "status": "unavailable"},
        "footprint": raw.get("footprint") or {"available": False, "status": "unavailable"},
    }
    return result
