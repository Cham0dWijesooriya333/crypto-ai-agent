from __future__ import annotations

from typing import Any


def summarize_liquidations(rows: list[dict[str, Any]], source: str) -> dict[str, Any]:
    long_total = 0.0
    short_total = 0.0
    for row in rows:
        try:
            long_total += float(row.get("long_liquidation_usd", row.get("aggregated_long_liquidation_usd", 0)) or 0)
            short_total += float(row.get("short_liquidation_usd", row.get("aggregated_short_liquidation_usd", 0)) or 0)
        except (TypeError, ValueError):
            continue
    return {
        "available": bool(rows),
        "long_liquidations_usd": long_total if rows else None,
        "short_liquidations_usd": short_total if rows else None,
        "total_liquidations_usd": long_total + short_total if rows else None,
        "source": source,
        "distance_to_clusters": None,
    }
