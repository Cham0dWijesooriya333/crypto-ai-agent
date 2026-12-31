from __future__ import annotations

from datetime import datetime, timezone

from app.config import settings
from app.services.asset_registry import defillama_chain
from app.services.news.base_collector import CollectorResult, failed_collector, fetch_json

FEAR_GREED_URL = "https://api.alternative.me/fng/"
DEFILLAMA_CHAIN_TVL_URL = "https://api.llama.fi/v2/historicalChainTvl"


async def collect_fear_greed() -> CollectorResult:
    try:
        body = await fetch_json(
            FEAR_GREED_URL, params={"limit": 1}, timeout=settings.news_provider_timeout_seconds,
        )
        rows = body.get("data") if isinstance(body, dict) else None
        if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
            raise ValueError("Alternative.me returned no Fear & Greed record.")
        row = rows[0]
        timestamp = row.get("timestamp")
        if not isinstance(timestamp, str) or not timestamp.isdigit():
            raise ValueError("Alternative.me record has no valid Unix timestamp.")
        observed_at = datetime.fromtimestamp(int(timestamp), timezone.utc).isoformat()
        context = {
            "value": int(row["value"]),
            "classification": str(row["value_classification"]),
            "observed_at_utc": observed_at,
            "source": "Alternative.me Fear & Greed Index",
            "scope": "broad cryptocurrency market context; not asset-specific sentiment",
        }
        return CollectorResult(
            "alternative_me", "ok", message="Latest broad-market index retrieved.",
            http_status=200, context=context,
        )
    except Exception as exc:
        return failed_collector("alternative_me", exc, "Alternative.me Fear & Greed request failed")


async def collect_defillama_context(symbol: str) -> CollectorResult:
    chain = defillama_chain(symbol)
    if not chain:
        return CollectorResult(
            "defillama", "no_items",
            message="No verified DefiLlama network mapping is configured for this asset.",
            context={"scope": "no asset-specific network mapping"},
        )
    try:
        body = await fetch_json(
            f"{DEFILLAMA_CHAIN_TVL_URL}/{chain}", timeout=settings.news_provider_timeout_seconds,
        )
        if not isinstance(body, list):
            raise ValueError("DefiLlama returned an unsupported chain TVL response.")
        rows = [
            row for row in body
            if isinstance(row, dict) and isinstance(row.get("date"), (int, float))
            and isinstance(row.get("tvl"), (int, float))
        ]
        if not rows:
            return CollectorResult(
                "defillama", "no_items",
                message=f"No chain TVL observations were returned for {chain}.",
                http_status=200,
                context={"chain": chain, "scope": "network TVL context; not a news article"},
            )
        latest = max(rows, key=lambda row: row["date"])
        context = {
            "chain": chain,
            "tvl_usd": float(latest["tvl"]),
            "observed_at_utc": datetime.fromtimestamp(int(latest["date"]), timezone.utc).isoformat(),
            "source": "DefiLlama",
            "scope": "network TVL context; not a news article or asset price",
        }
        return CollectorResult(
            "defillama", "ok", message=f"Latest {chain} network TVL context retrieved.",
            http_status=200, context=context,
        )
    except Exception as exc:
        return failed_collector("defillama", exc, "DefiLlama public chain data request failed")
