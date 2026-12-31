from __future__ import annotations

import json
import re
from typing import Any

from app.config import settings

ASSET_METADATA: dict[str, dict[str, Any]] = {
    "ADA": {"name": "Cardano", "aliases": ["ada"], "defillama_chain": "Cardano"},
    "AVAX": {"name": "Avalanche", "aliases": ["avax"], "defillama_chain": "Avalanche"},
    "BNB": {"name": "BNB", "aliases": ["bnb", "binance coin"], "defillama_chain": "BSC"},
    "BTC": {"name": "Bitcoin", "aliases": ["btc", "xbt"]},
    "DOGE": {"name": "Dogecoin", "aliases": ["doge"]},
    "DOT": {"name": "Polkadot", "aliases": ["dot"]},
    "ETH": {"name": "Ethereum", "aliases": ["eth", "ether"], "defillama_chain": "Ethereum"},
    "LINK": {"name": "Chainlink", "aliases": ["link"], "defillama_chain": "Ethereum"},
    "LTC": {"name": "Litecoin", "aliases": ["ltc"]},
    "NEAR": {"name": "NEAR Protocol", "aliases": ["near"], "defillama_chain": "Near"},
    "SOL": {"name": "Solana", "aliases": ["sol"], "defillama_chain": "Solana"},
    "SUI": {"name": "Sui", "aliases": ["sui"], "defillama_chain": "Sui"},
    "TON": {"name": "Toncoin", "aliases": ["ton"], "defillama_chain": "TON"},
    "TRX": {"name": "TRON", "aliases": ["trx"], "defillama_chain": "Tron"},
    "UNI": {"name": "Uniswap", "aliases": ["uni"], "defillama_chain": "Ethereum"},
    "XRP": {"name": "XRP", "aliases": ["xrp", "ripple"]},
}


def _custom_aliases() -> dict[str, list[str]]:
    try:
        raw = json.loads(settings.asset_aliases_json or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError("ASSET_ALIASES_JSON must contain a valid JSON object.") from exc
    if not isinstance(raw, dict):
        raise ValueError("ASSET_ALIASES_JSON must contain a symbol-to-alias object.")
    aliases: dict[str, list[str]] = {}
    for symbol, value in raw.items():
        if not isinstance(symbol, str) or not re.fullmatch(r"[A-Za-z0-9]{2,20}", symbol):
            raise ValueError("Custom asset registry keys must be ticker symbols.")
        values = value.get("aliases", []) if isinstance(value, dict) else value
        if isinstance(value, dict) and isinstance(value.get("name"), str):
            values = [value["name"], *values] if isinstance(values, list) else [value["name"], values]
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
            raise ValueError(f"Aliases for {symbol.upper()} must be a string or list of strings.")
        aliases[symbol.upper()] = [item.strip() for item in values if item.strip()]
    return aliases


def asset_aliases(symbol: str) -> list[str]:
    base = symbol.split("/", 1)[0].split(":", 1)[0].upper()
    metadata = ASSET_METADATA.get(base, {})
    aliases = [base, metadata.get("name", ""), *metadata.get("aliases", [])]
    aliases.extend(_custom_aliases().get(base, []))
    return list(dict.fromkeys(value for value in aliases if value))


def asset_name(symbol: str) -> str:
    base = symbol.split("/", 1)[0].split(":", 1)[0].upper()
    return str(ASSET_METADATA.get(base, {}).get("name") or base)


def defillama_chain(symbol: str) -> str | None:
    base = symbol.split("/", 1)[0].split(":", 1)[0].upper()
    try:
        custom = json.loads(settings.asset_aliases_json or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError("ASSET_ALIASES_JSON must contain a valid JSON object.") from exc
    custom_asset = custom.get(base, {}) if isinstance(custom, dict) else {}
    value = custom_asset.get("defillama_chain") if isinstance(custom_asset, dict) else None
    value = value or ASSET_METADATA.get(base, {}).get("defillama_chain")
    return str(value) if value else None


def resolve_asset_symbol(value: str) -> str:
    cleaned = re.sub(r"\s+", "", value.strip())
    if not cleaned:
        raise ValueError("Enter a cryptocurrency symbol or name.")
    candidate = cleaned.upper()
    if candidate.endswith(":USDT"):
        candidate = candidate[:-6]
    if candidate.endswith("/USDT"):
        base = candidate[:-5]
    elif candidate.endswith("USDT") and "/" not in candidate:
        base = candidate[:-4]
    elif "/" not in candidate:
        base = candidate
    else:
        raise ValueError("Only Binance USDⓈ-M USDT pairs are supported.")

    custom = _custom_aliases()
    lookup: dict[str, str] = {}
    for ticker, metadata in ASSET_METADATA.items():
        names = [ticker, metadata.get("name", ""), *metadata.get("aliases", []), *custom.get(ticker, [])]
        for name in names:
            if name:
                lookup[re.sub(r"[^A-Z0-9]+", "", str(name).upper())] = ticker
    for ticker, aliases in custom.items():
        for alias in [ticker, *aliases]:
            lookup[re.sub(r"[^A-Z0-9]+", "", alias.upper())] = ticker
    normalized_base = re.sub(r"[^A-Z0-9]+", "", base.upper())
    resolved = lookup.get(normalized_base, base.upper())
    if not re.fullmatch(r"[A-Z0-9]{2,20}", resolved):
        raise ValueError("Enter a valid cryptocurrency symbol or name.")
    return f"{resolved}/USDT"


def matches_asset(text: str, symbol: str, currencies: list[str] | None = None) -> bool:
    base = resolve_asset_symbol(symbol).split("/", 1)[0]
    known_codes = {base}
    aliases = asset_aliases(base)
    if currencies and any(str(code).upper() in known_codes or str(code).upper() in {
        alias.upper() for alias in aliases
    } for code in currencies):
        return True

    content = f" {re.sub(r'[^a-z0-9]+', ' ', text.lower())} "
    lower_aliases = [alias.lower() for alias in aliases]
    full_names = [alias for alias in lower_aliases if len(alias) > 4 or " " in alias]
    if any(re.search(rf"\b{re.escape(alias)}\b", content) for alias in full_names):
        return True
    ticker_aliases = [alias for alias in lower_aliases if len(alias) <= 4 and " " not in alias]
    ticker_found = any(re.search(rf"\b{re.escape(alias)}\b", content) for alias in ticker_aliases)
    if not ticker_found:
        return False
    if base in {"SOL", "SUI", "TON", "NEAR", "DOT", "UNI", "ADA", "LINK"}:
        return bool(re.search(
            r"\b(crypto|cryptocurrency|token|coin|blockchain|exchange|defi|digital asset|"
            r"network|mainnet|altcoin|market|wallet|protocol)\b",
            content,
        ))
    return True
