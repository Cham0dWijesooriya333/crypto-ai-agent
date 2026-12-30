from __future__ import annotations

import logging
import re
from typing import Any

from app.config import settings
from app.services.news.news_normalizer import NewsArticle

logger = logging.getLogger("crypto-ai-agent.news-classifier")

EVENT_RULES = {
    "etf_development": (" etf ", " exchange-traded fund ", " bitcoin fund ", " spot fund "),
    "regulation": (" regulation ", " regulator ", " sec ", " lawsuit ", " legislation ", " compliance "),
    "exchange_listing": (" lists ", " listing ", " listed on ", " launches trading "),
    "exchange_delisting": (" delist ", " delisting ", " remove trading ", " trading pair removal "),
    "hack_or_exploit": (" hack ", " exploit ", " vulnerability ", " stolen ", " breach "),
    "whale_activity": (" whale ", " large transfer ", " wallet moves ", " on-chain transfer "),
    "institutional_investment": (" institutional ", " treasury ", " invests ", " investment "),
    "partnership": (" partnership ", " partners with ", " collaboration "),
    "token_unlock": (" token unlock ", " unlocks ", " vesting "),
    "network_upgrade": (" mainnet ", " hard fork ", " network upgrade ", " upgrade scheduled "),
    "protocol_development": (" protocol ", " governance ", " proposal ", " developer release "),
    "macroeconomic_development": (" federal reserve ", " fed ", " inflation ", " interest rate ", " jobs report "),
    "market_liquidation": (" liquidation ", " liquidated ", " liquidation cascade "),
    "exchange_outage": (" outage ", " service disruption ", " suspended deposits ", " maintenance "),
}

ASSET_ALIASES = {
    "ADA": ("cardano",), "AVAX": ("avalanche",), "BNB": ("bnb", "binance coin"),
    "BTC": ("bitcoin",), "DOGE": ("dogecoin",), "DOT": ("polkadot",),
    "ETH": ("ethereum",), "LINK": ("chainlink",), "SOL": ("solana",), "XRP": ("ripple", "xrp"),
}
SOURCE_QUALITY = {
    "binance_announcements": "official",
    "coinmarketcal": "aggregator",
    "cryptopanic": "aggregator",
    "coindesk": "established_media",
    "cointelegraph": "established_media",
    "theblock": "established_media",
    "gdelt": "discovery_index",
}

_pipeline: Any = None


def _load_pipeline() -> Any:
    global _pipeline
    if _pipeline is None:
        from transformers import pipeline
        _pipeline = pipeline(
            "text-classification",
            model=settings.news_model_name,
            top_k=None,
            truncation=True,
        )
    return _pipeline


def _event_category(text: str) -> str:
    padded = f" {re.sub(r'[^a-z0-9]+', ' ', text.lower())} "
    for category, terms in EVENT_RULES.items():
        if any(term in padded for term in terms):
            return category
    return "other"


def _asset_relevance(article: NewsArticle, symbol: str) -> float:
    base = symbol.split("/", 1)[0].upper()
    content = f"{article.title} {article.description}".lower()
    if base in article.currencies:
        return 1.0
    aliases = ASSET_ALIASES.get(base, ())
    if any(re.search(rf"\b{re.escape(alias)}\b", content) for alias in aliases):
        return 1.0
    category = _event_category(content)
    if article.source_id == "binance_announcements" and category in {
        "exchange_outage", "hack_or_exploit", "macroeconomic_development",
    }:
        return 0.5
    return 0.0


def classify_articles(articles: list[NewsArticle], symbol: str) -> tuple[list[NewsArticle], dict[str, Any]]:
    enriched = _annotate_articles(articles, symbol)
    eligible = [
        article for article in enriched
        if article.asset_relevance and article.asset_relevance > 0 and article.published_at_utc
        and article.source_id not in {"binance_announcements", "coinmarketcal"}
    ]
    if not eligible:
        return enriched, {
            "status": "no_eligible_recent_articles",
            "model": settings.news_model_name,
            "classified_articles": 0,
            "total_articles": len(enriched),
        }
    try:
        classifier = _load_pipeline()
    except (ImportError, OSError) as exc:
        return enriched, {
            "status": "unavailable",
            "model": settings.news_model_name,
            "message": f"FinBERT dependencies or model files are unavailable ({type(exc).__name__}).",
        }
    except Exception as exc:
        logger.warning("FinBERT could not be initialized (%s).", type(exc).__name__)
        return enriched, {
            "status": "error",
            "model": settings.news_model_name,
            "message": f"FinBERT could not be initialized ({type(exc).__name__}).",
        }

    classified = 0
    for article in eligible:
        try:
            output = classifier(f"{article.title}. {article.description}"[:4000])
            rows = output[0] if output and isinstance(output[0], list) else output
            probabilities = {
                str(row["label"]).lower(): float(row["score"])
                for row in rows
                if isinstance(row, dict) and row.get("label") and isinstance(row.get("score"), (int, float))
            }
            if probabilities:
                article.sentiment_probabilities = probabilities
                article.sentiment = max(probabilities, key=probabilities.get)
                classified += 1
        except (KeyError, TypeError, ValueError, IndexError):
            article.sentiment = "unavailable"
            article.sentiment_probabilities = {}
    return enriched, {
        "status": "available" if classified else "unavailable",
        "model": settings.news_model_name,
        "classified_articles": classified,
        "total_articles": len(enriched),
        "interpretation": "FinBERT sentiment is text classification, not a price-movement or profitable-trade probability.",
    }


def _annotate_articles(articles: list[NewsArticle], symbol: str) -> list[NewsArticle]:
    result = []
    for article in articles:
        article.asset_relevance = _asset_relevance(article, symbol)
        article.event_category = _event_category(f"{article.title} {article.description}")
        article.source_quality = SOURCE_QUALITY.get(article.source_id, "unrated")
        article.novelty = "new_in_current_collection"
        article.urgency = (
            "high" if article.event_category in {"hack_or_exploit", "exchange_outage", "exchange_delisting"}
            else "unrated"
        )
        result.append(article)
    return result
