from __future__ import annotations

import logging
import math
import re
from datetime import datetime, timezone
from typing import Any

from app.config import settings
from app.services.asset_registry import ASSET_METADATA, matches_asset, resolve_asset_symbol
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
    "macroeconomic_development": (
        " federal reserve ", " fed ", " fomc ", " inflation ", " interest rate ",
        " jobs report ", " monetary policy ", " rate decision ", " consumer price index ",
        " payroll ", " treasury yield ", " gross domestic product ",
    ),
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
    "federal_reserve": "official",
    "sec": "official",
    "coinmarketcal": "aggregator",
    "cryptopanic": "aggregator",
    "coindesk": "established_media",
    "cointelegraph": "established_media",
    "theblock": "established_media",
    "gdelt": "discovery_index",
    "alternative_me": "market_index",
    "defillama": "onchain_data",
}
HIGH_IMPACT_CATEGORIES = {
    "hack_or_exploit", "exchange_delisting", "exchange_outage", "market_liquidation",
}
MEDIUM_IMPACT_CATEGORIES = {
    "etf_development", "regulation", "exchange_listing", "institutional_investment",
    "token_unlock", "network_upgrade", "macroeconomic_development",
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
    content = f"{article.title} {article.description}".lower()
    return 1.0 if matches_asset(content, symbol, article.currencies) else 0.0


def _freshness(published_at_utc: str | None) -> tuple[str, float]:
    if not published_at_utc:
        return "unknown", 0.0
    try:
        published = datetime.fromisoformat(published_at_utc.replace("Z", "+00:00"))
        if published.tzinfo is None:
            published = published.replace(tzinfo=timezone.utc)
        age_hours = max(0.0, (datetime.now(timezone.utc) - published.astimezone(timezone.utc)).total_seconds() / 3600)
    except (TypeError, ValueError):
        return "unknown", 0.0
    if age_hours <= 24:
        return "within_24h", math.exp(-age_hours / 168)
    if age_hours <= 72:
        return "within_72h", math.exp(-age_hours / 168)
    if age_hours <= 168:
        return "within_7d", math.exp(-age_hours / 168)
    return "older", 0.0


def _potential_impact(category: str, text: str) -> str:
    if category in HIGH_IMPACT_CATEGORIES:
        return "high"
    if category in MEDIUM_IMPACT_CATEGORIES:
        return "medium"
    if re.search(r"\b(minor|routine|non-material|small update)\b", text):
        return "low"
    return "unknown"


def _is_market_context(article: NewsArticle, category: str, text: str) -> bool:
    if category == "macroeconomic_development":
        return True
    has_crypto_context = bool(re.search(
        r"\b(crypto|cryptocurrency|digital asset|bitcoin|ethereum|blockchain|token)\b",
        text.lower(),
    ))
    return article.source_id == "sec" and category == "regulation" and has_crypto_context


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
            "model": "VADER lexicon",
            "classified_articles": 0,
            "total_articles": len(enriched),
        }
    finbert_warning = None
    if settings.finbert_enabled:
        try:
            classifier = _load_pipeline()
        except (ImportError, OSError) as exc:
            finbert_warning = f"FinBERT unavailable ({type(exc).__name__}); using the free VADER lexicon instead."
        except Exception as exc:
            logger.warning("FinBERT could not be initialized (%s).", type(exc).__name__)
            finbert_warning = f"FinBERT unavailable ({type(exc).__name__}); using the free VADER lexicon instead."
        else:
            classified = _classify_finbert(eligible, classifier)
            if classified:
                return enriched, {
                    "status": "available",
                    "model": settings.news_model_name,
                    "classified_articles": classified,
                    "total_articles": len(enriched),
                    "interpretation": "FinBERT text classification; not a price-movement or profitable-trade probability.",
                }
            finbert_warning = "FinBERT returned no usable classifications; using the free VADER lexicon instead."

    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        analyzer = SentimentIntensityAnalyzer()
    except ImportError as exc:
        logger.error("VADER dependency is unavailable (%s).", type(exc).__name__)
        return enriched, {
            "status": "unavailable",
            "model": "VADER lexicon",
            "message": "Install the project requirements to enable free local text sentiment.",
        }

    classified = 0
    for article in eligible:
        try:
            scores = analyzer.polarity_scores(f"{article.title}. {article.description}"[:4000])
            compound = float(scores["compound"])
            if not scores["pos"] and not scores["neg"]:
                article.sentiment = "unknown"
                article.sentiment_method = "VADER lexicon; insufficient signal"
                article.sentiment_score = None
                article.sentiment_distribution = {}
                article.sentiment_probabilities = {}
                continue
            article.sentiment_score = compound
            article.sentiment_distribution = {
                "positive": float(scores["pos"]),
                "negative": float(scores["neg"]),
                "neutral": float(scores["neu"]),
            }
            article.sentiment = "positive" if compound >= 0.05 else "negative" if compound <= -0.05 else "neutral"
            article.sentiment_method = "VADER lexicon"
            article.sentiment_probabilities = {}
            classified += 1
        except (KeyError, TypeError, ValueError):
            article.sentiment = "unavailable"
            article.sentiment_method = "VADER lexicon"
            article.sentiment_score = None
            article.sentiment_distribution = {}
    return enriched, {
        "status": "available",
        "model": "VADER lexicon",
        "classified_articles": classified,
        "total_articles": len(enriched),
        "message": finbert_warning,
        "interpretation": "Free local lexicon sentiment, not a financial model, directional prediction, or profitable-trade probability.",
    }


def _classify_finbert(articles: list[NewsArticle], classifier: Any) -> int:
    classified = 0
    for article in articles:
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
                article.sentiment_method = settings.news_model_name
                article.sentiment_score = None
                article.sentiment_distribution = {}
                classified += 1
        except (KeyError, TypeError, ValueError, IndexError):
            article.sentiment = "unavailable"
            article.sentiment_probabilities = {}
    return classified


def _annotate_articles(articles: list[NewsArticle], symbol: str) -> list[NewsArticle]:
    result = []
    selected_symbol = resolve_asset_symbol(symbol)
    for article in articles:
        text = f"{article.title} {article.description}"
        normalized_text = text.lower()
        article.asset_relevance = _asset_relevance(article, selected_symbol)
        article.event_category = _event_category(text)
        article.relevance_scope = (
            "asset_specific" if article.asset_relevance > 0
            else "market_context" if _is_market_context(article, article.event_category, text)
            else "unrelated"
        )
        article.freshness, freshness_weight = _freshness(article.published_at_utc)
        article.relevance_score = round(
            (article.asset_relevance if article.relevance_scope == "asset_specific" else 0.25 if article.relevance_scope == "market_context" else 0.0)
            * (0.7 + 0.3 * freshness_weight),
            4,
        )
        article.related_symbols = []
        for base in ASSET_METADATA:
            pair = f"{base}/USDT"
            if matches_asset(text, pair, article.currencies):
                article.related_symbols.append(pair)
        for currency in article.currencies:
            try:
                pair = resolve_asset_symbol(currency)
            except ValueError:
                continue
            if pair not in article.related_symbols:
                article.related_symbols.append(pair)
        if article.asset_relevance > 0 and selected_symbol not in article.related_symbols:
            article.related_symbols.append(selected_symbol)
        article.impact = _potential_impact(article.event_category, normalized_text)
        article.urgency = article.impact
        article.source_quality = SOURCE_QUALITY.get(article.source_id, "unrated")
        article.novelty = "new_in_current_collection"
        result.append(article)
    return result
