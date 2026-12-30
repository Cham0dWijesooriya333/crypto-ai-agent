from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.config import settings
from app.services.llm_client import (
    GrokAPIError,
    create_response,
    extract_citations,
    output_text_from_response,
    parse_json_object,
)


class NewsItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(max_length=300)
    source: str = Field(max_length=120)
    url: str = Field(max_length=2000)
    published_at: str = Field(max_length=80)
    event_date: str = Field(max_length=80)
    summary: str = Field(max_length=600)
    sentiment: Literal["bullish", "bearish", "neutral", "mixed"]
    relevance: str = Field(max_length=500)
    impact: Literal["high", "medium", "low"]


class MarketEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(max_length=240)
    event_date: str = Field(max_length=80)
    summary: str = Field(max_length=500)
    direction: Literal["bullish", "bearish", "neutral", "mixed"]
    impact: Literal["high", "medium", "low"]


class NewsResearch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sentiment: Literal["bullish", "bearish", "neutral", "mixed"]
    sentiment_score: float = Field(ge=-1, le=1)
    summary: str = Field(max_length=1500)
    no_trustworthy_news_found: bool
    bullish_factors: list[str] = Field(max_length=10)
    bearish_factors: list[str] = Field(max_length=10)
    events: list[MarketEvent] = Field(max_length=10)
    news_items: list[NewsItem] = Field(max_length=20)
    data_limitations: list[str] = Field(max_length=10)

    @model_validator(mode="after")
    def no_news_must_be_empty(self) -> "NewsResearch":
        if self.no_trustworthy_news_found and self.news_items:
            raise ValueError("News items cannot be present when no trustworthy news was found.")
        return self


NEWS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "sentiment": {"type": "string", "enum": ["bullish", "bearish", "neutral", "mixed"]},
        "sentiment_score": {"type": "number"},
        "summary": {"type": "string"},
        "no_trustworthy_news_found": {"type": "boolean"},
        "bullish_factors": {"type": "array", "items": {"type": "string"}},
        "bearish_factors": {"type": "array", "items": {"type": "string"}},
        "events": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "name": {"type": "string"}, "event_date": {"type": "string"},
                "summary": {"type": "string"},
                "direction": {"type": "string", "enum": ["bullish", "bearish", "neutral", "mixed"]},
                "impact": {"type": "string", "enum": ["high", "medium", "low"]},
            },
            "required": ["name", "event_date", "summary", "direction", "impact"],
        }},
        "news_items": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "title": {"type": "string"}, "source": {"type": "string"},
                "url": {"type": "string"}, "published_at": {"type": "string"},
                "event_date": {"type": "string"}, "summary": {"type": "string"},
                "sentiment": {"type": "string", "enum": ["bullish", "bearish", "neutral", "mixed"]},
                "relevance": {"type": "string"},
                "impact": {"type": "string", "enum": ["high", "medium", "low"]},
            },
            "required": [
                "title", "source", "url", "published_at", "event_date", "summary",
                "sentiment", "relevance", "impact",
            ],
        }},
        "data_limitations": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "sentiment", "sentiment_score", "summary", "no_trustworthy_news_found",
        "bullish_factors", "bearish_factors", "events", "news_items", "data_limitations",
    ],
}


def _empty_result(message: str, status: str = "not_configured") -> dict[str, Any]:
    return {
        "available": False,
        "provider": "Grok",
        "message": message,
        "events": [],
        "news_items": [],
        "citations": [],
        "sources": [],
        "no_trustworthy_news_found": True,
        "usage_monitor": {
            "input_tokens": None, "output_tokens": None, "total_tokens": None,
            "model": settings.xai_model, "request_duration_ms": 0,
            "request_status": status, "attempts": 0,
            "provider_reported_cost_usd": None,
        },
    }


def _published_datetime(value: str) -> datetime | None:
    if not value or value.strip().lower() in {"unknown", "undated", "n/a"}:
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


async def analyze_news_sentiment(
    symbol: str,
    timeframe: str,
    indicators: dict[str, Any],
    lookback_hours: int,
    max_items: int,
) -> dict[str, Any]:
    if not settings.xai_api_key:
        return _empty_result("Grok is not configured. Add XAI_API_KEY to the backend .env file.")

    now = datetime.now(timezone.utc)
    since = now - timedelta(hours=lookback_hours)
    prompt = f"""Research recent cryptocurrency news and public discussion relevant to {symbol}.
Search the web for market-moving reports about this asset, Bitcoin/Ethereum where relevant, ETFs, regulation, exchanges,
macro announcements and reliable liquidation data. Use the configured lookback window: {since.isoformat()} through {now.isoformat()}.
Use X search only when the supplied x_search tool is available. Separate an article's publication timestamp from the date
of the event it reports. Prefer primary sources and reputable reporting. Cite original URLs exactly.
Never invent a headline, source, URL, publication timestamp, event date, post, or sentiment. If no trustworthy relevant
items are found, set no_trustworthy_news_found=true and return empty news_items/events. Undated context must be disclosed
in data_limitations, not presented as recent news.
Return JSON only, matching the required schema. Report relevance to {symbol} explicitly for every news item.
Context (technical data is not news): {json.dumps({"timeframe": timeframe, "indicators": indicators}, ensure_ascii=False)}"""
    payload: dict[str, Any] = {
        "instructions": "You are a cautious, source-grounded crypto news researcher. Do not infer unverifiable facts. Return only the requested structured JSON.",
        "input": [{"role": "user", "content": prompt}],
        "text": {"format": {
            "type": "json_schema", "name": "crypto_news_research",
            "strict": True, "schema": NEWS_SCHEMA,
        }},
        "max_output_tokens": 2200,
    }
    tools: list[dict[str, Any]] = []
    if settings.xai_enable_web_search:
        tools.append({"type": "web_search"})
    if settings.xai_enable_x_search:
        tools.append({
            "type": "x_search",
            "from_date": since.date().isoformat(),
            "to_date": (now.date() + timedelta(days=1)).isoformat(),
        })
    if tools:
        payload["tools"] = tools
        payload["max_turns"] = settings.xai_max_tool_turns
    if settings.xai_enable_web_search:
        payload["include"] = ["web_search_call.action.sources"]

    body: dict[str, Any] | None = None
    try:
        body = await create_response(
            api_key=settings.xai_api_key,
            model=settings.xai_model,
            payload=payload,
            timeout=settings.request_timeout_seconds,
            retries=settings.xai_max_retries,
        )
        research = NewsResearch.model_validate(parse_json_object(output_text_from_response(body)))
        citations = extract_citations(body)
        citation_urls = {source["url"] for source in citations}
        recent_items = []
        stale_or_unverifiable = 0
        for item in research.news_items[:max_items]:
            published = _published_datetime(item.published_at)
            if item.url not in citation_urls or published is None or published < since or published > now + timedelta(minutes=5):
                stale_or_unverifiable += 1
                continue
            recent_items.append(item)
        no_trustworthy_news = research.no_trustworthy_news_found or not recent_items
        limitations = research.data_limitations[:]
        if stale_or_unverifiable:
            limitations.append(
                f"Excluded {stale_or_unverifiable} item(s) without a verified cited URL and recent parseable publication timestamp."
            )
        if no_trustworthy_news:
            limitations.append("No trustworthy recent news with a verified source and publication timestamp was available.")
        news_items = [
            item.model_dump() for item in recent_items
        ]
        return {
            "available": True,
            "provider": "Grok",
            "model": str(body.get("model") or settings.xai_model),
            **research.model_dump(exclude={"news_items", "no_trustworthy_news_found", "data_limitations"}),
            "no_trustworthy_news_found": no_trustworthy_news,
            "data_limitations": limitations[:10],
            "news_items": news_items,
            "citations": citations,
            "sources": citations,
            "searched_since_utc": since.isoformat(),
            "usage_monitor": body.get("_usage_monitor"),
        }
    except GrokAPIError as exc:
        return {
            **_empty_result(str(exc), exc.usage_monitor["request_status"]),
            "error": str(exc),
            "usage_monitor": exc.usage_monitor,
        }
    except (ValidationError, ValueError, TypeError) as exc:
        message = f"Grok news response failed validation ({type(exc).__name__})."
        monitor = body.get("_usage_monitor") if isinstance(body, dict) else None
        if isinstance(monitor, dict):
            monitor = {**monitor, "request_status": "invalid_response"}
        return {
            **_empty_result(message, "invalid_response"),
            "error": message,
            "usage_monitor": monitor or _empty_result(message, "invalid_response")["usage_monitor"],
        }
    except Exception as exc:
        message = f"Grok news response was invalid: {type(exc).__name__}."
        monitor = body.get("_usage_monitor") if isinstance(body, dict) else None
        if isinstance(monitor, dict):
            monitor = {**monitor, "request_status": "invalid_response"}
        return {
            **_empty_result(message, "invalid_response"),
            "error": message,
            "usage_monitor": monitor or _empty_result(message, "invalid_response")["usage_monitor"],
        }
