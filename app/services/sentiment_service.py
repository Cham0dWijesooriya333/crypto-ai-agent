from __future__ import annotations
from datetime import datetime, timedelta, timezone
from typing import Any
import json
from app.config import settings
from app.services.llm_client import create_response, output_text_from_response, parse_json_object, extract_citations


async def analyze_news_sentiment(
    symbol: str,
    timeframe: str,
    indicators: dict[str, Any],
    lookback_hours: int,
    max_items: int,
) -> dict[str, Any]:
    if not settings.xai_api_key:
        return {
            "available": False,
            "provider": "Grok",
            "message": "Grok is not configured. Add XAI_API_KEY to your .env file.",
            "events": [], "news_items": [], "citations": [], "sources": [],
        }

    now = datetime.now(timezone.utc)
    since = now - timedelta(hours=lookback_hours)
    prompt = f"""Research current news and public online discussion relevant to {symbol}.
Use live web search. Focus on items published since {since.isoformat()} (the last {lookback_hours} hours).
If the asset has material regulatory, exchange, macroeconomic, security, ETF, protocol, or ecosystem news, include it.
Do not invent headlines, dates, sources, X posts, sentiment or URLs. Exclude undated items unless clearly labelled as older context.
Return ONLY a JSON object with this exact shape:
{{
  "sentiment": "bullish|bearish|neutral|mixed",
  "sentiment_score": 0.0,
  "summary": "short synthesis",
  "bullish_factors": ["..."],
  "bearish_factors": ["..."],
  "events": [
    {{"name":"...","date":"ISO-8601 or unknown","impact":"high|medium|low","summary":"one sentence","direction":"bullish|bearish|neutral"}}
  ],
  "news_items": [
    {{"title":"...","published_at":"ISO-8601 or unknown","source":"publisher","url":"https://...","summary":"one sentence","impact":"high|medium|low","direction":"bullish|bearish|neutral"}}
  ],
  "data_limitations": ["..."]
}}
Rules: sentiment_score must be between -1 and 1; return at most {max_items} distinct items; prioritize recent primary or reputable sources; keep all URLs exact and verifiable; report no relevant news rather than inventing it.
Market context (not news): {json.dumps({"timeframe": timeframe, "indicators": indicators}, ensure_ascii=False)}"""

    payload: dict[str, Any] = {
        "input": [
            {"role": "system", "content": "You are a crypto news research analyst. Use the live web search tool and be precise about dates, sources, and uncertainty. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
    }
    tools = []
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
        # Web Search source objects are opt-in in the raw Responses payload.
        payload["include"] = ["web_search_call.action.sources"]

    try:
        body = await create_response(
            base_url=settings.xai_base_url,
            api_key=settings.xai_api_key,
            model=settings.xai_model,
            payload=payload,
            timeout=settings.request_timeout_seconds,
        )
        raw = output_text_from_response(body)
        parsed = parse_json_object(raw)
        score = parsed.get("sentiment_score", 0)
        try:
            score = max(-1.0, min(1.0, float(score)))
        except (TypeError, ValueError):
            score = 0.0
        sentiment = str(parsed.get("sentiment", "neutral")).lower()
        if sentiment not in {"bullish", "bearish", "neutral", "mixed"}:
            sentiment = "neutral"
        citations = extract_citations(body)
        citation_urls = {source["url"] for source in citations}
        items = parsed.get("news_items", [])
        if not isinstance(items, list):
            items = []
        clean_items = []
        for item in items[:max_items]:
            if not isinstance(item, dict):
                continue
            proposed_url = str(item.get("url") or "")
            # Only expose article links that also appear in provider-returned citation annotations.
            url = proposed_url if proposed_url in citation_urls else None
            clean_items.append({
                "title": str(item.get("title") or "Untitled")[:300],
                "published_at": str(item.get("published_at") or "unknown")[:80],
                "source": str(item.get("source") or "Unknown source")[:120],
                "url": url,
                "summary": str(item.get("summary") or "")[:600],
                "impact": str(item.get("impact") or "low").lower(),
                "direction": str(item.get("direction") or "neutral").lower(),
            })
        events = parsed.get("events", [])
        if not isinstance(events, list):
            events = []
        clean_events = []
        for event in events[:10]:
            if isinstance(event, dict):
                clean_events.append({
                    "name": str(event.get("name") or "Unspecified event")[:240],
                    "date": str(event.get("date") or "unknown")[:80],
                    "impact": str(event.get("impact") or "low").lower(),
                    "summary": str(event.get("summary") or "")[:500],
                    "direction": str(event.get("direction") or "neutral").lower(),
                })
        return {
            "available": True,
            "provider": "Grok",
            "model": settings.xai_model,
            "sentiment": sentiment,
            "sentiment_score": round(score, 3),
            "summary": str(parsed.get("summary") or "")[:1500],
            "bullish_factors": _string_list(parsed.get("bullish_factors"), 10),
            "bearish_factors": _string_list(parsed.get("bearish_factors"), 10),
            "events": clean_events,
            "news_items": clean_items,
            "citations": citations,
            "sources": citations,
            "data_limitations": _string_list(parsed.get("data_limitations"), 10),
            "searched_since_utc": since.isoformat(),
            "usage": body.get("usage", {}),
        }
    except Exception as exc:
        return {
            "available": False,
            "provider": "Grok",
            "error": f"Grok news request failed: {type(exc).__name__}: {exc}",
            "events": [], "news_items": [], "citations": [], "sources": [],
        }


def _string_list(value, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(x)[:400] for x in value[:limit] if str(x).strip()]
