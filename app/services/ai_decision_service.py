from __future__ import annotations
from typing import Any
import json
from app.config import settings
from app.services.llm_client import create_response, output_text_from_response, parse_json_object

DECISION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "action": {"type": "string", "enum": ["LONG", "SHORT", "WAIT"]},
        "setup_type": {"type": "string", "enum": ["TREND_FOLLOWING", "PULLBACK", "BREAKOUT", "MEAN_REVERSION", "NONE"]},
        "confidence": {"type": "number"},
        "statistical_win_probability": {"type": "null"},
        "ml_probability_up": {"type": ["number", "null"]},
        "entry_zone_low": {"type": ["number", "null"]},
        "entry_zone_high": {"type": ["number", "null"]},
        "stop_loss": {"type": ["number", "null"]},
        "take_profits": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"price": {"type": "number"}, "rationale": {"type": "string"}},
            "required": ["price", "rationale"],
        }},
        "risk_reward": {"type": ["number", "null"]},
        "summary": {"type": "string"},
        "bullish_factors": {"type": "array", "items": {"type": "string"}},
        "bearish_factors": {"type": "array", "items": {"type": "string"}},
        "invalidation": {"type": "string"},
        "time_horizon": {"type": "string"},
        "catalysts": {"type": "array", "items": {"type": "string"}},
        "risk_flags": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "action", "setup_type", "confidence", "ml_probability_up", "entry_zone_low", "entry_zone_high",
        "stop_loss", "take_profits", "risk_reward", "statistical_win_probability", "summary", "bullish_factors",
        "bearish_factors", "invalidation", "time_horizon", "catalysts", "risk_flags",
    ],
}


def _wait_decision(message: str, model: str | None = None) -> dict[str, Any]:
    return {
        "available": False,
        "provider": "OpenAI",
        "model": model or settings.openai_model,
        "action": "WAIT",
        "setup_type": "NONE",
        "confidence": 0.0,
        "statistical_win_probability": None,
        "ml_probability_up": None,
        "entry_zone_low": None,
        "entry_zone_high": None,
        "stop_loss": None,
        "take_profits": [],
        "risk_reward": None,
        "summary": message,
        "bullish_factors": [], "bearish_factors": [],
        "invalidation": "No validated AI setup is available.",
        "time_horizon": "Not available",
        "catalysts": [], "risk_flags": [message],
    }


async def create_final_decision(
    *, symbol: str, timeframe: str, price: float, indicators: dict,
    technical: dict, ml: dict, sentiment: dict, candidate_levels: dict,
    min_risk_reward: float,
) -> dict[str, Any]:
    if not settings.openai_api_key:
        return _wait_decision("OpenAI is not configured. Add OPENAI_API_KEY to .env to enable the final AI decision.")

    news_context = {
        "available": sentiment.get("available", False),
        "sentiment": sentiment.get("sentiment"),
        "sentiment_score": sentiment.get("sentiment_score"),
        "summary": sentiment.get("summary"),
        "bullish_factors": sentiment.get("bullish_factors", []),
        "bearish_factors": sentiment.get("bearish_factors", []),
        "events": sentiment.get("events", []),
        "news_items": sentiment.get("news_items", []),
        "citations": sentiment.get("citations", []),
        "data_limitations": sentiment.get("data_limitations", []),
    }
    system = (
        "You are a disciplined crypto market research decision engine. Your task is to assess a hypothetical setup, "
        "not to give personalized financial advice. Prefer WAIT when evidence is mixed, data is incomplete, "
        "news is stale/unverified, volatility is extreme, or a valid stop/target structure cannot be made. "
        "Never claim certainty, never invent market/news facts, and never imply trades are executed. "
        "Only use the supplied Binance-derived market snapshot, indicators, baseline ML estimate, Grok news research, "
        "and ATR candidate levels. Return the required structured JSON."
    )
    user = {
        "asset": symbol,
        "timeframe": timeframe,
        "latest_market_price": price,
        "technical_indicators": indicators,
        "technical_assessment": technical,
        "experimental_ml_estimate": ml,
        "grok_live_news_research": news_context,
        "atr_reference_levels": candidate_levels,
        "minimum_required_first_target_risk_reward": min_risk_reward,
        "instructions": [
            "Choose exactly one action: LONG, SHORT or WAIT.",
            "Only provide LONG or SHORT when technical, ML and news evidence are sufficiently aligned; otherwise WAIT.",
            "For LONG ensure stop_loss < entry_zone_low < entry_zone_high < every take-profit price.",
            "For SHORT ensure every take-profit price < entry_zone_low < entry_zone_high < stop_loss.",
            "Use realistic prices close to the latest market price and the ATR reference levels; do not invent distant targets.",
            "Provide at least three ordered take-profit levels for a trade setup and make first target risk/reward at least the required minimum.",
            "For WAIT, all entry/stop values and risk_reward must be null and take_profits must be empty.",
            "Confidence is a subjective evidence-strength score from 0 to 1, not a statistical win probability.",
            "Set statistical_win_probability to null; no validated trading-strategy backtest is provided.",
            "Echo ml_probability_up exactly from experimental_ml_estimate.probability_up; use null if unavailable.",
            "Mention important uncertainty, news recency, conflicting evidence, and invalidation conditions.",
        ],
    }
    payload = {
        "input": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
        ],
        "text": {"format": {"type": "json_schema", "name": "crypto_trade_decision", "strict": True, "schema": DECISION_SCHEMA}},
        "max_output_tokens": 1800,
    }
    try:
        body = await create_response(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            payload=payload,
            timeout=settings.request_timeout_seconds,
        )
        parsed = parse_json_object(output_text_from_response(body))
        action = str(parsed.get("action", "WAIT")).upper()
        if action not in {"LONG", "SHORT", "WAIT"}:
            return _wait_decision("OpenAI returned an unsupported action; setup was rejected.")
        parsed["action"] = action
        parsed["statistical_win_probability"] = None
        parsed["ml_probability_up"] = ml.get("probability_up") if ml.get("available") else None
        try:
            parsed["confidence"] = max(0.0, min(1.0, float(parsed.get("confidence", 0))))
        except (TypeError, ValueError):
            parsed["confidence"] = 0.0
        return {
            "available": True,
            "provider": "OpenAI",
            "model": settings.openai_model,
            **parsed,
            "usage": body.get("usage", {}),
        }
    except Exception as exc:
        return _wait_decision(f"OpenAI final-decision request failed: {type(exc).__name__}: {exc}")
