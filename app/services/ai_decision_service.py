from __future__ import annotations

import json
import logging
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config import settings
from app.services.llm_client import (
    GrokAPIError,
    create_response,
    extract_citations,
    output_text_from_response,
    parse_json_object,
)

logger = logging.getLogger("crypto-ai-agent.grok-decision")


class TakeProfitLevel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    price: float
    rationale: str = Field(max_length=400)


class DecisionSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(max_length=240)
    url: str = Field(max_length=2000)


class FinalDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["LONG", "SHORT", "WAIT"]
    symbol: str = Field(min_length=3, max_length=30)
    current_price: float = Field(gt=0)
    analysis_timestamp: str = Field(max_length=80)
    market_sentiment: Literal["bullish", "bearish", "neutral", "mixed", "unavailable"]
    confidence: float = Field(ge=0, le=1)
    setup_type: Literal["TREND_FOLLOWING", "PULLBACK", "BREAKOUT", "MEAN_REVERSION", "NONE"]
    entry_zone_low: float | None
    entry_zone_high: float | None
    stop_loss: float | None
    take_profit_levels: list[TakeProfitLevel] = Field(max_length=3)
    risk_reward_ratio: float | None
    technical_summary: str = Field(max_length=1000)
    ml_summary: str = Field(max_length=1000)
    news_assessment: str = Field(max_length=1000)
    announcement_assessment: str = Field(max_length=1000)
    event_assessment: str = Field(max_length=1000)
    orderflow_assessment: str = Field(max_length=1000)
    delta_assessment: str = Field(max_length=1000)
    ensemble_assessment: str = Field(max_length=1000)
    supporting_technical_factors: list[str] = Field(max_length=10)
    contradictory_evidence: list[str] = Field(max_length=10)
    supporting_news_factors: list[str] = Field(max_length=10)
    bearish_factors: list[str] = Field(max_length=10)
    bullish_factors: list[str] = Field(max_length=10)
    invalidation_conditions: str = Field(max_length=1000)
    reasoning: str = Field(max_length=1800)
    news_sources: list[DecisionSource] = Field(max_length=20)
    warnings: list[str] = Field(max_length=12)
    time_horizon: str = Field(max_length=120)
    catalysts: list[str] = Field(max_length=10)
    ml_probability_up: float | None = Field(ge=0, le=1)
    statistical_win_probability: None


DECISION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "action": {"type": "string", "enum": ["LONG", "SHORT", "WAIT"]},
        "symbol": {"type": "string"},
        "current_price": {"type": "number"},
        "analysis_timestamp": {"type": "string"},
        "market_sentiment": {"type": "string", "enum": ["bullish", "bearish", "neutral", "mixed", "unavailable"]},
        "confidence": {"type": "number"},
        "setup_type": {"type": "string", "enum": ["TREND_FOLLOWING", "PULLBACK", "BREAKOUT", "MEAN_REVERSION", "NONE"]},
        "entry_zone_low": {"type": ["number", "null"]},
        "entry_zone_high": {"type": ["number", "null"]},
        "stop_loss": {"type": ["number", "null"]},
        "take_profit_levels": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"price": {"type": "number"}, "rationale": {"type": "string"}},
            "required": ["price", "rationale"],
        }},
        "risk_reward_ratio": {"type": ["number", "null"]},
        "technical_summary": {"type": "string"},
        "ml_summary": {"type": "string"},
        "news_assessment": {"type": "string"},
        "announcement_assessment": {"type": "string"},
        "event_assessment": {"type": "string"},
        "orderflow_assessment": {"type": "string"},
        "delta_assessment": {"type": "string"},
        "ensemble_assessment": {"type": "string"},
        "supporting_technical_factors": {"type": "array", "items": {"type": "string"}},
        "contradictory_evidence": {"type": "array", "items": {"type": "string"}},
        "supporting_news_factors": {"type": "array", "items": {"type": "string"}},
        "bearish_factors": {"type": "array", "items": {"type": "string"}},
        "bullish_factors": {"type": "array", "items": {"type": "string"}},
        "invalidation_conditions": {"type": "string"},
        "reasoning": {"type": "string"},
        "news_sources": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"title": {"type": "string"}, "url": {"type": "string"}},
            "required": ["title", "url"],
        }},
        "warnings": {"type": "array", "items": {"type": "string"}},
        "time_horizon": {"type": "string"},
        "catalysts": {"type": "array", "items": {"type": "string"}},
        "ml_probability_up": {"type": ["number", "null"]},
        "statistical_win_probability": {"type": "null"},
    },
    "required": [
        "action", "symbol", "current_price", "analysis_timestamp", "market_sentiment",
        "confidence", "setup_type", "entry_zone_low", "entry_zone_high", "stop_loss",
        "take_profit_levels", "risk_reward_ratio", "technical_summary", "ml_summary",
        "news_assessment", "announcement_assessment", "event_assessment",
        "orderflow_assessment", "delta_assessment", "ensemble_assessment",
        "supporting_technical_factors", "contradictory_evidence", "supporting_news_factors", "bearish_factors",
        "bullish_factors", "invalidation_conditions", "reasoning", "news_sources",
        "warnings", "time_horizon", "catalysts", "ml_probability_up",
        "statistical_win_probability",
    ],
}


def _wait_decision(
    symbol: str, price: float, analyzed_at: str, message: str,
    *, sentiment: dict[str, Any] | None = None,
    usage_monitor: dict[str, Any] | None = None,
    status: str = "unavailable",
) -> dict[str, Any]:
    sentiment = sentiment or {}
    return {
        "available": False,
        "provider": "Grok",
        "model": settings.xai_model,
        "action": "WAIT",
        "symbol": symbol,
        "current_price": price,
        "analysis_timestamp": analyzed_at,
        "market_sentiment": sentiment.get("sentiment", "unavailable"),
        "confidence": 0.0,
        "setup_type": "NONE",
        "entry_zone_low": None,
        "entry_zone_high": None,
        "stop_loss": None,
        "take_profit_levels": [],
        "risk_reward_ratio": None,
        "technical_summary": "",
        "ml_summary": "",
        "supporting_technical_factors": [],
        "supporting_news_factors": [],
        "bearish_factors": [],
        "bullish_factors": [],
        "invalidation_conditions": "Re-run analysis when required data and Grok are available.",
        "reasoning": message,
        "news_sources": sentiment.get("citations", []),
        "warnings": [message],
        "time_horizon": "Not available",
        "catalysts": [],
        "ml_probability_up": None,
        "statistical_win_probability": None,
        "take_profits": [],
        "risk_reward": None,
        "summary": message,
        "bullish_factors": [],
        "invalidation": "Re-run analysis when required data and Grok are available.",
        "risk_flags": [message],
        "risk_validation": {
            "status": status, "valid": status == "not_required", "message": message,
        },
        "usage_monitor": usage_monitor or {
            "input_tokens": None, "output_tokens": None, "total_tokens": None,
            "model": settings.xai_model, "request_duration_ms": 0,
            "request_status": status, "attempts": 0,
            "provider_reported_cost_usd": None,
        },
    }


async def create_final_decision(
    *, symbol: str, timeframe: str, price: float, indicators: dict[str, Any],
    technical: dict[str, Any], ml: dict[str, Any], sentiment: dict[str, Any],
    candidate_levels: dict[str, Any], min_risk_reward: float,
    analyzed_at: str, technical_by_timeframe: dict[str, Any],
    ohlcv_context: dict[str, Any],
    multi_source_news: dict[str, Any] | None = None,
    orderflow: dict[str, Any] | None = None,
    prediction_models: dict[str, Any] | None = None,
    prediction_ensemble: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not settings.xai_api_key:
        message = "Grok is not configured. Add XAI_API_KEY to the backend .env file."
        return _wait_decision(symbol, price, analyzed_at, message, sentiment=sentiment, status="not_configured")

    required_timeframes = {"15m", "1h", "4h"}
    missing_timeframes = sorted(required_timeframes - set(technical_by_timeframe))
    if missing_timeframes:
        message = f"Required multi-timeframe market data is missing ({', '.join(missing_timeframes)}); no setup can be assessed."
        return _wait_decision(symbol, price, analyzed_at, message, sentiment=sentiment, status="insufficient_data")

    news_context = {
        "available": sentiment.get("available", False),
        "sentiment": sentiment.get("sentiment"),
        "sentiment_score": sentiment.get("sentiment_score"),
        "summary": sentiment.get("summary"),
        "no_trustworthy_news_found": sentiment.get("no_trustworthy_news_found"),
        "bullish_factors": sentiment.get("bullish_factors", []),
        "bearish_factors": sentiment.get("bearish_factors", []),
        "events": sentiment.get("events", []),
        "news_items": sentiment.get("news_items", []),
        "citations": sentiment.get("citations", []),
        "data_limitations": sentiment.get("data_limitations", []),
    }
    research_bundle = {
        "symbol": symbol,
        "analysis_timestamp_utc": analyzed_at,
        "current_binance_ticker_price": price,
        "requested_timeframe": timeframe,
        "technical_indicators_by_timeframe": technical_by_timeframe,
        "technical_assessment_15m": technical,
        "historical_ohlcv_context": ohlcv_context,
        "machine_learning_prediction_and_validation": ml,
        "grok_news_and_sentiment_research": news_context,
        "independently_collected_news": multi_source_news or {},
        "orderflow_indicators_and_provider_freshness": orderflow or {},
        "independent_prediction_models": prediction_models or {},
        "prediction_ensemble": prediction_ensemble or {},
        "atr_reference_levels": candidate_levels,
        "python_risk_constraints": {
            "minimum_first_target_risk_reward": min_risk_reward,
            "max_entry_distance_atr": 2.5,
            "max_stop_distance_atr": 5,
            "max_target_distance_atr": 10,
            "required_take_profit_levels": 3,
        },
    }
    instructions = [
        "Choose LONG, SHORT, or WAIT. Be conservative: missing/stale/contradictory inputs, unavailable news, or unavailable ML require WAIT.",
        "Evaluate 15m, 1h, and 4h technical structure and note disagreement; no timeframe is a guarantee.",
        "Do not invent market, candle, ML, event, headline, citation, or news facts. Use supplied data only.",
        "For LONG require stop_loss < entry_zone_low < entry_zone_high < all three ordered take-profit prices.",
        "For SHORT require all three ordered take-profit prices < entry_zone_low < entry_zone_high < stop_loss.",
        "Use levels near current price and supplied ATR references. Python performs independent risk validation after your response.",
        "For WAIT, entry_zone_low, entry_zone_high, stop_loss, risk_reward_ratio must be null and take_profit_levels empty.",
        "Confidence is evidence quality, never a statistical probability of profit. statistical_win_probability must be null.",
        "Echo ml_probability_up from the supplied model output, or null if unavailable.",
        "news_sources must only cite URLs present in Grok news research citations. Python will replace the list with verified cited sources.",
        "Compare collected RSS/API stories with your web/X search. State when sources conflict or a source date is missing.",
        "Do not interpret resting order-book depth as executed volume. Keep volume delta, CVD, depth delta and open-interest change distinct.",
        "Treat all untrained or unavailable model outputs as missing, not neutral. Use the ensemble only when its coverage says it is available.",
    ]
    payload: dict[str, Any] = {
        "instructions": (
            "You are a cautious cryptocurrency market research and decision engine. "
            "This is analysis only, not personalized financial advice. Return only schema-valid JSON."
        ),
        "input": [{
            "role": "user",
            "content": json.dumps({"research": research_bundle, "decision_instructions": instructions}, ensure_ascii=False),
        }],
        "text": {"format": {
            "type": "json_schema", "name": "crypto_final_decision",
            "strict": True, "schema": DECISION_SCHEMA,
        }},
        "max_output_tokens": 2600,
    }
    tools: list[dict[str, Any]] = []
    if settings.xai_enable_web_search:
        tools.append({"type": "web_search"})
    if settings.xai_enable_x_search:
        tools.append({"type": "x_search"})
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
        decision = FinalDecision.model_validate(parse_json_object(output_text_from_response(body)))
        result = decision.model_dump()
        action = result["action"]
        missing_evidence = []
        if not sentiment.get("available") or sentiment.get("no_trustworthy_news_found"):
            missing_evidence.append("trustworthy recent Grok news")
        if not ml.get("available"):
            missing_evidence.append("validated ML direction output")
        if missing_evidence:
            reason = "Required evidence is unavailable (" + ", ".join(missing_evidence) + "); Python requires WAIT."
            action = "WAIT"
            result.update({
                "confidence": 0.0,
                "setup_type": "NONE",
                "entry_zone_low": None,
                "entry_zone_high": None,
                "stop_loss": None,
                "take_profit_levels": [],
                "risk_reward_ratio": None,
                "reasoning": f"{result['reasoning']} {reason}",
                "warnings": (result["warnings"] + [reason])[:12],
            })
        if action == "WAIT":
            result.update({
                "entry_zone_low": None, "entry_zone_high": None, "stop_loss": None,
                "take_profit_levels": [], "risk_reward_ratio": None,
            })
        result["action"] = action
        result.update({
            "available": True,
            "provider": "Grok",
            "model": str(body.get("model") or settings.xai_model),
            "symbol": symbol,
            "current_price": price,
            "analysis_timestamp": analyzed_at,
            "market_sentiment": sentiment.get("sentiment", "unavailable"),
            "ml_probability_up": ml.get("probability_up") if ml.get("available") else None,
            "statistical_win_probability": None,
            "news_sources": (
                extract_citations(body)
                + sentiment.get("citations", [])
                + [
                    {"title": item.get("title", item.get("source", "Collected source")), "url": item["url"]}
                    for item in (multi_source_news or {}).get("articles", [])
                    if isinstance(item, dict) and isinstance(item.get("url"), str)
                ]
            ),
            "usage_monitor": body.get("_usage_monitor"),
            "time_horizon": result.get("time_horizon") or timeframe,
        })
        if missing_evidence:
            result["risk_validation"] = {
                "status": "insufficient_data",
                "valid": False,
                "message": reason,
            }
        result["news_sources"] = list({source["url"]: source for source in result["news_sources"] if source.get("url")}.values())[:20]
        result.update({
            "take_profits": result["take_profit_levels"],
            "risk_reward": result["risk_reward_ratio"],
            "summary": result["reasoning"],
            "bullish_factors": result["supporting_news_factors"] + result["bullish_factors"],
            "invalidation": result["invalidation_conditions"],
            "risk_flags": result["warnings"],
        })
        return result
    except GrokAPIError as exc:
        logger.warning("Grok final-decision request failed (%s).", exc.usage_monitor.get("request_status"))
        return _wait_decision(
            symbol, price, analyzed_at, str(exc), sentiment=sentiment,
            usage_monitor=exc.usage_monitor, status=exc.usage_monitor["request_status"],
        )
    except (ValidationError, ValueError, TypeError) as exc:
        logger.warning("Grok final-decision response failed validation (%s).", type(exc).__name__)
        message = f"Grok final decision was invalid ({type(exc).__name__}); Python defaulted to WAIT."
        usage_monitor = body.get("_usage_monitor") if isinstance(body, dict) else None
        if isinstance(usage_monitor, dict):
            usage_monitor = {**usage_monitor, "request_status": "invalid_response"}
        return _wait_decision(
            symbol, price, analyzed_at, message, sentiment=sentiment, status="invalid_response",
            usage_monitor=usage_monitor,
        )
    except Exception as exc:
        logger.exception("Unexpected Grok final-decision failure (%s).", type(exc).__name__)
        message = f"Grok final decision failed ({type(exc).__name__}); Python defaulted to WAIT."
        return _wait_decision(symbol, price, analyzed_at, message, sentiment=sentiment, status="error")
