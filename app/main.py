from __future__ import annotations
import asyncio
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.services.asset_registry import resolve_asset_symbol
from app.schemas import (
    AnalysisRequest, AnalysisResult, AnalysisBatchResponse, HealthResponse,
    HistoryItem, HistoryDetail, MarketImpactResponse,
)
from app.services.market_data_service import completed_candles, get_candles, get_ticker, serialize_candles
from app.services.market_impact_service import get_market_impact
from app.services.indicators import add_indicators, latest_indicator_values, technical_assessment
from app.services.ml_service import train_and_predict
from app.services.sentiment_service import analyze_news_sentiment
from app.services.ai_decision_service import create_final_decision
from app.services.risk_service import candidate_setups, validate_and_calculate
from app.services.history_service import (
    initialize_database, save_analysis, save_news_collection, save_orderflow_snapshot, save_prediction_payloads,
    save_prediction_samples, list_orderflow_snapshots, list_history, get_history_item, delete_history,
)
from app.services.background_collection import start_background_workers, stop_background_workers
from app.services.news import collect_news
from app.services.orderflow.binance_orderflow_service import collect_orderflow
from app.services.prediction.announcement_prediction import predict_announcement_impact
from app.services.prediction.ensemble_prediction import combine_predictions
from app.services.prediction.event_prediction import event_features, predict_event_sensitivity
from app.services.prediction.news_impact_model import build_news_training_samples, latest_news_features
from app.services.prediction.news_prediction import predict_news_impact
from app.services.prediction.orderflow_prediction import (
    build_orderflow_training_samples, orderflow_features, predict_orderflow,
)
from app.services.prediction.outcome_service import performance_summary, record_matured_outcomes
from app.services.prediction.technical_prediction import HORIZONS, predict_technical_horizons

logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("crypto-ai-agent")

app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description=(
        "Multi-asset crypto research API using public Binance USD-M Futures market data, "
        "independent public news sources, local sentiment and price-impact models, and optional Grok assessment. "
        "The independent news scan does not call Grok or send its collected articles to Grok. "
        "No order execution or authenticated Binance trading endpoints are implemented."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    initialize_database()
    start_background_workers()
    logger.info("SQLite history database ready")


@app.on_event("shutdown")
async def shutdown_event():
    await stop_background_workers()


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(status="ok", app=settings.app_name, mode="research-only; no order execution")


@app.get("/api/v1/config/status")
async def config_status():
    return {
        "app": settings.app_name,
        "market_data": "Binance USD-M public endpoints",
        "grok": {
            "configured": bool(settings.xai_api_key), "model": settings.xai_model,
            "endpoint": "https://api.x.ai/v1/responses",
            "web_search_enabled": settings.xai_enable_web_search,
            "x_search_enabled": settings.xai_enable_x_search,
            "max_tool_turns": settings.xai_max_tool_turns,
            "access_note": "xAI API key required; API usage is billed separately from a ChatGPT subscription.",
        },
        "sentiment": {
            "default": "Free local VADER lexicon",
            "finbert_enabled": settings.finbert_enabled,
            "finbert_access_note": "Optional open-source model; requires requirements-ml.txt and a model download.",
        },
        "news_sources": {
            "cryptopanic": {"enabled": settings.cryptopanic_enabled, "configured": bool(settings.cryptopanic_api_key)},
            "coinmarketcal": {"enabled": settings.coinmarketcal_enabled, "configured": bool(settings.coinmarketcal_api_key)},
            "binance_announcements": {"enabled": True, "access": "free public page adapter"},
            "gdelt": {"enabled": True, "access": "free public search API"},
            "rss": {
                "enabled": True,
                "access": "free public feeds",
                "sources": ["CoinDesk", "Cointelegraph", "Decrypt", "The Block", "CryptoSlate"],
            },
            "sec": {"enabled": True, "access": "free official RSS"},
            "federal_reserve": {"enabled": True, "access": "free official RSS"},
            "alternative_me": {"enabled": True, "access": "free broad-market index"},
            "defillama": {"enabled": True, "access": "free public network TVL endpoint"},
        },
        "orderflow": {
            "binance_public": settings.binance_market_data_enabled,
            "coinglass": {"enabled": settings.coinglass_enabled, "configured": bool(settings.coinglass_api_key)},
        },
        "history": "SQLite",
        "order_execution": False,
        "default_symbols": settings.default_symbol_list,
        "default_timeframe": settings.default_timeframe,
        "news_lookback_hours": settings.news_lookback_hours,
        "provider_access": {
            "free": [
                "Binance public market data",
                "RSS feeds (CoinDesk, Cointelegraph, Decrypt, The Block, CryptoSlate)",
                "GDELT public news search",
                "SEC and Federal Reserve public RSS",
                "Alternative.me Fear & Greed index",
                "DefiLlama public network TVL",
                "Local VADER text sentiment",
            ],
            "optional_api_keys": [
                "CryptoPanic and CoinMarketCal are disabled by default; enabling them requires provider keys, and plans/pricing vary.",
                "CoinGlass is disabled by default and requires provider key/plan access.",
            ],
            "paid_required": [
                "Grok final AI research/decision requires xAI API access and may incur API usage charges.",
            ],
        },
        "asset_alias_registry": "Built-in names and aliases; extend with ASSET_ALIASES_JSON in .env.",
    }


def _grok_usage_summary(*requests: dict[str, Any] | None) -> dict[str, Any]:
    labels = ("News research", "Final decision")
    records = [
        {"request_type": labels[index] if index < len(labels) else "Grok request", **record}
        for index, record in enumerate(requests)
        if isinstance(record, dict)
    ]
    numeric_fields = ("input_tokens", "output_tokens", "total_tokens", "provider_reported_cost_usd")
    totals: dict[str, Any] = {}
    for field in numeric_fields:
        values = [record[field] for record in records if isinstance(record.get(field), (int, float))]
        totals[field] = sum(values) if values else None
    totals["requests"] = records
    totals["request_count"] = sum(1 for record in records if int(record.get("attempts") or 0) > 0)
    totals["monitored_operations"] = len(records)
    totals["attempt_count"] = sum(int(record.get("attempts") or 0) for record in records)
    totals["model"] = settings.xai_model
    totals["request_duration_ms"] = round(sum(
        float(record.get("request_duration_ms") or 0) for record in records
    ), 2)
    return totals


async def _analyze_one(
    symbol: str,
    timeframe: str,
    candle_limit: int,
    news_lookback_hours: int,
    news_max_items: int,
    account_equity_usdt: float | None,
    risk_per_trade_pct: float,
) -> AnalysisResult:
    analyzed_at = datetime.now(timezone.utc).isoformat()
    try:
        ticker_task = get_ticker(symbol)
        analysis_timeframes = list(dict.fromkeys([timeframe, "15m", "1h", "4h"]))
        timeframes = list(dict.fromkeys([*analysis_timeframes, *HORIZONS]))
        candles_tasks = [get_candles(symbol, frame, candle_limit) for frame in timeframes]
        market_results = await asyncio.gather(ticker_task, *candles_tasks, return_exceptions=True)
        ticker = market_results[0]
        if isinstance(ticker, Exception):
            raise ticker
        candles_by_timeframe: dict[str, Any] = {}
        timeframe_errors: dict[str, str] = {}
        for frame, result in zip(timeframes, market_results[1:]):
            if isinstance(result, Exception):
                timeframe_errors[frame] = f"{type(result).__name__}: {result}"
            elif len(completed_candles(result, frame)) < 220:
                timeframe_errors[frame] = f"Only {len(result)} candles returned; at least 220 are required for multi-timeframe indicators."
            else:
                candles_by_timeframe[frame] = completed_candles(result, frame)
        if timeframe not in candles_by_timeframe:
            raise ValueError(f"Binance candle request failed for {timeframe}: {timeframe_errors.get(timeframe, 'unknown error')}")
        candles = candles_by_timeframe[timeframe]
        if len(candles) < 120:
            raise ValueError(f"Binance returned only {len(candles)} candles; at least 120 are needed.")

        enriched_frames = await asyncio.gather(*(
            asyncio.to_thread(add_indicators, frame_data)
            for frame_data in candles_by_timeframe.values()
        ))
        enriched_by_timeframe = dict(zip(candles_by_timeframe.keys(), enriched_frames))
        enriched = enriched_by_timeframe[timeframe]
        indicators = latest_indicator_values(enriched)
        ml_task = asyncio.to_thread(train_and_predict, enriched)
        technical_predictions_task = asyncio.to_thread(
            predict_technical_horizons, enriched_by_timeframe
        )
        grok_task = analyze_news_sentiment(
            symbol, timeframe, indicators, news_lookback_hours, news_max_items
        )
        news_collection_task = collect_news(symbol, news_lookback_hours, max(news_max_items, 20))
        ml, technical_predictions, sentiment, news_collection = await asyncio.gather(
            ml_task, technical_predictions_task, grok_task, news_collection_task
        )
        try:
            await asyncio.to_thread(save_news_collection, news_collection)
            samples = await asyncio.to_thread(
                build_news_training_samples,
                news_collection.get("articles", []),
                enriched_by_timeframe.get("15m", enriched),
                symbol,
            )
            if samples:
                await asyncio.to_thread(save_prediction_samples, samples)
            news_collection["training_samples_added"] = len(samples)
        except Exception as persistence_error:
            logger.exception("Could not persist news intelligence for %s", symbol)
            news_collection["persistence_error"] = (
                f"News data or outcome labels could not be persisted ({type(persistence_error).__name__})."
            )
        technical = technical_assessment(enriched, ml)
        technical_by_timeframe = {}
        for frame, enriched_frame in enriched_by_timeframe.items():
            frame_ml = ml if frame == timeframe else {}
            technical_by_timeframe[frame] = {
                "indicators": latest_indicator_values(enriched_frame),
                "assessment": technical_assessment(enriched_frame, frame_ml),
            }
        technical_15m = technical_by_timeframe.get("15m", {"indicators": {}, "assessment": {}})
        latest = enriched.iloc[-1]
        candle_close = float(latest["close"])
        # Use the latest public ticker trade as the decision reference; indicators remain candle-derived.
        price = float(ticker.get("last") or candle_close)
        price_source = "Binance USD-M Futures ticker last trade" if ticker.get("last") is not None else "Latest OHLCV candle close (ticker unavailable)"
        candle_time = latest["timestamp"].isoformat()
        atr = indicators.get("atr_14")
        candidate_levels = candidate_setups(price, atr)
        orderflow = await collect_orderflow(symbol, price)
        try:
            await asyncio.to_thread(save_orderflow_snapshot, orderflow)
        except Exception as persistence_error:
            logger.exception("Could not persist order-flow snapshot for %s", symbol)
            orderflow["persistence_error"] = f"Order-flow snapshot could not be persisted ({type(persistence_error).__name__})."

        collected_articles = news_collection.get("articles", [])
        news_predictions = await asyncio.to_thread(predict_news_impact, symbol, collected_articles, indicators)
        announcement_articles = [
            item for item in collected_articles if item.get("source_id") == "binance_announcements"
        ]
        event_articles = [item for item in collected_articles if item.get("source_id") == "coinmarketcal"]
        announcement_features = latest_news_features(announcement_articles, indicators)
        event_model_features = event_features(event_articles)
        announcement_predictions = await asyncio.to_thread(
            predict_announcement_impact, symbol, announcement_features
        )
        event_predictions = await asyncio.to_thread(
            predict_event_sensitivity, symbol, event_model_features
        )
        try:
            orderflow_snapshots = await asyncio.to_thread(list_orderflow_snapshots, symbol)
            orderflow_samples = await asyncio.to_thread(
                build_orderflow_training_samples,
                orderflow_snapshots,
                enriched_by_timeframe.get("15m", enriched),
                symbol,
            )
            if orderflow_samples:
                await asyncio.to_thread(save_prediction_samples, orderflow_samples)
        except Exception as persistence_error:
            logger.exception("Could not build historical order-flow samples for %s", symbol)
            orderflow["training_data_warning"] = (
                f"Historical order-flow samples could not be prepared ({type(persistence_error).__name__})."
            )
        flow_model_features = orderflow_features(orderflow)
        orderflow_predictions = await asyncio.to_thread(
            predict_orderflow, symbol, flow_model_features
        )
        prediction_models = {
            "news": news_predictions,
            "announcement": announcement_predictions,
            "event": event_predictions,
            "orderflow": orderflow_predictions,
            "technical": technical_predictions,
        }
        ensemble = combine_predictions(prediction_models)
        prediction_center = {
            "models": prediction_models,
            "ensemble": ensemble,
        }
        try:
            await asyncio.to_thread(save_prediction_payloads, symbol, "15m", analyzed_at, price, prediction_center)
            await asyncio.to_thread(record_matured_outcomes, symbol, enriched_by_timeframe)
        except Exception as persistence_error:
            logger.exception("Could not persist predictions for %s", symbol)
            prediction_center["persistence_warning"] = (
                f"Prediction outputs could not be persisted ({type(persistence_error).__name__})."
            )
        orderflow["ml_prediction"] = orderflow_predictions

        ohlcv_context = {
            frame: serialize_candles(enriched_frame, 24)
            for frame, enriched_frame in enriched_by_timeframe.items()
        }
        if timeframe_errors:
            sentiment = {
                **sentiment,
                "data_limitations": list(sentiment.get("data_limitations") or [])
                + [f"OHLCV unavailable for {frame}: {error}" for frame, error in timeframe_errors.items()],
            }
        ai_decision = await create_final_decision(
            symbol=symbol, timeframe=timeframe, price=price,
            indicators=technical_15m["indicators"],
            technical=technical_15m["assessment"], ml=ml,
            sentiment=sentiment, candidate_levels=candidate_levels,
            min_risk_reward=settings.min_risk_reward,
            analyzed_at=analyzed_at,
            technical_by_timeframe=technical_by_timeframe,
            ohlcv_context=ohlcv_context,
            orderflow=orderflow,
            prediction_models=prediction_models,
            prediction_ensemble=ensemble,
        )

        ai_decision, risk_sizing = validate_and_calculate(
            ai_decision, price, account_equity_usdt, risk_per_trade_pct, settings.min_risk_reward, atr
        )
        result_payload: dict[str, Any] = {
            "status": "ok",
            "symbol": symbol,
            "timeframe": timeframe,
            "analyzed_at_utc": analyzed_at,
            "latest_price": price,
            "market_price_source": price_source,
            "price_change_24h_pct": ticker.get("percentage"),
            "ticker": ticker,
            "candle_time_utc": candle_time,
            "candles": serialize_candles(enriched, 160),
            "indicators": indicators,
            "technical": {**technical, "atr_candidate_levels": candidate_levels},
            "technical_by_timeframe": technical_by_timeframe,
            "ml": ml,
            "sentiment": sentiment,
            "news_collection": news_collection,
            "orderflow": orderflow,
            "predictions": prediction_center,
            "ai_decision": ai_decision,
            "risk_validation": ai_decision.get("risk_validation"),
            "grok_usage": _grok_usage_summary(
                sentiment.get("usage_monitor"),
                ai_decision.get("usage_monitor"),
            ),
            "risk_sizing": risk_sizing,
            "disclaimer": (
                "Research output only, not financial advice. AI confidence and calibrated next-candle direction "
                "are not win probabilities. No trade is executed."
            ),
        }
        history_id = save_analysis(result_payload)
        result_payload["id"] = history_id
        return AnalysisResult.model_validate(result_payload)
    except Exception as exc:
        logger.exception("Analysis failed for %s", symbol)
        return AnalysisResult(
            status="error", symbol=symbol, timeframe=timeframe, analyzed_at_utc=analyzed_at,
            error=f"{type(exc).__name__}: {exc}",
        )


@app.post("/api/v1/analyze", response_model=AnalysisBatchResponse)
async def analyze(request: AnalysisRequest):
    if len(request.symbols) > settings.max_analysis_symbols:
        raise HTTPException(status_code=422, detail=f"Maximum {settings.max_analysis_symbols} symbols per request.")
    semaphore = asyncio.Semaphore(3)

    async def limited(symbol: str):
        async with semaphore:
            return await _analyze_one(
                symbol=symbol,
                timeframe=request.timeframe,
                candle_limit=request.candle_limit,
                news_lookback_hours=request.news_lookback_hours,
                news_max_items=request.news_max_items,
                account_equity_usdt=request.account_equity_usdt,
                risk_per_trade_pct=request.risk_per_trade_pct,
            )

    results = await asyncio.gather(*(limited(symbol) for symbol in request.symbols))
    failures = [{"symbol": x.symbol, "error": x.error or "Unknown error"} for x in results if x.status == "error"]
    return AnalysisBatchResponse(
        request_id=str(uuid.uuid4()),
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        results=results,
        failures=failures,
    )


# Backwards-compatible GET endpoint retained from the uploaded starter project.
@app.get("/api/v1/analyze", response_model=AnalysisResult)
async def analyze_single(
    symbol: str = Query(default="BTC/USDT", min_length=3, max_length=30),
    timeframe: str = Query(default="15m"),
    limit: int = Query(default=500, ge=220, le=1000),
):
    result = await _analyze_one(
        symbol=symbol.upper(), timeframe=timeframe, candle_limit=limit,
        news_lookback_hours=settings.news_lookback_hours,
        news_max_items=settings.news_max_items,
        account_equity_usdt=None, risk_per_trade_pct=1.0,
    )
    if result.status == "error":
        raise HTTPException(status_code=502, detail=result.error)
    return result


@app.get("/api/v1/market/ticker")
async def market_ticker(symbol: str = Query(default="BTC/USDT", min_length=3, max_length=30)):
    try:
        return await get_ticker(resolve_asset_symbol(symbol))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ticker request failed: {type(exc).__name__}: {exc}") from exc


@app.get("/api/v1/news/scan")
async def news_scan(
    asset: str = Query(min_length=2, max_length=64),
    lookback_hours: int = Query(default=72, ge=1, le=168),
    limit: int = Query(default=40, ge=1, le=40),
):
    try:
        symbol = resolve_asset_symbol(asset)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    collection = await collect_news(symbol, lookback_hours, limit)
    try:
        await asyncio.to_thread(save_news_collection, collection)
    except Exception as exc:
        logger.exception("Could not persist independent news scan for %s", symbol)
        collection["persistence_error"] = f"News history could not be saved ({type(exc).__name__})."
    try:
        candles = await get_candles(symbol, "15m", settings.default_candle_limit)
        candles = completed_candles(candles, "15m")
        if len(candles) < 220:
            raise ValueError(f"Only {len(candles)} completed candles are available; 220 are required.")
        enriched = await asyncio.to_thread(add_indicators, candles)
        indicators = latest_indicator_values(enriched)
        collection["technical_ml"] = await asyncio.to_thread(train_and_predict, enriched)
        collection["technical_horizons"] = await asyncio.to_thread(
            predict_technical_horizons, enriched,
        )
        samples = await asyncio.to_thread(
            build_news_training_samples, collection.get("articles", []), enriched, symbol,
        )
        if samples:
            await asyncio.to_thread(save_prediction_samples, samples)
        collection["news_ml"] = await asyncio.to_thread(
            predict_news_impact, symbol, collection.get("articles", []), indicators,
        )
        collection["impact_prediction"] = collection["news_ml"]
        collection["training_samples_added"] = len(samples)
    except Exception as exc:
        logger.exception("Independent ML scan failed for %s", symbol)
        collection["ml_error"] = f"Local ML analysis unavailable ({type(exc).__name__})."
    return collection


@app.get("/api/v1/market-impact/{asset}", response_model=MarketImpactResponse)
async def market_impact(
    asset: str,
    lookback_hours: int = Query(default=72, ge=1, le=168),
    limit: int = Query(default=40, ge=1, le=40),
):
    try:
        symbol = resolve_asset_symbol(asset)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        return await get_market_impact(symbol, lookback_hours, limit)
    except Exception as exc:
        logger.exception("Market-impact analysis failed for %s", symbol)
        raise HTTPException(
            status_code=502,
            detail=f"Market-impact analysis failed ({type(exc).__name__}).",
        ) from exc


@app.get("/api/v1/history", response_model=list[HistoryItem])
async def history(limit: int = Query(default=30, ge=1, le=200), symbol: str | None = None):
    return list_history(limit=limit, symbol=symbol)


@app.get("/api/v1/predictions/outcomes")
async def prediction_outcomes(symbol: str | None = Query(default=None, min_length=3, max_length=24), limit: int = Query(default=100, ge=1, le=500)):
    return performance_summary(symbol, limit)


@app.get("/api/v1/history/{item_id}", response_model=HistoryDetail)
async def history_detail(item_id: int):
    item = get_history_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Analysis history item not found.")
    return item


@app.delete("/api/v1/history/{item_id}")
async def remove_history_item(item_id: int):
    removed = delete_history(item_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Analysis history item not found.")
    return {"deleted": removed}


@app.delete("/api/v1/history")
async def clear_history():
    return {"deleted": delete_history()}


# Serve the built React app from FastAPI after `build_frontend.bat` has been run.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="frontend-assets")


@app.get("/{full_path:path}", include_in_schema=False)
async def frontend_routes(full_path: str):
    if full_path.startswith(("api/", "docs", "redoc", "openapi.json", "health")):
        raise HTTPException(status_code=404, detail="Not Found")
    index_file = FRONTEND_DIST / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    raise HTTPException(status_code=404, detail="React frontend is not built yet. Run build_frontend.bat or npm run dev in frontend/.")
