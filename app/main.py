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
from app.schemas import (
    AnalysisRequest, AnalysisResult, AnalysisBatchResponse, HealthResponse,
    HistoryItem, HistoryDetail,
)
from app.services.market_data_service import get_candles, get_ticker, serialize_candles
from app.services.indicators import add_indicators, latest_indicator_values, technical_assessment
from app.services.ml_service import train_and_predict
from app.services.sentiment_service import analyze_news_sentiment
from app.services.ai_decision_service import create_final_decision
from app.services.risk_service import candidate_setups, validate_and_calculate
from app.services.history_service import (
    initialize_database, save_analysis, list_history, get_history_item, delete_history,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("crypto-ai-agent")

app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description=(
        "Multi-asset crypto research API using public Binance USD-M Futures market data, "
        "technical indicators, an experimental ML baseline, Grok live web research, and OpenAI structured assessment. "
        "No order execution or authenticated Binance trading endpoints are implemented."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173", "http://127.0.0.1:4173", "http://localhost:4173"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    initialize_database()
    logger.info("SQLite history database ready")


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(status="ok", app=settings.app_name, mode="research-only; no order execution")


@app.get("/api/v1/config/status")
async def config_status():
    return {
        "app": settings.app_name,
        "market_data": "Binance USD-M public endpoints",
        "grok": {"configured": bool(settings.xai_api_key), "model": settings.xai_model, "web_search_enabled": settings.xai_enable_web_search, "x_search_enabled": settings.xai_enable_x_search, "max_tool_turns": settings.xai_max_tool_turns},
        "openai": {"configured": bool(settings.openai_api_key), "model": settings.openai_model},
        "history": "SQLite",
        "order_execution": False,
        "default_symbols": settings.default_symbol_list,
        "default_timeframe": settings.default_timeframe,
        "news_lookback_hours": settings.news_lookback_hours,
    }


async def _analyze_one(
    symbol: str,
    timeframe: str,
    candle_limit: int,
    news_lookback_hours: int,
    news_max_items: int,
    include_grok: bool,
    include_openai: bool,
    account_equity_usdt: float | None,
    risk_per_trade_pct: float,
) -> AnalysisResult:
    analyzed_at = datetime.now(timezone.utc).isoformat()
    try:
        candles_task = get_candles(symbol, timeframe, candle_limit)
        ticker_task = get_ticker(symbol)
        candles, ticker = await asyncio.gather(candles_task, ticker_task)
        if len(candles) < 120:
            raise ValueError(f"Binance returned only {len(candles)} candles; at least 120 are needed.")

        enriched = await asyncio.to_thread(add_indicators, candles)
        indicators = latest_indicator_values(enriched)
        ml_task = asyncio.to_thread(train_and_predict, enriched)
        if include_grok:
            grok_task = analyze_news_sentiment(
                symbol, timeframe, indicators, news_lookback_hours, news_max_items
            )
            ml, sentiment = await asyncio.gather(ml_task, grok_task)
        else:
            ml = await ml_task
            sentiment = {"available": False, "message": "Grok analysis disabled for this run.", "news_items": [], "citations": []}
        technical = technical_assessment(enriched, ml)
        latest = enriched.iloc[-1]
        candle_close = float(latest["close"])
        # Use the latest public ticker trade as the decision reference; indicators remain candle-derived.
        price = float(ticker.get("last") or candle_close)
        price_source = "Binance USD-M Futures ticker last trade" if ticker.get("last") is not None else "Latest OHLCV candle close (ticker unavailable)"
        candle_time = latest["timestamp"].isoformat()
        atr = indicators.get("atr_14")
        candidate_levels = candidate_setups(price, atr)

        if include_openai:
            ai_decision = await create_final_decision(
                symbol=symbol, timeframe=timeframe, price=price,
                indicators=indicators, technical=technical, ml=ml,
                sentiment=sentiment, candidate_levels=candidate_levels,
                min_risk_reward=settings.min_risk_reward,
            )
        else:
            ai_decision = {
                "available": False, "provider": "OpenAI", "action": "WAIT", "confidence": 0.0,
                "statistical_win_probability": None,
                "setup_type": "NONE", "entry_zone_low": None, "entry_zone_high": None,
                "stop_loss": None, "take_profits": [], "risk_reward": None,
                "summary": "OpenAI final assessment was disabled for this run.",
                "bullish_factors": [], "bearish_factors": [], "invalidation": "No AI setup was generated.",
                "time_horizon": "Not available", "catalysts": [], "risk_flags": ["AI decision disabled"],
            }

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
            "ml": ml,
            "sentiment": sentiment,
            "ai_decision": ai_decision,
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
                include_grok=request.include_grok,
                include_openai=request.include_openai,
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
    limit: int = Query(default=500, ge=150, le=1000),
):
    result = await _analyze_one(
        symbol=symbol.upper(), timeframe=timeframe, candle_limit=limit,
        news_lookback_hours=settings.news_lookback_hours,
        news_max_items=settings.news_max_items,
        include_grok=True, include_openai=True,
        account_equity_usdt=None, risk_per_trade_pct=1.0,
    )
    if result.status == "error":
        raise HTTPException(status_code=502, detail=result.error)
    return result


@app.get("/api/v1/market/ticker")
async def market_ticker(symbol: str = Query(default="BTC/USDT", min_length=3, max_length=30)):
    try:
        return await get_ticker(symbol.upper())
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ticker request failed: {type(exc).__name__}: {exc}") from exc


@app.get("/api/v1/history", response_model=list[HistoryItem])
async def history(limit: int = Query(default=30, ge=1, le=200), symbol: str | None = None):
    return list_history(limit=limit, symbol=symbol)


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
