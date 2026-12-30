from __future__ import annotations

import asyncio
import logging
from app.config import settings
from app.services.history_service import (
    list_orderflow_snapshots, save_news_collection, save_orderflow_snapshot,
    save_prediction_samples,
)
from app.services.indicators import add_indicators
from app.services.market_data_service import completed_candles, get_candles, get_ticker
from app.services.news import collect_news
from app.services.orderflow.binance_orderflow_service import collect_orderflow
from app.services.orderflow.binance_orderflow_stream import start_binance_streams, stop_binance_streams
from app.services.prediction.news_impact_model import build_news_training_samples
from app.services.prediction.orderflow_prediction import build_orderflow_training_samples
from app.services.prediction.outcome_service import record_matured_outcomes

logger = logging.getLogger("crypto-ai-agent.collection")
_tasks: list[asyncio.Task] = []


async def _news_loop() -> None:
    while True:
        for symbol in settings.default_symbol_list:
            try:
                collection = await collect_news(symbol, settings.news_lookback_hours, 40)
                await asyncio.to_thread(save_news_collection, collection)
                candles = await get_candles(symbol, "15m", 1000)
                candles = completed_candles(candles, "15m")
                if len(candles) >= 220:
                    enriched = await asyncio.to_thread(add_indicators, candles)
                    samples = await asyncio.to_thread(
                        build_news_training_samples, collection.get("articles", []), enriched, symbol
                    )
                    if samples:
                        await asyncio.to_thread(save_prediction_samples, samples)
                    orderflow_snapshots = await asyncio.to_thread(list_orderflow_snapshots, symbol)
                    orderflow_samples = await asyncio.to_thread(
                        build_orderflow_training_samples, orderflow_snapshots, enriched, symbol
                    )
                    if orderflow_samples:
                        await asyncio.to_thread(save_prediction_samples, orderflow_samples)
                    await asyncio.to_thread(record_matured_outcomes, symbol, candles)
            except Exception as exc:
                logger.warning("Background news collection failed for %s (%s).", symbol, type(exc).__name__)
        await asyncio.sleep(max(60, settings.news_collection_interval_seconds))


async def _orderflow_loop() -> None:
    if not settings.binance_market_data_enabled:
        return
    while True:
        for symbol in settings.default_symbol_list:
            try:
                ticker = await get_ticker(symbol)
                price = ticker.get("last")
                if not isinstance(price, (int, float)) or price <= 0:
                    continue
                snapshot = await collect_orderflow(symbol, float(price))
                await asyncio.to_thread(save_orderflow_snapshot, snapshot)
            except Exception as exc:
                logger.warning("Background order-flow collection failed for %s (%s).", symbol, type(exc).__name__)
        await asyncio.sleep(max(10, settings.orderflow_collection_interval_seconds))


def start_background_workers() -> None:
    global _tasks
    if any(not task.done() for task in _tasks):
        return
    start_binance_streams(settings.default_symbol_list)
    _tasks = [
        asyncio.create_task(_news_loop(), name="news-collection"),
        asyncio.create_task(_orderflow_loop(), name="orderflow-collection"),
    ]


async def stop_background_workers() -> None:
    global _tasks
    for task in _tasks:
        task.cancel()
    if _tasks:
        await asyncio.gather(*_tasks, return_exceptions=True)
    _tasks = []
    await stop_binance_streams()
