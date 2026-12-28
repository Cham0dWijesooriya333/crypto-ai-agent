import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app import main
from app.config import settings
from app.services.indicators import add_indicators
from app.services.ml_service import train_and_predict
from app.services import market_data_service
from app.services.ai_decision_service import create_final_decision
from app.services.risk_service import validate_and_calculate
from app.services import history_service
from app.services.llm_client import parse_json_object, extract_citations
from app.services.sentiment_service import analyze_news_sentiment


class RiskValidationTests(unittest.TestCase):
    def test_valid_long_setup_and_position_size(self):
        decision = {
            "action": "LONG", "entry_zone_low": 99, "entry_zone_high": 101,
            "stop_loss": 90,
            "take_profits": [
                {"price": 120, "rationale": "TP1"},
                {"price": 130, "rationale": "TP2"},
                {"price": 140, "rationale": "TP3"},
            ],
            "risk_flags": [], "summary": "Test setup",
        }
        result, sizing = validate_and_calculate(decision, 100, 500, 1, 1.5, 10)
        self.assertEqual(result["action"], "LONG")
        self.assertAlmostEqual(result["risk_reward"], 2.0, places=2)
        self.assertAlmostEqual(sizing["risk_amount_usdt"], 5.0)
        self.assertGreater(sizing["estimated_quantity_base_asset"], 0)

    def test_valid_setup_explains_sizing_when_equity_is_unavailable(self):
        decision = {
            "action": "LONG", "entry_zone_low": 99, "entry_zone_high": 101,
            "stop_loss": 90,
            "take_profits": [{"price": 120}, {"price": 130}, {"price": 140}],
            "risk_flags": [], "summary": "Test setup",
        }
        result, sizing = validate_and_calculate(decision, 100, None, 1, 1.5, 10)
        self.assertEqual(result["action"], "LONG")
        self.assertFalse(sizing["available"])
        self.assertEqual(sizing["risk_per_trade_pct"], 1)

    def test_invalid_long_levels_are_rejected(self):
        decision = {
            "action": "LONG", "entry_zone_low": 99, "entry_zone_high": 101,
            "stop_loss": 105,
            "take_profits": [{"price": 120}, {"price": 130}, {"price": 140}],
            "risk_flags": [], "summary": "Test setup",
        }
        result, sizing = validate_and_calculate(decision, 100, None, 1, 1.5, 10)
        self.assertEqual(result["action"], "WAIT")
        self.assertIsNone(result["entry_zone_low"])
        self.assertEqual(sizing, {})

    def test_wait_decision_has_no_levels(self):
        decision = {"action": "WAIT", "entry_zone_low": 10, "take_profits": [{"price": 12}]}
        result, _ = validate_and_calculate(decision, 11, None, 1, 1.5, 1)
        self.assertEqual(result["action"], "WAIT")
        self.assertIsNone(result["entry_zone_low"])
        self.assertEqual(result["take_profits"], [])

    def test_non_finite_levels_are_rejected(self):
        decision = {
            "action": "LONG", "entry_zone_low": 99, "entry_zone_high": 101,
            "stop_loss": 90,
            "take_profits": [{"price": 120}, {"price": 130}, {"price": float("nan")}],
            "risk_flags": [], "summary": "Test setup",
        }
        result, _ = validate_and_calculate(decision, 100, None, 1, 1.5, 10)
        self.assertEqual(result["action"], "WAIT")


class MachineLearningTests(unittest.TestCase):
    def test_training_uses_chronological_calibration_and_does_not_claim_win_probability(self):
        rng = np.random.default_rng(42)
        returns = rng.normal(0.0002, 0.01, 520)
        close = 100 * np.exp(np.cumsum(returns))
        data = pd.DataFrame({
            "timestamp": pd.date_range("2025-01-01", periods=len(close), freq="h", tz="UTC"),
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.uniform(100, 1000, len(close)),
        })
        result = train_and_predict(add_indicators(data))
        self.assertTrue(result["available"], result.get("message"))
        self.assertGreaterEqual(result["probability_up"], 0)
        self.assertLessEqual(result["probability_up"], 1)
        self.assertEqual(result["statistical_win_probability"], None)
        self.assertGreater(result["holdout_samples"], 0)
        self.assertIn("calibration", result["validation_method"])


class ProviderServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_market_data_calls_are_coalesced_and_cached(self):
        symbol = "CACHE_TEST/USDT"
        key = ("ticker", symbol)
        market_data_service._CACHE.pop(key, None)
        market_data_service._IN_FLIGHT.pop(key, None)
        with patch.object(market_data_service, "fetch_ticker", return_value={"last": 123.0}) as fetch:
            results = await asyncio.gather(*(market_data_service.get_ticker(symbol) for _ in range(8)))
        self.assertEqual(fetch.call_count, 1)
        self.assertEqual([item["last"] for item in results], [123.0] * 8)

    async def test_grok_response_is_parsed_and_citations_are_verified(self):
        body = {
            "output_text": '{"sentiment":"bullish","sentiment_score":0.5,"summary":"Positive news.","bullish_factors":["Upgrade"],"bearish_factors":[],"events":[],"news_items":[{"title":"Update","source":"Example","url":"https://example.com/news","summary":"A verified item","impact":"medium","direction":"bullish"}]}',
            "output": [{"type": "web_search_call", "action": {"sources": [{"title": "Example", "url": "https://example.com/news"}]}}],
        }
        with patch.object(settings, "xai_api_key", "test-key"), \
             patch.object(settings, "xai_enable_web_search", True), \
             patch.object(settings, "xai_enable_x_search", False), \
             patch("app.services.sentiment_service.create_response", new_callable=AsyncMock, return_value=body):
            result = await analyze_news_sentiment("BTC/USDT", "15m", {}, 24, 8)
        self.assertTrue(result["available"])
        self.assertEqual(result["sentiment"], "bullish")
        self.assertEqual(result["news_items"][0]["url"], "https://example.com/news")

    async def test_openai_response_keeps_statistical_probability_unavailable(self):
        output = {
            "action": "WAIT", "setup_type": "NONE", "confidence": 0.6,
            "statistical_win_probability": None, "ml_probability_up": 0.52,
            "entry_zone_low": None, "entry_zone_high": None, "stop_loss": None,
            "take_profits": [], "risk_reward": None, "summary": "Signals are mixed.",
            "bullish_factors": [], "bearish_factors": ["Mixed evidence."],
            "invalidation": "Reassess after confirmation.", "time_horizon": "Short term",
            "catalysts": [], "risk_flags": [],
        }
        response = {"output_text": json.dumps(output), "usage": {}}
        with patch.object(settings, "openai_api_key", "test-key"), \
             patch("app.services.ai_decision_service.create_response", new_callable=AsyncMock, return_value=response) as create:
            decision = await create_final_decision(
                symbol="BTC/USDT", timeframe="15m", price=100,
                indicators={}, technical={}, ml={"available": True, "probability_up": 0.52},
                sentiment={"available": True}, candidate_levels={}, min_risk_reward=1.5,
            )
        self.assertTrue(decision["available"])
        self.assertIsNone(decision["statistical_win_probability"])
        sent_payload = create.await_args.kwargs["payload"]
        self.assertEqual(sent_payload["text"]["format"]["type"], "json_schema")


class AnalysisApiTests(unittest.TestCase):
    def test_analysis_endpoint_returns_combined_structured_result(self):
        rng = np.random.default_rng(42)
        close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, 520)))
        candles = pd.DataFrame({
            "timestamp": pd.date_range("2025-01-01", periods=len(close), freq="h", tz="UTC"),
            "open": close, "high": close * 1.01, "low": close * 0.99,
            "close": close, "volume": rng.uniform(100, 1000, len(close)),
        })
        sentiment = {
            "available": True, "sentiment": "neutral", "sentiment_score": 0.0,
            "news_items": [], "events": [], "citations": [],
        }
        with patch.object(main, "initialize_database"), \
             patch.object(main, "get_candles", new_callable=AsyncMock, return_value=candles), \
             patch.object(main, "get_ticker", new_callable=AsyncMock, return_value={
                 "symbol": "BTC/USDT", "last": float(close[-1]), "percentage": 1.2, "quote_volume": 123456.0,
             }), \
             patch.object(main, "analyze_news_sentiment", new_callable=AsyncMock, return_value=sentiment), \
             patch.object(main, "create_final_decision", new_callable=AsyncMock, return_value={
                 "available": False, "action": "WAIT", "confidence": 0.0, "summary": "OpenAI disabled in test.",
             }), \
             patch.object(main, "save_analysis", return_value=17):
            with TestClient(main.app) as client:
                response = client.post("/api/v1/analyze", json={"symbols": ["BTC/USDT"]})
        self.assertEqual(response.status_code, 200)
        result = response.json()["results"][0]
        self.assertEqual(result["id"], 17)
        self.assertEqual(result["ticker"]["quote_volume"], 123456.0)
        self.assertIn("ema_200", result["indicators"])
        self.assertTrue(result["sentiment"]["available"])
        self.assertEqual(result["ai_decision"]["action"], "WAIT")


class JsonParsingTests(unittest.TestCase):
    def test_json_inside_markdown_fence(self):
        result = parse_json_object('```json\n{"action":"WAIT"}\n```')
        self.assertEqual(result["action"], "WAIT")

    def test_extracts_nested_web_search_sources(self):
        body = {
            "output": [{
                "type": "web_search_call",
                "action": {"sources": [
                    {"title": "Example source", "url": "https://example.com/article"}
                ]},
            }]
        }
        citations = extract_citations(body)
        self.assertEqual(citations, [{"title": "Example source", "url": "https://example.com/article"}])


class HistoryTests(unittest.TestCase):
    def test_save_list_get_delete(self):
        original = history_service.DB_PATH
        with tempfile.TemporaryDirectory() as tmp:
            history_service.DB_PATH = Path(tmp) / "history.sqlite3"
            try:
                history_service.initialize_database()
                saved = history_service.save_analysis({
                    "symbol": "BTC/USDT", "timeframe": "15m", "analyzed_at_utc": "2026-12-28T00:00:00+00:00",
                    "latest_price": 90000, "ai_decision": {"action": "WAIT", "confidence": 0.1, "summary": "Test"},
                })
                self.assertEqual(len(history_service.list_history()), 1)
                self.assertEqual(history_service.get_history_item(saved)["payload"]["id"], saved)
                self.assertEqual(history_service.delete_history(saved), 1)
                self.assertEqual(history_service.list_history(), [])
            finally:
                history_service.DB_PATH = original


if __name__ == "__main__":
    unittest.main()
