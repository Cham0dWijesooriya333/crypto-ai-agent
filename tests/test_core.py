import asyncio
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from unittest.mock import AsyncMock, patch

import httpx
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app import main
from app.config import settings
from app.services.indicators import (
    TECHNICAL_MODEL_FEATURES, add_indicators, latest_indicator_values,
)
from app.services.ml_service import train_and_predict
from app.services import market_data_service
from app.services import binance_service
from app.services.ai_decision_service import create_final_decision
from app.services.risk_service import validate_and_calculate
from app.services import history_service
from app.services.asset_registry import matches_asset, resolve_asset_symbol
from app.services.llm_client import (
    XAI_RESPONSES_URL, GrokAPIError, create_response, parse_json_object, extract_citations,
)
from app.services.sentiment_service import analyze_news_sentiment
import app.services.news.collectors as news_collectors
from app.services.news.collectors import collect_news
from app.services.news.base_collector import CollectorResult, failed_collector, fetch_json
from app.services.news.news_deduplicator import deduplicate_articles
from app.services.news.news_normalizer import normalize_article
from app.services.news.news_classifier import classify_articles
from app.services.news.collectors import _source_status
from app.services.news import rss_collector
from app.services.news.rss_collector import RSS_FEEDS, collect_rss
from app.services.news.gdelt_collector import collect_gdelt
from app.services.orderflow.delta_calculator import calculate_trade_delta, cumulative_volume_delta
from app.services.orderflow.binance_orderflow_stream import _depth_receiver
from app.services.orderflow.orderbook_analyzer import analyze_orderbook
from app.services.prediction.orderflow_prediction import build_orderflow_training_samples
from app.services.prediction.event_prediction import event_features
from app.services.prediction.news_prediction import predict_news_impact
from app.services.prediction.news_impact_model import latest_news_features
import app.services.prediction.historical_models as historical_models
from app.services.prediction.supervised import train_calibrated_classifier
from app.services.prediction.technical_prediction import (
    HORIZONS, predict_technical_horizons,
)
from app.services.market_impact_service import _article_payload, _summary


def final_decision_payload(action="LONG"):
    is_trade = action in {"LONG", "SHORT"}
    return {
        "action": action,
        "symbol": "BTC/USDT",
        "current_price": 100.0,
        "analysis_timestamp": "2026-12-30T00:00:00Z",
        "market_sentiment": "bullish",
        "confidence": 0.72,
        "setup_type": "TREND_FOLLOWING" if is_trade else "NONE",
        "entry_zone_low": 99.0 if is_trade else None,
        "entry_zone_high": 101.0 if is_trade else None,
        "stop_loss": 90.0 if is_trade else None,
        "take_profit_levels": (
            [{"price": 120.0, "rationale": "TP1"}, {"price": 130.0, "rationale": "TP2"}, {"price": 140.0, "rationale": "TP3"}]
            if is_trade else []
        ),
        "risk_reward_ratio": 2.0 if is_trade else None,
        "technical_summary": "Timeframes align.",
        "ml_summary": "Directional estimate is moderately bullish.",
        "news_assessment": "Source research is limited.",
        "announcement_assessment": "No trained announcement model.",
        "event_assessment": "No trained event model.",
        "orderflow_assessment": "No validated order-flow model.",
        "delta_assessment": "Delta sample is short.",
        "ensemble_assessment": "Ensemble coverage is unavailable.",
        "supporting_technical_factors": ["EMA alignment"],
        "contradictory_evidence": [],
        "supporting_news_factors": ["Verified catalyst"],
        "bearish_factors": [],
        "bullish_factors": ["Positive momentum"],
        "invalidation_conditions": "Close below support.",
        "reasoning": "Evidence is aligned but uncertain.",
        "news_sources": [{"title": "Source", "url": "https://example.com"}],
        "warnings": [],
        "time_horizon": "Short term",
        "catalysts": [],
        "ml_probability_up": 0.61,
        "statistical_win_probability": None,
    }


class EnvironmentConfigurationTests(unittest.TestCase):
    def test_cors_origins_are_split_and_trimmed(self):
        with patch.object(settings, "cors_origins", "https://ui.example, http://localhost:5173,"):
            self.assertEqual(
                settings.allowed_cors_origins,
                ["https://ui.example", "http://localhost:5173"],
            )

    def test_disabling_binance_blocks_ticker_and_candle_requests(self):
        with patch.object(settings, "binance_market_data_enabled", False):
            with self.assertRaisesRegex(RuntimeError, "BINANCE_MARKET_DATA_ENABLED"):
                binance_service.fetch_ticker("BTC/USDT")
            with self.assertRaisesRegex(RuntimeError, "BINANCE_MARKET_DATA_ENABLED"):
                binance_service.fetch_ohlcv("BTC/USDT", "15m", 220)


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

    def test_valid_short_setup(self):
        decision = {
            "action": "SHORT", "entry_zone_low": 99, "entry_zone_high": 101,
            "stop_loss": 110,
            "take_profits": [{"price": 80}, {"price": 70}, {"price": 60}],
            "risk_flags": [], "summary": "Test short",
        }
        result, _ = validate_and_calculate(decision, 100, None, 1, 1.5, 10)
        self.assertEqual(result["action"], "SHORT")
        self.assertTrue(result["risk_validation"]["valid"])
        self.assertAlmostEqual(result["risk_reward_ratio"], 2.0)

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

    def test_wait_preserves_provider_failure_validation_status(self):
        decision = {
            "action": "WAIT",
            "risk_validation": {
                "status": "not_configured", "valid": False, "message": "Grok is missing.",
            },
        }
        result, _ = validate_and_calculate(decision, 100, None, 1, 1.5, 1)
        self.assertEqual(result["risk_validation"]["status"], "not_configured")
        self.assertFalse(result["risk_validation"]["valid"])

    def test_non_finite_levels_are_rejected(self):
        decision = {
            "action": "LONG", "entry_zone_low": 99, "entry_zone_high": 101,
            "stop_loss": 90,
            "take_profits": [{"price": 120}, {"price": 130}, {"price": float("nan")}],
            "risk_flags": [], "summary": "Test setup",
        }
        result, _ = validate_and_calculate(decision, 100, None, 1, 1.5, 10)
        self.assertEqual(result["action"], "WAIT")


class IndicatorFeatureTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(202)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.008, 320)))
        self.candles = pd.DataFrame({
            "timestamp": pd.date_range("2025-01-01", periods=len(close), freq="5min", tz="UTC"),
            "open": close * (1 + rng.normal(0, 0.001, len(close))),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.uniform(100, 1000, len(close)),
        })

    def test_features_are_finite_warmed_and_bounded(self):
        enriched = add_indicators(self.candles)
        self.assertTrue(set(TECHNICAL_MODEL_FEATURES).issubset(enriched.columns))
        latest = enriched.iloc[-1][list(TECHNICAL_MODEL_FEATURES)]
        self.assertTrue(np.isfinite(latest.to_numpy(dtype=float)).all())
        self.assertTrue(enriched["rsi_14"].dropna().between(0, 100).all())
        self.assertTrue(enriched["stochastic_rsi_14"].dropna().between(0, 100).all())
        self.assertTrue(enriched["mfi_14"].dropna().between(0, 100).all())
        self.assertGreater(enriched["ema_200"].iloc[-1], 0)

    def test_future_candle_changes_do_not_change_prior_feature_rows(self):
        original = add_indicators(self.candles)
        changed_input = self.candles.copy()
        changed_input.loc[250:, ["open", "high", "low", "close", "volume"]] *= 1.5
        changed = add_indicators(changed_input)
        np.testing.assert_allclose(
            original.loc[:249, list(TECHNICAL_MODEL_FEATURES)].to_numpy(),
            changed.loc[:249, list(TECHNICAL_MODEL_FEATURES)].to_numpy(),
            equal_nan=True,
        )

    def test_latest_news_features_include_required_causal_market_returns(self):
        indicators = latest_indicator_values(add_indicators(self.candles))
        article = {
            "sentiment_distribution": {"positive": 0.2, "negative": 0.1, "neutral": 0.7},
            "sentiment_method": "VADER lexicon",
            "asset_relevance": 1.0,
            "source_quality": "established_media",
            "novelty": "new_in_current_collection",
            "event_category": "other",
        }
        features = latest_news_features([article], indicators)
        self.assertIsNotNone(features)
        self.assertTrue(np.isfinite(features["technical_return_1"]))
        self.assertTrue(np.isfinite(features["technical_return_3"]))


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

    def test_news_impact_model_reports_training_collection_without_fake_probabilities(self):
        symbol = "NEWS_TEST/USDT"
        for horizon in ("15m", "1h", "4h", "24h"):
            historical_models._CACHE.pop(("news_impact", symbol + ":" + horizon), None)
        with patch.object(settings, "prediction_min_train_samples", 3), \
             patch("app.services.prediction.historical_models.load_prediction_samples", return_value=[
                 {"sample_id": "one", "features": {"feature": 1.0}, "label": 1},
                 {"sample_id": "two", "features": {"feature": 2.0}, "label": 2},
             ]):
            output = predict_news_impact(
                symbol, [{"sentiment_distribution": {"positive": 1}}],
                {
                    "rsi_14": 50, "atr_pct": 1, "volatility_20_pct": 1,
                    "volume_ratio_20": 1, "return_1": 0, "return_3": 0,
                },
            )
        self.assertEqual(output["status"], "collecting_training_data")
        for prediction in output["predictions"].values():
            self.assertEqual(prediction["historical_samples"], 2)
            self.assertIsNone(prediction["probabilities"])

    def test_time_based_purge_rejects_overlapping_label_windows(self):
        rng = np.random.default_rng(7)
        rows = 300
        features = pd.DataFrame(rng.normal(size=(rows, 3)), columns=["a", "b", "c"])
        labels = pd.Series(np.arange(rows) % 3)
        observed = pd.Series(pd.date_range("2026-01-01", periods=rows, freq="min", tz="UTC"))
        targets = observed + pd.Timedelta(hours=4)
        result = train_calibrated_classifier(
            features, labels, minimum_samples=60, prediction_features=features.tail(1),
            observation_times=observed, target_times=targets,
        )
        self.assertFalse(result["available"])
        self.assertIn("Chronological", result["message"])

    def test_walk_forward_candidate_selection_reports_holdout_calibration_metrics(self):
        rng = np.random.default_rng(18)
        rows = 360
        features = pd.DataFrame(
            rng.normal(size=(rows, 4)),
            columns=["return_1", "rsi", "volume_ratio", "volatility"],
        )
        labels = pd.Series((np.arange(rows) // 2) % 3)
        result = train_calibrated_classifier(
            features, labels, minimum_samples=200, prediction_features=features.tail(3),
        )
        self.assertTrue(result["available"], result.get("message"))
        self.assertIn("walk-forward", result["model_selection"]["method"])
        self.assertEqual(set(result["model_selection"]["walk_forward_log_loss"]), {
            "logistic_regression", "hist_gradient_boosting",
        })
        self.assertEqual(result["calibration_status"], "platt_multinomial")
        self.assertEqual(len(result["holdout_confusion_matrix"]), 3)
        self.assertIn("holdout_brier_score", result)
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=5)
        self.assertEqual(len(result["batch_probabilities"]), 3)
        for probabilities in result["batch_probabilities"]:
            self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=5)

    def test_batch_news_prediction_reports_collecting_state_without_enough_outcomes(self):
        symbol = "BATCH_NEWS_TEST/USDT"
        with patch.object(settings, "prediction_min_train_samples", 3), \
             patch("app.services.prediction.historical_models.load_prediction_samples", return_value=[
                 {"sample_id": "one", "features": {"feature": 1.0}, "label": 0, "observed_at_utc": "2026-01-01T00:00:00Z", "target_at_utc": "2026-01-01T00:15:00Z"},
                 {"sample_id": "two", "features": {"feature": 2.0}, "label": 2, "observed_at_utc": "2026-01-02T00:00:00Z", "target_at_utc": "2026-01-02T00:15:00Z"},
             ]):
            output = historical_models.predict_many_from_history(
                "news_impact", symbol, ("15m",),
                [{"feature": 0.1}, {"feature": 0.2}],
                ["article-one", "article-two"],
            )
        self.assertEqual([item["article_id"] for item in output], ["article-one", "article-two"])
        for item in output:
            prediction = item["predictions"]["15m"]
            self.assertFalse(prediction["available"])
            self.assertEqual(prediction["status"], "collecting_training_data")
            self.assertIsNone(prediction["probabilities"])

    def test_technical_predictions_use_matching_timeframes_and_report_missing_data(self):
        indicator_test = IndicatorFeatureTests()
        indicator_test.setUp()
        enriched = add_indicators(indicator_test.candles)
        prediction = {
            "available": True,
            "status": "validated",
            "probabilities": {"down": 0.2, "neutral": 0.5, "up": 0.3},
        }
        with patch(
            "app.services.prediction.technical_prediction.train_calibrated_classifier",
            return_value=prediction,
        ) as train:
            result = predict_technical_horizons({"15m": enriched})
        self.assertEqual(set(result["predictions"]), set(HORIZONS))
        self.assertEqual(result["predictions"]["15m"]["source_timeframe"], "15m")
        self.assertEqual(result["predictions"]["5m"]["status"], "missing_timeframe_data")
        self.assertIsNone(result["predictions"]["5m"]["probabilities"])
        train.assert_called_once()


class MarketImpactTests(unittest.TestCase):
    def test_summary_counts_sentiment_impact_and_removed_duplicates(self):
        summary = _summary(
            [
                {"sentiment": "positive", "impact": "high"},
                {"sentiment": "negative", "impact": "medium"},
                {"sentiment": "neutral", "impact": "unknown"},
            ],
            {"deduplicated_count": 2, "retrieved_at_utc": "2026-12-31T12:00:00Z"},
        )
        self.assertEqual(summary["total_relevant_articles"], 3)
        self.assertEqual(summary["high_impact_events"], 1)
        self.assertEqual(summary["deduplicated_articles"], 2)
        self.assertEqual(
            (summary["positive"], summary["negative"], summary["neutral"]),
            (1, 1, 1),
        )
        self.assertEqual(sum(summary["sentiment_percentages"].values()), 100)

    def test_card_does_not_invent_probabilities_when_model_is_unavailable(self):
        article = {
            "article_id": "impact-1", "title": "BTC ecosystem update", "description": "",
            "url": "https://example.com/update", "source": "CoinDesk", "source_id": "coindesk",
            "retrieved_at_utc": "2026-12-31T12:00:00Z", "sentiment": "neutral",
            "event_category": "protocol_development", "asset_relevance": 1.0,
        }
        card = _article_payload("BTC/USDT", article, {
            "15m": {
                "available": False, "status": "collecting_training_data",
                "probabilities": None, "historical_samples": 47,
                "message": "Need at least 200 matured outcomes; have 47.",
            },
        })
        self.assertEqual(card["confidence_status"], "collecting_training_data")
        self.assertIsNone(card["impact_prediction"]["15m"]["probabilities"])
        self.assertEqual(card["prediction_horizons"]["15m"], "unavailable")


class IntelligenceDataTests(unittest.IsolatedAsyncioTestCase):
    async def test_primary_rss_catalog_has_the_five_requested_public_feeds(self):
        self.assertEqual(
            [(source_id, url) for source_id, _, url in RSS_FEEDS],
            [
                ("coindesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
                ("cointelegraph", "https://cointelegraph.com/rss"),
                ("decrypt", "https://decrypt.co/feed"),
                ("theblock", "https://www.theblock.co/rss.xml"),
                ("cryptoslate", "https://cryptoslate.com/feed/"),
            ],
        )

    async def test_feedparser_handles_rss_and_atom_dates_as_utc(self):
        rss_body = """<?xml version="1.0"?><rss version="2.0"><channel><item>
          <title>Bitcoin market development</title><link>https://example.com/btc</link>
          <description>Bitcoin article summary</description>
          <pubDate>Sun, 27 Dec 2026 10:00:00 GMT</pubDate>
        </item></channel></rss>"""
        atom_body = """<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><entry>
          <title>Ethereum protocol update</title><link href="https://example.com/eth" rel="alternate"/>
          <summary>Ethereum article summary</summary><published>2026-12-27T10:00:00Z</published>
        </entry></feed>"""
        with patch(
            "app.services.news.rss_collector.fetch_text",
            new_callable=AsyncMock,
            side_effect=[rss_body, atom_body],
        ):
            rss = await collect_rss("coindesk", "CoinDesk", "https://example.com/rss")
            atom = await collect_rss("decrypt", "Decrypt", "https://example.com/atom")
        self.assertEqual(rss.status, "ok")
        self.assertEqual(atom.status, "ok")
        self.assertEqual(rss.articles[0]["published_at_utc"], "2026-12-27T10:00:00+00:00")
        self.assertEqual(atom.articles[0]["published_at_utc"], "2026-12-27T10:00:00+00:00")
        self.assertEqual(atom.articles[0]["description"], "Ethereum article summary")

    async def test_primary_rss_cache_coalesces_repeated_fetches(self):
        with patch.object(rss_collector, "_RSS_CACHE", None), \
             patch.object(rss_collector, "_RSS_IN_FLIGHT", None), \
             patch.object(rss_collector, "_fetch_all_rss", new_callable=AsyncMock, return_value=[] ) as fetch:
            await rss_collector.collect_all_rss()
            await rss_collector.collect_all_rss()
        fetch.assert_awaited_once()

    async def test_dynamic_asset_filtering_covers_requested_coins_and_separates_general_news(self):
        cases = {
            "BTC/USDT": "Bitcoin exchange announces a new market",
            "ETH/USDT": "Ethereum protocol update goes live",
            "SOL/USDT": "Solana network launches an upgrade",
            "XRP/USDT": "XRP token development update",
            "BNB/USDT": "BNB exchange listing announced",
            "DOGE/USDT": "Dogecoin network report",
            "ADA/USDT": "Cardano protocol development",
            "AVAX/USDT": "Avalanche blockchain update",
            "LINK/USDT": "Chainlink oracle announcement",
        }
        for symbol, title in cases.items():
            article = normalize_article({
                "title": title,
                "url": f"https://example.com/{symbol.split('/')[0].lower()}",
                "published_at": "2026-12-31T10:00:00Z",
            }, source_id="coindesk", source="CoinDesk")
            annotated, _ = classify_articles([article], symbol)
            self.assertEqual(annotated[0].asset_relevance, 1.0, symbol)
            self.assertIn(symbol, annotated[0].related_symbols, symbol)

        general = normalize_article({
            "title": "Federal Reserve interest rate announcement",
            "url": "https://example.com/fed",
            "published_at": "2026-12-31T10:00:00Z",
        }, source_id="federal_reserve", source="Federal Reserve")
        annotated, _ = classify_articles([general], "BTC/USDT")
        self.assertEqual(annotated[0].asset_relevance, 0.0)
        self.assertEqual(annotated[0].relevance_scope, "market_context")

    async def test_optional_cryptopanic_skips_requests_when_disabled(self):
        with patch.object(settings, "cryptopanic_enabled", False), \
             patch("app.services.news.cryptopanic_collector.fetch_json", new_callable=AsyncMock) as fetch:
            result = await news_collectors.collect_cryptopanic("BTC/USDT")
        self.assertEqual(result.status, "disabled")
        fetch.assert_not_awaited()

    def test_duplicate_articles_are_removed_by_canonical_url_and_title(self):
        first = normalize_article({
            "title": "Bitcoin exchange adds a new market",
            "url": "https://example.com/story?utm_source=feed",
            "published_at": "2026-12-31T10:00:00Z",
        }, source_id="coindesk", source="CoinDesk")
        duplicate = normalize_article({
            "title": "Bitcoin exchange adds a new market",
            "url": "https://example.com/story",
            "published_at": "2026-12-31T09:00:00Z",
        }, source_id="decrypt", source="Decrypt")
        self.assertEqual(len(deduplicate_articles([first, duplicate])), 1)

    def test_asset_names_aliases_and_pairs_resolve_to_one_binance_symbol(self):
        self.assertEqual(resolve_asset_symbol("Bitcoin"), "BTC/USDT")
        self.assertEqual(resolve_asset_symbol("XBT"), "BTC/USDT")
        self.assertEqual(resolve_asset_symbol("BTCUSDT"), "BTC/USDT")
        self.assertEqual(resolve_asset_symbol("BTC/USDT"), "BTC/USDT")
        self.assertTrue(matches_asset("Bitcoin spot ETF sees inflows", "BTC/USDT"))
        self.assertTrue(matches_asset("BTC rises across the cryptocurrency market", "BTC/USDT"))
        self.assertFalse(matches_asset("A team can solve this issue", "SOL/USDT"))
        self.assertFalse(matches_asset("Add a link to the report", "LINK/USDT"))

    def test_asset_registry_accepts_configured_custom_aliases(self):
        with patch.object(
            settings, "asset_aliases_json",
            '{"ZEC":{"name":"Zcash","aliases":["zec"],"defillama_chain":"Zcash"}}',
        ):
            self.assertEqual(resolve_asset_symbol("Zcash"), "ZEC/USDT")
            self.assertTrue(matches_asset("Zcash developers publish an update", "ZEC/USDT"))

    async def test_old_articles_are_filtered_before_sentiment_classification(self):
        old = normalize_article({
            "title": "Old Bitcoin report", "url": "https://example.com/old",
            "published_at": "2020-01-01T00:00:00Z", "currencies": ["BTC"],
        }, source_id="coindesk", source="CoinDesk")
        recent = normalize_article({
            "title": "Recent Bitcoin report", "url": "https://example.com/recent",
            "published_at": format_datetime(datetime.now(timezone.utc)), "currencies": ["BTC"],
        }, source_id="coindesk", source="CoinDesk")
        older = normalize_article({
            "title": "Bitcoin network development report", "url": "https://example.com/older",
            "published_at": format_datetime(datetime.now(timezone.utc) - timedelta(hours=48)),
            "currencies": ["BTC"],
        }, source_id="coindesk", source="CoinDesk")
        self.assertIsNotNone(old)
        self.assertIsNotNone(recent)
        self.assertIsNotNone(older)
        recent.asset_relevance = 1.0
        older.asset_relevance = 1.0
        news_collectors._CACHE.pop(("BTC/USDT", 24, 20), None)
        with patch("app.services.news.collectors.collect_all_rss", new_callable=AsyncMock, return_value=[
            CollectorResult("coindesk", "ok", [old.model_dump(), recent.model_dump(), older.model_dump()])
        ]), \
             patch("app.services.news.collectors.collect_gdelt", new_callable=AsyncMock, return_value=CollectorResult("gdelt", "no_items")), \
             patch("app.services.news.collectors.collect_binance_announcements", new_callable=AsyncMock, return_value=CollectorResult("binance_announcements", "no_items")), \
             patch("app.services.news.collectors.collect_cryptopanic", new_callable=AsyncMock, return_value=CollectorResult("cryptopanic", "not_configured")), \
             patch("app.services.news.collectors.collect_coinmarketcal", new_callable=AsyncMock, return_value=CollectorResult("coinmarketcal", "not_configured")), \
             patch("app.services.news.collectors.collect_rss", new_callable=AsyncMock, side_effect=[
                 CollectorResult("sec", "ok"), CollectorResult("federal_reserve", "ok"),
             ]), \
             patch("app.services.news.collectors.collect_fear_greed", new_callable=AsyncMock, return_value=CollectorResult("alternative_me", "ok", context={"value": 55})), \
             patch("app.services.news.collectors.collect_defillama_context", new_callable=AsyncMock, return_value=CollectorResult("defillama", "no_items")), \
             patch("app.services.news.collectors.classify_articles", side_effect=lambda articles, symbol: (articles, {"status": "unavailable"})) as classify:
            result = await collect_news("BTC/USDT", 24, 20)
        self.assertEqual(
            [article.title for article in classify.call_args.args[0]],
            ["Recent Bitcoin report", "Bitcoin network development report"],
        )
        self.assertEqual([item["title"] for item in result["recent_news"]], ["Recent Bitcoin report"])
        self.assertEqual([item["title"] for item in result["extended_news"]], ["Bitcoin network development report"])
        self.assertTrue(result["articles"][1]["provider_metadata"]["extended_window"])
        self.assertEqual(result["extended_window_hours"], 168)
        statuses = {item["source"]: item["status"] for item in result["source_status"]}
        self.assertEqual(statuses["coindesk"], "SUCCESS_WITH_RESULTS")
        self.assertEqual(statuses["cryptopanic"], "API_KEY_REQUIRED")
        self.assertEqual(statuses["sec"], "SUCCESS_NO_MATCHES")
        self.assertEqual(statuses["alternative_me"], "SUCCESS_WITH_RESULTS")
        self.assertEqual(result["market_context"]["alternative_me"]["value"], 55)
        news_collectors._CACHE.pop(("BTC/USDT", 24, 20), None)
    async def test_gdelt_search_uses_asset_name_and_ticker_context(self):
        with patch("app.services.news.gdelt_collector.fetch_json", new_callable=AsyncMock, return_value={
            "articles": [{
                "title": "Bitcoin network update", "url": "https://example.com/btc",
                "seendate": "20261230T100000Z", "domain": "example.com",
            }],
        }) as fetch:
            result = await collect_gdelt("BTC/USDT", 72)
        query = fetch.call_args.kwargs["params"]["query"]
        self.assertIn("Bitcoin", query)
        self.assertIn("BTC", query)
        self.assertIn("cryptocurrency", query)
        self.assertEqual(result.http_status, 200)
        self.assertEqual(result.articles_found, 1)

    def test_source_failures_are_not_reported_as_empty_success(self):
        result = _source_status(
            CollectorResult("gdelt", "timeout", message="Timed out.", last_error="TimeoutException"),
            0, None,
        )
        self.assertEqual(result["status"], "TIMEOUT")
        self.assertEqual(result["last_error"], "TimeoutException")
        self.assertEqual(result["matching_articles"], 0)

    def test_market_context_articles_are_not_reported_as_an_empty_source(self):
        result = _source_status(
            CollectorResult("sec", "ok", articles=[{"published_at_utc": "2026-12-31T10:00:00+00:00"}]),
            0, None, market_context_matches=1,
        )
        self.assertEqual(result["status"], "SUCCESS_WITH_RESULTS")
        self.assertEqual(result["matching_articles"], 0)
        self.assertEqual(result["market_context_matches"], 1)

    def test_disabled_optional_source_is_not_reported_as_a_missing_key(self):
        result = _source_status(CollectorResult("cryptopanic", "disabled"), 0, None)
        self.assertEqual(result["status"], "DISABLED")
        self.assertIsNone(result["last_error"])

    def test_coinmarketcal_estimated_date_is_not_treated_as_publication_time(self):
        event = normalize_article({
            "title": "Network upgrade", "url": "https://example.com/event",
            "event_at": "2027-01-10T00:00:00Z", "displayedDate": "January 10, 2027",
            "isEstimated": True,
        }, source_id="coinmarketcal", source="CoinMarketCal")
        self.assertIsNone(event.published_at_utc)
        self.assertEqual(event.event_at_utc, "2027-01-10T00:00:00+00:00")
        self.assertEqual(event.event_date_display, "January 10, 2027")
        self.assertTrue(event.event_date_estimated)
        self.assertIsNone(event_features([event.model_dump()]))

    def test_rfc_2822_rss_publication_dates_are_normalized(self):
        article = normalize_article({
            "title": "Bitcoin gains after strong demand",
            "url": "https://example.com/bitcoin",
            "published_at": "Wed, 30 Dec 2026 15:00:00 GMT",
        }, source_id="coindesk", source="CoinDesk")
        self.assertEqual(article.published_at_utc, "2026-12-30T15:00:00+00:00")

    def test_free_local_sentiment_is_labeled_as_lexicon_not_probability(self):
        article = normalize_article({
            "title": "Bitcoin plunges after major loss and panic",
            "url": "https://example.com/negative",
            "published_at": datetime.now(timezone.utc).isoformat(),
            "currencies": ["BTC"],
        }, source_id="coindesk", source="CoinDesk")
        with patch.object(settings, "finbert_enabled", False):
            classified, status = classify_articles([article], "BTC/USDT")
        self.assertEqual(status["model"], "VADER lexicon")
        self.assertEqual(classified[0].sentiment_method, "VADER lexicon")
        self.assertLess(classified[0].sentiment_score, 0)
        self.assertEqual(set(classified[0].sentiment_distribution), {"positive", "negative", "neutral"})
        self.assertEqual(classified[0].sentiment_probabilities, {})

    def test_sentiment_is_unknown_when_lexicon_has_no_directional_signal(self):
        article = normalize_article({
            "title": "Bitcoin protocol release version three",
            "url": "https://example.com/update",
            "published_at": datetime.now(timezone.utc).isoformat(),
            "currencies": ["BTC"],
        }, source_id="coindesk", source="CoinDesk")
        with patch.object(settings, "finbert_enabled", False):
            classified, status = classify_articles([article], "BTC/USDT")
        self.assertEqual(classified[0].sentiment, "unknown")
        self.assertIsNone(classified[0].sentiment_score)
        self.assertEqual(classified[0].sentiment_distribution, {})
        self.assertEqual(status["status"], "available")

    def test_trade_delta_and_cvd_preserve_aggressor_side_and_units(self):
        delta = calculate_trade_delta([
            {"q": "2", "m": True},
            {"q": "3", "m": False},
        ])
        self.assertEqual(delta["taker_buy_volume"], 3.0)
        self.assertEqual(delta["taker_sell_volume"], 2.0)
        self.assertEqual(delta["bar_volume_delta"], 1.0)
        self.assertEqual(cumulative_volume_delta([1, -3])["values"], [1, -2])

    def test_orderbook_delta_is_resting_usd_depth_and_band_limited(self):
        result = analyze_orderbook(
            [[99, 2], [97, 100]], [[101, 1], [103, 100]], 100, band_pct=2,
        )
        self.assertEqual(result["bid_depth_usd"], 198)
        self.assertEqual(result["ask_depth_usd"], 101)
        self.assertEqual(result["orderbook_depth_delta_usd"], 97)
        self.assertIn("Resting orders", result["warning"])

    def test_orderflow_labels_use_only_completed_15m_candle_horizons(self):
        timestamps = pd.date_range("2026-01-01", periods=40, freq="15min", tz="UTC")
        closes = np.full(40, 100.0)
        closes[21:] = 102.0
        candles = pd.DataFrame({
            "timestamp": timestamps, "close": closes, "atr_pct": np.zeros(40),
        })
        snapshot = {
            "observed_at_utc": (timestamps[20] + pd.Timedelta(minutes=15)).isoformat(),
            "reference_price": 100.0,
            "volume_delta": {"volume_delta_ratio": 0.4},
            "orderbook": {"orderbook_depth_ratio": 0.1},
            "open_interest": {"open_interest_delta_pct": 0.2},
            "funding": {"funding_rate": 0.0001},
        }
        samples = build_orderflow_training_samples([snapshot], candles, "BTC/USDT")
        self.assertEqual({sample["horizon"] for sample in samples}, {"15m", "1h", "4h"})
        fifteen_minute = next(sample for sample in samples if sample["horizon"] == "15m")
        self.assertEqual(fifteen_minute["label"], 2)
        self.assertGreater(fifteen_minute["target_at_utc"], fifteen_minute["observed_at_utc"])


class OrderflowStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_depth_receiver_delivers_disconnect_to_supervisor(self):
        class DisconnectedWebSocket:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise ConnectionResetError("connection closed")

        queue = asyncio.Queue()
        await _depth_receiver(DisconnectedWebSocket(), queue)
        disconnect = await queue.get()
        self.assertIsInstance(disconnect, ConnectionResetError)


class ProviderServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_news_request_timeout_is_a_total_retry_budget(self):
        class SlowClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return None

            async def get(self, *args, **kwargs):
                await asyncio.sleep(0.2)

        with patch("app.services.news.base_collector.httpx.AsyncClient", return_value=SlowClient()):
            with self.assertRaises(TimeoutError):
                await fetch_json("https://example.com", timeout=0.05)
        result = failed_collector("slow_source", TimeoutError(), "Provider request failed")
        self.assertEqual(result.status, "timeout")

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
        published_at = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        body = {
            "model": "grok-4.7",
            "output_text": json.dumps({
                "sentiment": "bullish", "sentiment_score": 0.5, "summary": "Positive news.",
                "no_trustworthy_news_found": False,
                "bullish_factors": ["Upgrade"], "bearish_factors": [], "events": [],
                "news_items": [{
                    "title": "Update", "source": "Example", "url": "https://example.com/news",
                    "published_at": published_at, "event_date": "2026-12-30",
                    "summary": "A verified item", "sentiment": "bullish",
                    "relevance": "Directly concerns BTC", "impact": "medium",
                }],
                "data_limitations": [],
            }),
            "output": [{"type": "web_search_call", "action": {"sources": [{"title": "Example", "url": "https://example.com/news"}]}}],
            "_usage_monitor": {"input_tokens": 25, "output_tokens": 50, "total_tokens": 75, "model": "grok-4.7", "request_duration_ms": 100, "request_status": "success", "attempts": 1, "provider_reported_cost_usd": None},
        }
        with patch.object(settings, "xai_api_key", "test-key"), \
             patch.object(settings, "xai_enable_web_search", True), \
             patch.object(settings, "xai_enable_x_search", False), \
             patch("app.services.sentiment_service.create_response", new_callable=AsyncMock, return_value=body) as create:
            result = await analyze_news_sentiment("BTC/USDT", "15m", {}, 24, 8)
        self.assertTrue(result["available"])
        self.assertEqual(result["sentiment"], "bullish")
        self.assertEqual(result["news_items"][0]["url"], "https://example.com/news")
        self.assertEqual(result["news_items"][0]["event_date"], "2026-12-30")
        self.assertEqual(result["usage_monitor"]["total_tokens"], 75)
        request_payload = create.await_args.kwargs["payload"]
        self.assertEqual(request_payload["tools"], [{"type": "web_search"}])
        self.assertEqual(request_payload["text"]["format"]["type"], "json_schema")

    async def test_news_missing_key_does_not_call_grok(self):
        with patch.object(settings, "xai_api_key", ""), \
             patch("app.services.sentiment_service.create_response", new_callable=AsyncMock) as create:
            result = await analyze_news_sentiment("BTC/USDT", "15m", {}, 24, 8)
        self.assertFalse(result["available"])
        self.assertEqual(result["usage_monitor"]["request_status"], "not_configured")
        create.assert_not_awaited()

    async def test_unverified_or_stale_news_is_not_returned_as_recent(self):
        output = {
            "sentiment": "bullish", "sentiment_score": 0.5, "summary": "Old report.",
            "no_trustworthy_news_found": False,
            "bullish_factors": [], "bearish_factors": [], "events": [],
            "news_items": [{
                "title": "Old item", "source": "Example", "url": "https://example.com/old",
                "published_at": "2020-01-01T00:00:00Z", "event_date": "2020-01-01",
                "summary": "An old item", "sentiment": "bullish", "relevance": "Old",
                "impact": "low",
            }],
            "data_limitations": [],
        }
        body = {"output_text": json.dumps(output), "output": [{
            "type": "web_search_call",
            "action": {"sources": [{"title": "Old item", "url": "https://example.com/old"}]},
        }]}
        with patch.object(settings, "xai_api_key", "test-key"), \
             patch.object(settings, "xai_enable_web_search", True), \
             patch.object(settings, "xai_enable_x_search", False), \
             patch("app.services.sentiment_service.create_response", new_callable=AsyncMock, return_value=body):
            result = await analyze_news_sentiment("BTC/USDT", "15m", {}, 24, 8)
        self.assertTrue(result["no_trustworthy_news_found"])
        self.assertEqual(result["news_items"], [])
        self.assertTrue(result["data_limitations"])

    async def test_missing_grok_key_returns_wait_without_request(self):
        with patch.object(settings, "xai_api_key", ""), \
             patch("app.services.ai_decision_service.create_response", new_callable=AsyncMock) as create:
            decision = await create_final_decision(
                symbol="BTC/USDT", timeframe="15m", price=100,
                indicators={}, technical={}, ml={}, sentiment={}, candidate_levels={},
                min_risk_reward=1.5, analyzed_at="2026-12-30T00:00:00Z",
                technical_by_timeframe={"15m": {}, "1h": {}, "4h": {}}, ohlcv_context={},
            )
        self.assertEqual(decision["action"], "WAIT")
        self.assertEqual(decision["usage_monitor"]["request_status"], "not_configured")
        create.assert_not_awaited()

    async def test_grok_final_decision_is_structured_and_uses_supplied_evidence(self):
        output = final_decision_payload()
        body = {
            "model": "grok-4.7",
            "output_text": json.dumps(output),
            "usage": {"input_tokens": 100, "output_tokens": 60, "total_tokens": 160},
            "_usage_monitor": {"input_tokens": 100, "output_tokens": 60, "total_tokens": 160, "model": "grok-4.7", "request_duration_ms": 150, "request_status": "success", "attempts": 1, "provider_reported_cost_usd": None},
        }
        with patch.object(settings, "xai_api_key", "test-key"), \
             patch.object(settings, "xai_enable_web_search", True), \
             patch.object(settings, "xai_enable_x_search", False), \
             patch("app.services.ai_decision_service.create_response", new_callable=AsyncMock, return_value=body) as create:
            decision = await create_final_decision(
                symbol="BTC/USDT", timeframe="15m", price=100,
                indicators={"rsi_14": 50}, technical={"bias": "bullish"},
                ml={"available": True, "probability_up": 0.61, "holdout_accuracy": 0.51},
                sentiment={"available": True, "no_trustworthy_news_found": False, "sentiment": "bullish", "citations": [{"title": "Verified source", "url": "https://example.com"}]},
                candidate_levels={}, min_risk_reward=1.5, analyzed_at="2026-12-30T00:00:00Z",
                technical_by_timeframe={"15m": {}, "1h": {}, "4h": {}},
                ohlcv_context={"15m": [{"close": 100}]},
            )
        self.assertTrue(decision["available"])
        self.assertEqual(decision["action"], "LONG")
        self.assertEqual(decision["symbol"], "BTC/USDT")
        self.assertEqual(decision["ml_probability_up"], 0.61)
        self.assertEqual(decision["news_sources"][0]["url"], "https://example.com")
        sent = create.await_args.kwargs["payload"]
        self.assertEqual(sent["text"]["format"]["type"], "json_schema")
        self.assertIn("1h", sent["input"][0]["content"])
        self.assertEqual(sent["tools"], [{"type": "web_search"}])
        self.assertIn("web_search_call.action.sources", sent["include"])
        self.assertEqual(create.await_args.kwargs["api_key"], "test-key")

    async def test_invalid_grok_decision_is_rejected_to_wait(self):
        body = {"output_text": json.dumps({"action": "MOON"})}
        with patch.object(settings, "xai_api_key", "test-key"), \
             patch("app.services.ai_decision_service.create_response", new_callable=AsyncMock, return_value=body):
            decision = await create_final_decision(
                symbol="BTC/USDT", timeframe="15m", price=100,
                indicators={}, technical={}, ml={"available": True, "probability_up": 0.5},
                sentiment={"available": True, "no_trustworthy_news_found": False}, candidate_levels={},
                min_risk_reward=1.5, analyzed_at="2026-12-30T00:00:00Z",
                technical_by_timeframe={"15m": {}, "1h": {}, "4h": {}}, ohlcv_context={},
            )
        self.assertEqual(decision["action"], "WAIT")
        self.assertEqual(decision["usage_monitor"]["request_status"], "invalid_response")

    async def test_unavailable_evidence_forces_wait(self):
        body = {"output_text": json.dumps(final_decision_payload(action="LONG"))}
        with patch.object(settings, "xai_api_key", "test-key"), \
             patch("app.services.ai_decision_service.create_response", new_callable=AsyncMock, return_value=body):
            decision = await create_final_decision(
                symbol="BTC/USDT", timeframe="15m", price=100,
                indicators={}, technical={}, ml={"available": False},
                sentiment={"available": False, "no_trustworthy_news_found": True},
                candidate_levels={}, min_risk_reward=1.5,
                analyzed_at="2026-12-30T00:00:00Z",
                technical_by_timeframe={"15m": {}, "1h": {}, "4h": {}}, ohlcv_context={},
            )
        self.assertEqual(decision["action"], "WAIT")
        self.assertIsNone(decision["entry_zone_low"])
        self.assertEqual(decision["risk_validation"]["status"], "insufficient_data")

    async def test_missing_timeframe_forces_wait_without_final_request(self):
        with patch.object(settings, "xai_api_key", "test-key"), \
             patch("app.services.ai_decision_service.create_response", new_callable=AsyncMock) as create:
            decision = await create_final_decision(
                symbol="BTC/USDT", timeframe="15m", price=100,
                indicators={}, technical={}, ml={}, sentiment={}, candidate_levels={},
                min_risk_reward=1.5, analyzed_at="2026-12-30T00:00:00Z",
                technical_by_timeframe={"15m": {}, "1h": {}}, ohlcv_context={},
            )
        self.assertEqual(decision["action"], "WAIT")
        self.assertEqual(decision["risk_validation"]["status"], "insufficient_data")
        create.assert_not_awaited()


class GrokHttpClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_request_uses_official_xai_endpoint_and_model(self):
        response = httpx.Response(200, request=httpx.Request("POST", XAI_RESPONSES_URL), json={
            "model": "grok-4.7", "output_text": "{}", "usage": {
                "input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
            },
        })
        client = AsyncMock()
        client.post.return_value = response
        context = AsyncMock()
        context.__aenter__.return_value = client
        context.__aexit__.return_value = False
        with patch("app.services.llm_client.httpx.AsyncClient", return_value=context):
            result = await create_response(
                api_key="test-key", model="grok-4.7", payload={"input": "test"},
                timeout=5, retries=0,
            )
        args, kwargs = client.post.await_args
        self.assertEqual(args[0], "https://api.x.ai/v1/responses")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(kwargs["json"]["model"], "grok-4.7")
        self.assertEqual(result["_usage_monitor"]["total_tokens"], 15)

    async def test_provider_reported_xai_cost_is_converted_without_estimation(self):
        response = httpx.Response(200, request=httpx.Request("POST", XAI_RESPONSES_URL), json={
            "usage": {
                "input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                "cost_in_nano_usd": 250000000,
            },
        })
        client = AsyncMock()
        client.post.return_value = response
        context = AsyncMock()
        context.__aenter__.return_value = client
        context.__aexit__.return_value = False
        with patch("app.services.llm_client.httpx.AsyncClient", return_value=context):
            result = await create_response(
                api_key="test-key", model="grok-4.7", payload={"input": "test"},
                timeout=5, retries=0,
            )
        self.assertEqual(result["_usage_monitor"]["provider_reported_cost_usd"], 0.25)

    async def test_rate_limit_retries_once_then_succeeds(self):
        rate_limited = httpx.Response(429, request=httpx.Request("POST", XAI_RESPONSES_URL), json={"error": "rate limited"})
        success = httpx.Response(200, request=httpx.Request("POST", XAI_RESPONSES_URL), json={"output_text": "ok"})
        client = AsyncMock()
        client.post.side_effect = [rate_limited, success]
        context = AsyncMock()
        context.__aenter__.return_value = client
        context.__aexit__.return_value = False
        with patch("app.services.llm_client.httpx.AsyncClient", return_value=context), \
             patch("app.services.llm_client.asyncio.sleep", new_callable=AsyncMock):
            result = await create_response(
                api_key="test-key", model="grok-4.7", payload={"input": "test"},
                timeout=5, retries=1,
            )
        self.assertEqual(client.post.await_count, 2)
        self.assertEqual(result["_usage_monitor"]["attempts"], 2)

    async def test_network_timeout_retries_then_reports_timeout(self):
        client = AsyncMock()
        client.post.side_effect = httpx.ReadTimeout("timeout")
        context = AsyncMock()
        context.__aenter__.return_value = client
        context.__aexit__.return_value = False
        with patch("app.services.llm_client.httpx.AsyncClient", return_value=context), \
             patch("app.services.llm_client.asyncio.sleep", new_callable=AsyncMock):
            with self.assertRaises(GrokAPIError) as raised:
                await create_response(
                    api_key="test-key", model="grok-4.7", payload={"input": "test"},
                    timeout=5, retries=1,
                )
        self.assertEqual(raised.exception.usage_monitor["request_status"], "network_error")
        self.assertEqual(client.post.await_count, 2)

    async def test_authentication_error_is_not_retried(self):
        response = httpx.Response(401, request=httpx.Request("POST", XAI_RESPONSES_URL), json={"error": "unauthorized"})
        client = AsyncMock()
        client.post.return_value = response
        context = AsyncMock()
        context.__aenter__.return_value = client
        context.__aexit__.return_value = False
        with patch("app.services.llm_client.httpx.AsyncClient", return_value=context):
            with self.assertRaises(GrokAPIError) as raised:
                await create_response(
                    api_key="bad-key", model="grok-4.7", payload={"input": "test"},
                    timeout=5, retries=3,
                )
        self.assertEqual(raised.exception.usage_monitor["request_status"], "http_401")
        self.assertEqual(client.post.await_count, 1)


class AnalysisApiTests(unittest.TestCase):
    def test_independent_news_scan_accepts_names_and_does_not_call_grok(self):
        collection = {
            "symbol": "BTC/USDT", "articles": [], "source_status": [],
            "market_context": {}, "sentiment_model": {"status": "available"},
        }
        with patch.object(main, "initialize_database"), \
             patch.object(main, "start_background_workers"), \
             patch.object(main, "stop_background_workers", new_callable=AsyncMock), \
             patch.object(main, "collect_news", new_callable=AsyncMock, return_value=collection) as scan, \
             patch.object(main, "get_candles", new_callable=AsyncMock, side_effect=RuntimeError("test market failure")), \
             patch.object(main, "save_news_collection", return_value={"received": 0, "inserted": 0}), \
             patch.object(main, "analyze_news_sentiment", new_callable=AsyncMock) as grok_news, \
             patch.object(main, "create_final_decision", new_callable=AsyncMock) as grok_decision:
            with TestClient(main.app) as client:
                response = client.get("/api/v1/news/scan", params={"asset": "Bitcoin"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["symbol"], "BTC/USDT")
        scan.assert_awaited_once_with("BTC/USDT", 72, 40)
        grok_news.assert_not_awaited()
        grok_decision.assert_not_awaited()

    def test_market_impact_endpoint_returns_structured_asset_response(self):
        payload = {
            "status": "SUCCESS_WITH_RESULTS",
            "symbol": "BTC/USDT",
            "retrieved_at_utc": "2026-12-31T12:00:00Z",
            "refresh_interval_seconds": 300,
            "scan_status": "SUCCESS_WITH_RESULTS",
            "summary": {
                "total_relevant_articles": 1,
                "positive": 1,
                "negative": 0,
                "neutral": 0,
                "high_impact_events": 0,
                "deduplicated_articles": 1,
                "sentiment_percentages": {"positive": 100.0, "negative": 0.0, "neutral": 0.0},
            },
            "articles": [],
            "source_status": [],
            "sentiment_model": {"model": "VADER lexicon"},
            "overall_prediction": {},
            "technical_prediction": {},
            "orderflow": {},
            "market_context": {},
            "training_samples_added": 0,
            "data_warnings": [],
        }
        with patch.object(main, "initialize_database"), \
             patch.object(main, "start_background_workers"), \
             patch.object(main, "stop_background_workers", new_callable=AsyncMock), \
             patch.object(main, "get_market_impact", new_callable=AsyncMock, return_value=payload) as impact:
            with TestClient(main.app) as client:
                response = client.get("/api/v1/market-impact/Bitcoin")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["symbol"], "BTC/USDT")
        self.assertEqual(response.json()["summary"]["positive"], 1)
        impact.assert_awaited_once_with("BTC/USDT", 72, 40)

    def test_news_scan_includes_calibrated_technical_horizons_without_grok(self):
        rng = np.random.default_rng(42)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, 260)))
        candles = pd.DataFrame({
            "timestamp": pd.date_range("2025-01-01", periods=len(close), freq="15min", tz="UTC"),
            "open": close, "high": close * 1.01, "low": close * 0.99,
            "close": close, "volume": rng.uniform(100, 1000, len(close)),
        })
        technical = {
            "available": True,
            "predictions": {
                "15m": {
                    "available": True,
                    "probabilities": {"down": 0.2, "neutral": 0.3, "up": 0.5},
                    "calibration_status": "platt_multinomial",
                },
            },
        }
        with patch.object(main, "initialize_database"), \
             patch.object(main, "start_background_workers"), \
             patch.object(main, "stop_background_workers", new_callable=AsyncMock), \
             patch.object(main, "collect_news", new_callable=AsyncMock, return_value={
                 "symbol": "BTC/USDT", "articles": [], "source_status": [],
             }), \
             patch.object(main, "get_candles", new_callable=AsyncMock, return_value=candles), \
             patch.object(main, "save_news_collection"), \
             patch.object(main, "train_and_predict", return_value={"available": False}), \
             patch.object(main, "predict_technical_horizons", return_value=technical) as technical_model, \
             patch.object(main, "build_news_training_samples", return_value=[]), \
             patch.object(main, "predict_news_impact", return_value={
                 "available": False, "predictions": {},
             }):
            with TestClient(main.app) as client:
                response = client.get("/api/v1/news/scan", params={"asset": "BTC"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            response.json()["technical_horizons"]["predictions"]["15m"]["probabilities"]["up"],
            0.5,
        )
        technical_model.assert_called_once()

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
            "no_trustworthy_news_found": False,
            "news_items": [], "events": [], "citations": [],
            "usage_monitor": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "model": "grok-4.7", "request_duration_ms": 100, "request_status": "success", "attempts": 1, "provider_reported_cost_usd": None},
        }
        with patch.object(main, "initialize_database"), \
             patch.object(main, "start_background_workers"), \
             patch.object(main, "stop_background_workers", new_callable=AsyncMock), \
             patch.object(main, "get_candles", new_callable=AsyncMock, return_value=candles), \
             patch.object(main, "get_ticker", new_callable=AsyncMock, return_value={
                 "symbol": "BTC/USDT", "last": float(close[-1]), "percentage": 1.2, "quote_volume": 123456.0,
             }), \
             patch.object(main, "analyze_news_sentiment", new_callable=AsyncMock, return_value=sentiment), \
             patch.object(main, "collect_news", new_callable=AsyncMock, return_value={
                 "symbol": "BTC/USDT", "articles": [], "source_status": [],
                 "sentiment_model": {"status": "unavailable"},
                 "impact_prediction": {"status": "insufficient_training_data", "predictions": {}},
             }), \
             patch.object(main, "collect_orderflow", new_callable=AsyncMock, return_value={
                 "symbol": "BTC/USDT", "status": "unavailable", "available": False,
                 "source": "Binance USD-M", "source_status": {},
             }), \
             patch.object(main, "save_news_collection", return_value={"received": 0, "inserted": 0}), \
             patch.object(main, "save_orderflow_snapshot"), \
             patch.object(main, "save_prediction_payloads"), \
             patch.object(main, "record_matured_outcomes", return_value=0), \
             patch.object(main, "predict_technical_horizons", return_value={
                 "available": False, "status": "insufficient_training_data", "predictions": {},
             }), \
             patch.object(main, "build_news_training_samples", return_value=[]), \
             patch.object(main, "predict_news_impact", return_value={
                 "available": False, "status": "insufficient_training_data", "predictions": {},
             }), \
             patch.object(main, "predict_announcement_impact", return_value={
                 "available": False, "status": "insufficient_training_data", "predictions": {},
             }), \
             patch.object(main, "predict_event_sensitivity", return_value={
                 "available": False, "status": "insufficient_training_data", "predictions": {},
             }), \
             patch.object(main, "predict_orderflow", return_value={
                 "available": False, "status": "insufficient_training_data", "predictions": {},
             }), \
             patch.object(main, "create_final_decision", new_callable=AsyncMock, return_value={
                 "available": True, "action": "WAIT", "confidence": 0.0, "summary": "Grok signals mixed.",
                 "usage_monitor": {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30, "model": "grok-4.7", "request_duration_ms": 150, "request_status": "success", "attempts": 1, "provider_reported_cost_usd": None},
             }) as grok_decision, \
             patch.object(main, "save_analysis", return_value=17):
            with TestClient(main.app) as client:
                response = client.post("/api/v1/analyze", json={"symbols": ["BTC/USDT"]})
                openapi_paths = client.get("/openapi.json").json()["paths"]
        self.assertEqual(response.status_code, 200)
        result = response.json()["results"][0]
        self.assertEqual(result["status"], "ok", result.get("error"))
        self.assertEqual(result["id"], 17)
        self.assertEqual(result["ticker"]["quote_volume"], 123456.0)
        self.assertIn("ema_200", result["indicators"])
        self.assertTrue(result["sentiment"]["available"])
        self.assertEqual(result["ai_decision"]["action"], "WAIT")
        self.assertEqual(
            set(result["technical_by_timeframe"]),
            {"5m", "15m", "30m", "1h", "4h", "1d"},
        )
        self.assertEqual(result["grok_usage"]["total_tokens"], 45)
        self.assertEqual(result["grok_usage"]["request_count"], 2)
        self.assertEqual(
            [request["request_type"] for request in result["grok_usage"]["requests"]],
            ["News research", "Final decision"],
        )
        self.assertEqual(result["risk_validation"]["status"], "not_required")
        self.assertIn("news_collection", result)
        self.assertIn("orderflow", result)
        self.assertIn("ensemble", result["predictions"])
        self.assertIn("/api/v1/predictions/outcomes", openapi_paths)
        self.assertNotIn("multi_source_news", grok_decision.await_args.kwargs)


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
    def test_news_market_context_is_persisted_with_its_source_timestamp(self):
        original = history_service.DB_PATH
        with tempfile.TemporaryDirectory() as tmp:
            history_service.DB_PATH = Path(tmp) / "context.sqlite3"
            try:
                history_service.initialize_database()
                history_service.save_news_collection({
                    "symbol": "BTC/USDT", "articles": [], "source_status": [],
                    "retrieved_at_utc": "2026-12-30T12:05:00+00:00",
                    "market_context": {
                        "alternative_me": {
                            "value": 55, "classification": "Neutral",
                            "observed_at_utc": "2026-12-30T12:00:00+00:00",
                        },
                    },
                })
                connection = sqlite3.connect(history_service.DB_PATH)
                try:
                    row = connection.execute(
                        "SELECT observed_at_utc, payload_json FROM news_market_context"
                    ).fetchone()
                finally:
                    connection.close()
                self.assertEqual(row[0], "2026-12-30T12:00:00+00:00")
                self.assertEqual(json.loads(row[1])["value"], 55)
            finally:
                history_service.DB_PATH = original

    def test_save_list_get_delete(self):
        original = history_service.DB_PATH
        with tempfile.TemporaryDirectory() as tmp:
            history_service.DB_PATH = Path(tmp) / "history.sqlite3"
            try:
                history_service.initialize_database()
                saved = history_service.save_analysis({
                    "symbol": "BTC/USDT", "timeframe": "15m", "analyzed_at_utc": "2026-12-28T00:00:00+00:00",
                    "latest_price": 90000, "ai_decision": {
                        "action": "WAIT", "confidence": 0.1, "summary": "Test",
                        "model": "grok-4.7", "take_profit_levels": [],
                    },
                    "ml": {"available": True, "probability_up": 0.5},
                    "sentiment": {"sentiment": "neutral"},
                    "risk_validation": {"status": "not_required", "valid": True},
                    "grok_usage": {"total_tokens": 42},
                })
                self.assertEqual(len(history_service.list_history()), 1)
                self.assertEqual(history_service.get_history_item(saved)["payload"]["id"], saved)
                self.assertEqual(history_service.get_history_item(saved)["payload"]["ai_decision"]["model"], "grok-4.7")
                self.assertEqual(history_service.get_history_item(saved)["payload"]["grok_usage"]["total_tokens"], 42)
                self.assertEqual(history_service.delete_history(saved), 1)
                self.assertEqual(history_service.list_history(), [])
            finally:
                history_service.DB_PATH = original

    def test_startup_migrates_existing_outcome_table_and_stores_all_models(self):
        original = history_service.DB_PATH
        with tempfile.TemporaryDirectory() as tmp:
            history_service.DB_PATH = Path(tmp) / "legacy.sqlite3"
            try:
                history_service.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
                legacy_connection = sqlite3.connect(history_service.DB_PATH)
                try:
                    legacy_connection.execute("""CREATE TABLE prediction_outcomes (
                        prediction_id TEXT NOT NULL, horizon TEXT NOT NULL, target_at_utc TEXT NOT NULL,
                        actual_price REAL, actual_return REAL, outcome_label TEXT, recorded_at_utc TEXT NOT NULL,
                        PRIMARY KEY(prediction_id, horizon))""")
                    legacy_connection.commit()
                finally:
                    legacy_connection.close()
                history_service.initialize_database()
                with history_service._connection() as connection:
                    columns = {row["name"] for row in connection.execute("PRAGMA table_info(prediction_outcomes)")}
                self.assertIn("model_name", columns)
                self.assertIn("predicted_class", columns)
                history_service.save_prediction_payloads(
                    "BTC/USDT", "15m", "2026-12-30T00:00:00+00:00", 100.0,
                    {"models": {
                        "news": {"predictions": {"1h": {"status": "validated", "available": True, "probabilities": {"down": 0.2, "neutral": 0.3, "up": 0.5}}}},
                        "event": {"predictions": {"4h": {"status": "validated", "available": True, "probabilities": {"low": 0.2, "medium": 0.5, "high": 0.3}}}},
                    }, "ensemble": {"predictions": {}}},
                )
                pending = history_service.pending_predictions_for_outcomes("BTC/USDT")
                self.assertEqual([(item["model_name"], item["horizon"]) for item in pending], [("news", "1h")])
            finally:
                history_service.DB_PATH = original


if __name__ == "__main__":
    unittest.main()
