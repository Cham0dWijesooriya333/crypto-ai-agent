from __future__ import annotations
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "analysis_history.sqlite3"


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout=15000")
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


@contextmanager
def _connection():
    connection = _connect()
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database():
    with _connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at_utc TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                action TEXT NOT NULL,
                latest_price REAL,
                confidence REAL,
                summary TEXT,
                payload_json TEXT NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses(created_at_utc DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analyses_symbol ON analyses(symbol, created_at_utc DESC)")
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS news_sources (
                source_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                last_retrieved_at_utc TEXT,
                details_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS news_market_context (
                context_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                source_id TEXT NOT NULL,
                observed_at_utc TEXT,
                retrieved_at_utc TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_news_context_symbol_time
                ON news_market_context(symbol, observed_at_utc DESC);
            CREATE TABLE IF NOT EXISTS news_articles (
                article_id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                url TEXT NOT NULL,
                published_at_utc TEXT,
                retrieved_at_utc TEXT NOT NULL,
                currencies_json TEXT NOT NULL DEFAULT '[]',
                payload_json TEXT NOT NULL,
                FOREIGN KEY(source_id) REFERENCES news_sources(source_id)
            );
            CREATE INDEX IF NOT EXISTS idx_news_published ON news_articles(published_at_utc DESC);
            CREATE TABLE IF NOT EXISTS news_sentiment (
                article_id TEXT PRIMARY KEY,
                sentiment TEXT NOT NULL,
                probabilities_json TEXT NOT NULL DEFAULT '{}',
                event_category TEXT NOT NULL,
                asset_relevance REAL,
                novelty TEXT NOT NULL,
                urgency TEXT NOT NULL,
                source_quality TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                FOREIGN KEY(article_id) REFERENCES news_articles(article_id)
            );
            CREATE TABLE IF NOT EXISTS news_impact_predictions (
                article_id TEXT NOT NULL,
                horizon TEXT NOT NULL,
                status TEXT NOT NULL,
                probabilities_json TEXT NOT NULL DEFAULT '{}',
                model_run_id TEXT,
                created_at_utc TEXT NOT NULL,
                PRIMARY KEY(article_id, horizon)
            );
            CREATE TABLE IF NOT EXISTS announcements (
                announcement_id TEXT PRIMARY KEY,
                article_id TEXT NOT NULL UNIQUE,
                category TEXT NOT NULL,
                effective_at_utc TEXT,
                payload_json TEXT NOT NULL,
                FOREIGN KEY(article_id) REFERENCES news_articles(article_id)
            );
            CREATE TABLE IF NOT EXISTS scheduled_events (
                event_key TEXT PRIMARY KEY,
                article_id TEXT NOT NULL,
                asset_symbol TEXT,
                event_category TEXT NOT NULL,
                event_at_utc TEXT,
                event_date_display TEXT,
                is_estimated INTEGER,
                retrieved_at_utc TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                FOREIGN KEY(article_id) REFERENCES news_articles(article_id)
            );
            CREATE TABLE IF NOT EXISTS coinglass_metrics (
                metric_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                source TEXT NOT NULL,
                measured_at_utc TEXT,
                retrieved_at_utc TEXT NOT NULL,
                value_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS orderflow_snapshots (
                snapshot_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                source TEXT NOT NULL,
                observed_at_utc TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_orderflow_symbol_time ON orderflow_snapshots(symbol, observed_at_utc DESC);
            CREATE TABLE IF NOT EXISTS technical_predictions (
                prediction_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                horizon TEXT NOT NULL,
                predicted_at_utc TEXT NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ensemble_predictions (
                prediction_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                horizon TEXT NOT NULL,
                predicted_at_utc TEXT NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS model_predictions (
                prediction_id TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                symbol TEXT NOT NULL,
                horizon TEXT NOT NULL,
                predicted_at_utc TEXT NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS model_training_runs (
                model_run_id TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                status TEXT NOT NULL,
                train_samples INTEGER NOT NULL DEFAULT 0,
                calibration_samples INTEGER NOT NULL DEFAULT 0,
                holdout_samples INTEGER NOT NULL DEFAULT 0,
                started_at_utc TEXT NOT NULL,
                completed_at_utc TEXT,
                metrics_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS prediction_training_samples (
                model_name TEXT NOT NULL,
                symbol TEXT NOT NULL,
                horizon TEXT NOT NULL,
                sample_id TEXT NOT NULL,
                observed_at_utc TEXT NOT NULL,
                target_at_utc TEXT NOT NULL,
                features_json TEXT NOT NULL,
                label INTEGER NOT NULL CHECK(label IN (0, 1, 2)),
                actual_return REAL,
                PRIMARY KEY(model_name, symbol, horizon, sample_id)
            );
            CREATE TABLE IF NOT EXISTS prediction_outcomes (
                prediction_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                horizon TEXT NOT NULL,
                target_at_utc TEXT NOT NULL,
                actual_price REAL,
                actual_return REAL,
                outcome_label TEXT,
                predicted_class TEXT,
                recorded_at_utc TEXT NOT NULL,
                PRIMARY KEY(prediction_id, horizon)
            );
            CREATE TABLE IF NOT EXISTS grok_decisions (
                analysis_id INTEGER PRIMARY KEY,
                model TEXT,
                action TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                FOREIGN KEY(analysis_id) REFERENCES analyses(id) ON DELETE CASCADE
            );
        """)
        _ensure_column(conn, "prediction_outcomes", "model_name", "TEXT NOT NULL DEFAULT 'unknown'")
        _ensure_column(conn, "prediction_outcomes", "predicted_class", "TEXT")


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
    if column not in columns:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def save_analysis(payload: dict[str, Any]) -> int:
    decision = payload.get("ai_decision", {}) or {}
    action = str(decision.get("action") or "WAIT")
    created = payload.get("analyzed_at_utc") or datetime.now(timezone.utc).isoformat()
    with _connection() as conn:
        cursor = conn.execute(
            "INSERT INTO analyses (created_at_utc, symbol, timeframe, action, latest_price, confidence, summary, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (created, payload.get("symbol", ""), payload.get("timeframe", ""), action,
             payload.get("latest_price"), decision.get("confidence"), decision.get("summary"),
             json.dumps(payload, ensure_ascii=False, default=str)),
        )
        analysis_id = int(cursor.lastrowid)
        conn.execute(
            "INSERT INTO grok_decisions (analysis_id, model, action, created_at_utc, payload_json) VALUES (?, ?, ?, ?, ?)",
            (analysis_id, decision.get("model"), action, created, json.dumps(decision, ensure_ascii=False, default=str)),
        )
        return analysis_id


def save_news_collection(collection: dict[str, Any]) -> dict[str, int]:
    articles = collection.get("articles", [])
    sources = collection.get("source_status", [])
    market_context = collection.get("market_context", {})
    symbol = str(collection.get("symbol") or "")
    inserted = 0
    with _connection() as conn:
        for source in sources:
            conn.execute(
                """INSERT INTO news_sources (source_id, status, last_retrieved_at_utc, details_json)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(source_id) DO UPDATE SET status=excluded.status,
                   last_retrieved_at_utc=excluded.last_retrieved_at_utc,
                   details_json=excluded.details_json""",
                (source["source"], source["status"], source.get("retrieved_at_utc"),
                 json.dumps(source, ensure_ascii=False, default=str)),
            )
        if isinstance(market_context, dict):
            for source_id, context in market_context.items():
                 if not isinstance(context, dict):
                     continue
                 observed = str(context.get("observed_at_utc") or collection.get("retrieved_at_utc") or
                                datetime.now(timezone.utc).isoformat())
                 retrieved = str(collection.get("retrieved_at_utc") or datetime.now(timezone.utc).isoformat())
                 context_id = f"{symbol}:{source_id}:{observed}"
                 conn.execute(
                     """INSERT OR REPLACE INTO news_market_context
                        (context_id, symbol, source_id, observed_at_utc, retrieved_at_utc, payload_json)
                        VALUES (?, ?, ?, ?, ?, ?)""",
                     (context_id, symbol, source_id, context.get("observed_at_utc"), retrieved,
                      json.dumps(context, ensure_ascii=False, default=str)),
                 )
        for article in articles:
            source_id = article["source_id"]
            conn.execute(
                """INSERT OR IGNORE INTO news_sources (source_id, status, last_retrieved_at_utc)
                   VALUES (?, 'ok', ?)""",
                (source_id, article.get("retrieved_at_utc")),
            )
            cursor = conn.execute(
                """INSERT OR IGNORE INTO news_articles
                   (article_id, source_id, title, description, url, published_at_utc,
                    retrieved_at_utc, currencies_json, payload_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (article["article_id"], source_id, article["title"], article.get("description", ""),
                 article["url"], article.get("published_at_utc"), article["retrieved_at_utc"],
                 json.dumps(article.get("currencies", [])), json.dumps(article, ensure_ascii=False, default=str)),
            )
            if cursor.rowcount:
                inserted += 1
            conn.execute(
                """INSERT OR REPLACE INTO news_sentiment
                   (article_id, sentiment, probabilities_json, event_category, asset_relevance,
                    novelty, urgency, source_quality, payload_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (article["article_id"], article.get("sentiment", "unavailable"),
                 json.dumps(article.get("sentiment_probabilities", {})), article.get("event_category", "other"),
                 article.get("asset_relevance"), article.get("novelty", "unscored"),
                 article.get("urgency", "unscored"), article.get("source_quality", "unrated"),
                 json.dumps(article, ensure_ascii=False, default=str)),
            )
            if source_id == "binance_announcements":
                conn.execute(
                    """INSERT OR REPLACE INTO announcements
                       (announcement_id, article_id, category, effective_at_utc, payload_json)
                       VALUES (?, ?, ?, ?, ?)""",
                    (article["article_id"], article["article_id"], article.get("event_category", "other"),
                     article.get("event_at_utc"), json.dumps(article, ensure_ascii=False, default=str)),
                )
            if article.get("event_at_utc") or article.get("event_date_display"):
                conn.execute(
                    """INSERT OR REPLACE INTO scheduled_events
                       (event_key, article_id, asset_symbol, event_category, event_at_utc,
                        event_date_display, is_estimated, retrieved_at_utc, payload_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (article["article_id"], article["article_id"],
                     (article.get("currencies") or [None])[0], article.get("event_category", "other"),
                     article.get("event_at_utc"), article.get("event_date_display"),
                     int(bool(article.get("event_date_estimated"))), article["retrieved_at_utc"],
                     json.dumps(article, ensure_ascii=False, default=str)),
                )
    return {"received": len(articles), "inserted": inserted, "deduplicated": max(0, len(articles) - inserted)}


def load_news_source_statuses() -> dict[str, dict[str, Any]]:
    with _connection() as conn:
        rows = conn.execute(
            "SELECT source_id, status, last_retrieved_at_utc, details_json FROM news_sources"
        ).fetchall()
    statuses: dict[str, dict[str, Any]] = {}
    for row in rows:
        try:
            details = json.loads(row["details_json"])
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(details, dict):
            previous = dict(details)
            if (
                not previous.get("last_successful_scan")
                and str(row["status"]).lower() in {"ok", "no_items", "success_with_results", "success_no_matches"}
            ):
                previous["last_successful_scan"] = row["last_retrieved_at_utc"]
            statuses[str(row["source_id"])] = previous
    return statuses


def save_prediction_samples(samples: list[dict[str, Any]]) -> int:
    if not samples:
        return 0
    with _connection() as conn:
        count = 0
        for sample in samples:
            cursor = conn.execute(
                """INSERT OR IGNORE INTO prediction_training_samples
                   (model_name, symbol, horizon, sample_id, observed_at_utc, target_at_utc,
                    features_json, label, actual_return)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (sample["model_name"], sample["symbol"], sample["horizon"], sample["sample_id"],
                 sample["observed_at_utc"], sample["target_at_utc"],
                 json.dumps(sample["features"], ensure_ascii=False, default=str),
                 int(sample["label"]), sample.get("actual_return")),
            )
            count += max(cursor.rowcount, 0)
        return count


def load_prediction_samples(model_name: str, symbol: str, horizon: str) -> list[dict[str, Any]]:
    with _connection() as conn:
        rows = conn.execute(
            """SELECT sample_id, observed_at_utc, target_at_utc, features_json, label, actual_return
               FROM prediction_training_samples
               WHERE model_name = ? AND symbol = ? AND horizon = ?
               ORDER BY observed_at_utc ASC""",
            (model_name, symbol.upper(), horizon),
        ).fetchall()
    return [{
        "sample_id": row["sample_id"],
        "observed_at_utc": row["observed_at_utc"],
        "target_at_utc": row["target_at_utc"],
        "features": json.loads(row["features_json"]),
        "label": row["label"],
        "actual_return": row["actual_return"],
    } for row in rows]


def save_model_training_run(run: dict[str, Any]) -> None:
    with _connection() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO model_training_runs
               (model_run_id, model_name, status, train_samples, calibration_samples,
                holdout_samples, started_at_utc, completed_at_utc, metrics_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run["model_run_id"], run["model_name"], run["status"],
             int(run.get("training_samples", 0)), int(run.get("calibration_samples", 0)),
             int(run.get("holdout_samples", 0)), run["started_at_utc"],
             run.get("completed_at_utc"), json.dumps(run, ensure_ascii=False, default=str)),
        )


def save_orderflow_snapshot(snapshot: dict[str, Any]) -> None:
    symbol = str(snapshot.get("symbol") or "")
    source = str(snapshot.get("source") or "unknown")
    observed = str(snapshot.get("observed_at_utc") or datetime.now(timezone.utc).isoformat())
    snapshot_id = f"{symbol}:{source}:{observed}"
    with _connection() as conn:
        conn.execute(
            """INSERT OR IGNORE INTO orderflow_snapshots
               (snapshot_id, symbol, source, observed_at_utc, payload_json)
               VALUES (?, ?, ?, ?, ?)""",
            (snapshot_id, symbol, source, observed,
             json.dumps(snapshot, ensure_ascii=False, default=str)),
        )


def list_orderflow_snapshots(symbol: str, limit: int = 20_000) -> list[dict[str, Any]]:
    with _connection() as conn:
        rows = conn.execute(
            """SELECT observed_at_utc, payload_json FROM orderflow_snapshots
               WHERE symbol = ? ORDER BY observed_at_utc DESC LIMIT ?""",
            (symbol.upper(), max(1, min(int(limit), 20_000))),
        ).fetchall()
    snapshots = []
    for row in rows:
        try:
            payload = json.loads(row["payload_json"])
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            snapshots.append(payload)
    return list(reversed(snapshots))


def save_prediction_payloads(
    symbol: str, timeframe: str, predicted_at_utc: str, reference_price: float,
    payload: dict[str, Any],
) -> None:
    models = payload.get("models") if isinstance(payload.get("models"), dict) else {}
    technical = models.get("technical") if isinstance(models.get("technical"), dict) else {}
    ensemble = payload.get("ensemble") if isinstance(payload.get("ensemble"), dict) else {}
    with _connection() as conn:
        for model_name, model in models.items():
            if not isinstance(model, dict):
                continue
            for horizon, prediction in (model.get("predictions") or {}).items():
                prediction_id = f"{symbol}:{model_name}:{horizon}:{predicted_at_utc}"
                conn.execute(
                    """INSERT OR REPLACE INTO model_predictions
                       (prediction_id, model_name, symbol, horizon, predicted_at_utc, status, payload_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (prediction_id, model_name, symbol, horizon, predicted_at_utc,
                     str(prediction.get("status", "unavailable")),
                     json.dumps({**prediction, "reference_price": reference_price}, ensure_ascii=False, default=str)),
                )
        for horizon, prediction in (ensemble.get("predictions") or {}).items():
            prediction_id = f"{symbol}:ensemble:{horizon}:{predicted_at_utc}"
            conn.execute(
                """INSERT OR REPLACE INTO model_predictions
                   (prediction_id, model_name, symbol, horizon, predicted_at_utc, status, payload_json)
                   VALUES (?, 'ensemble', ?, ?, ?, ?, ?)""",
                (prediction_id, symbol, horizon, predicted_at_utc,
                 str(prediction.get("status", "unavailable")),
                 json.dumps({**prediction, "reference_price": reference_price}, ensure_ascii=False, default=str)),
            )
        for horizon, prediction in (technical.get("predictions") or {}).items():
            source_timeframe = prediction.get("source_timeframe", timeframe)
            conn.execute(
                """INSERT INTO technical_predictions
                   (prediction_id, symbol, timeframe, horizon, predicted_at_utc, status, payload_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (f"{symbol}:{source_timeframe}:{horizon}:{predicted_at_utc}", symbol, source_timeframe,
                 horizon, predicted_at_utc, str(prediction.get("status", "unavailable")),
                 json.dumps({**prediction, "reference_price": reference_price}, ensure_ascii=False, default=str)),
            )
        for horizon, prediction in (ensemble.get("predictions") or {}).items():
            conn.execute(
                """INSERT INTO ensemble_predictions
                   (prediction_id, symbol, horizon, predicted_at_utc, status, payload_json)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (f"{symbol}:{horizon}:{predicted_at_utc}", symbol, horizon, predicted_at_utc,
                 str(prediction.get("status", "unavailable")),
                 json.dumps({**prediction, "reference_price": reference_price}, ensure_ascii=False, default=str)),
            )


def pending_predictions_for_outcomes(symbol: str) -> list[dict[str, Any]]:
    with _connection() as conn:
        rows = conn.execute(
            """SELECT model_name, prediction_id, horizon, predicted_at_utc, payload_json
               FROM model_predictions p
               WHERE symbol = ? AND status IN ('validated', 'weighted_available')
                 AND model_name != 'event'
                 AND NOT EXISTS (
                     SELECT 1 FROM prediction_outcomes o
                     WHERE o.prediction_id = p.prediction_id AND o.horizon = p.horizon
                 )
               UNION ALL
               SELECT p.model_name, p.prediction_id, p.horizon, p.predicted_at_utc, p.payload_json
               FROM (
                   SELECT 'technical' AS model_name, prediction_id, symbol, horizon,
                          predicted_at_utc, status, payload_json FROM technical_predictions
                   UNION ALL
                   SELECT 'ensemble' AS model_name, prediction_id, symbol, horizon,
                          predicted_at_utc, status, payload_json FROM ensemble_predictions
               ) p
               WHERE symbol = ? AND status IN ('validated', 'weighted_available')
                 AND NOT EXISTS (SELECT 1 FROM model_predictions m WHERE m.prediction_id = p.prediction_id)
                 AND NOT EXISTS (
                     SELECT 1 FROM model_predictions m
                     WHERE m.model_name = p.model_name AND m.symbol = p.symbol
                       AND m.horizon = p.horizon AND m.predicted_at_utc = p.predicted_at_utc
                 )
                 AND NOT EXISTS (
                     SELECT 1 FROM prediction_outcomes o
                     WHERE o.prediction_id = p.prediction_id AND o.horizon = p.horizon
                 )
               ORDER BY predicted_at_utc ASC""",
            (symbol.upper(), symbol.upper()),
        ).fetchall()
    return [{
        "model_name": row["model_name"],
        "prediction_id": row["prediction_id"],
        "horizon": row["horizon"],
        "predicted_at_utc": row["predicted_at_utc"],
        "payload": json.loads(row["payload_json"]),
    } for row in rows]


def save_prediction_outcome(outcome: dict[str, Any]) -> None:
    with _connection() as conn:
        conn.execute(
            """INSERT OR IGNORE INTO prediction_outcomes
               (prediction_id, model_name, horizon, target_at_utc, actual_price,
                actual_return, outcome_label, predicted_class, recorded_at_utc)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (outcome["prediction_id"], outcome["model_name"], outcome["horizon"],
             outcome["target_at_utc"], outcome["actual_price"], outcome["actual_return"],
             outcome["outcome_label"], outcome.get("predicted_class"),
             outcome["recorded_at_utc"]),
        )


def list_prediction_outcomes(symbol: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    query =     """SELECT o.model_name, o.horizon, o.target_at_utc, o.actual_price,
              o.actual_return, o.outcome_label, o.predicted_class, o.recorded_at_utc,
              COALESCE(m.symbol, t.symbol, e.symbol) AS symbol
               FROM prediction_outcomes o
               LEFT JOIN model_predictions m ON m.prediction_id = o.prediction_id
               LEFT JOIN technical_predictions t ON t.prediction_id = o.prediction_id
               LEFT JOIN ensemble_predictions e ON e.prediction_id = o.prediction_id"""
    params: list[Any] = []
    if symbol:
        query += " WHERE COALESCE(m.symbol, t.symbol, e.symbol) = ?"
        params.append(symbol.upper())
    query += " ORDER BY o.recorded_at_utc DESC LIMIT ?"
    params.append(max(1, min(int(limit), 500)))
    with _connection() as conn:
        return [dict(row) for row in conn.execute(query, params).fetchall()]


def list_history(limit: int = 50, symbol: str | None = None) -> list[dict]:
    limit = max(1, min(int(limit), 200))
    with _connection() as conn:
        if symbol:
            rows = conn.execute(
                "SELECT id, created_at_utc, symbol, timeframe, action, latest_price, confidence, summary FROM analyses WHERE symbol = ? ORDER BY id DESC LIMIT ?",
                (symbol.upper(), limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, created_at_utc, symbol, timeframe, action, latest_price, confidence, summary FROM analyses ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]


def get_history_item(item_id: int) -> dict | None:
    with _connection() as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (item_id,)).fetchone()
        if not row:
            return None
        payload = json.loads(row["payload_json"])
        payload["id"] = row["id"]
        return {
            "id": row["id"], "created_at_utc": row["created_at_utc"],
            "symbol": row["symbol"], "timeframe": row["timeframe"],
            "payload": payload,
        }


def delete_history(item_id: int | None = None) -> int:
    with _connection() as conn:
        if item_id is None:
            cursor = conn.execute("DELETE FROM analyses")
        else:
            cursor = conn.execute("DELETE FROM analyses WHERE id = ?", (item_id,))
        return int(cursor.rowcount)
