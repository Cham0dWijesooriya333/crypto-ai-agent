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
        return int(cursor.lastrowid)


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
