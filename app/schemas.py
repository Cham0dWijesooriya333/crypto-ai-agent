from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator

from app.services.asset_registry import resolve_asset_symbol

Timeframe = Literal["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d"]


class HealthResponse(BaseModel):
    status: str
    app: str
    mode: str


class AnalysisRequest(BaseModel):
    symbols: list[str] = Field(default_factory=lambda: ["BTC/USDT", "ETH/USDT", "SOL/USDT"], min_length=1, max_length=8)
    timeframe: Timeframe = "15m"
    candle_limit: int = Field(default=500, ge=220, le=1000)
    news_lookback_hours: int = Field(default=72, ge=1, le=168)
    news_max_items: int = Field(default=8, ge=1, le=20)
    account_equity_usdt: float | None = Field(default=None, gt=0, le=100_000_000)
    risk_per_trade_pct: float = Field(default=1.0, gt=0.05, le=5.0)

    @field_validator("symbols")
    @classmethod
    def clean_symbols(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for raw in values:
            if not raw.strip():
                continue
            try:
                symbol = resolve_asset_symbol(raw)
            except ValueError as exc:
                raise ValueError(f"Invalid asset {raw!r}: {exc}") from exc
            if symbol not in cleaned:
                cleaned.append(symbol)
        if not cleaned:
            raise ValueError("Provide at least one symbol, e.g. BTC/USDT")
        return cleaned


class AnalysisResult(BaseModel):
    id: int | None = None
    status: Literal["ok", "error"] = "ok"
    symbol: str
    timeframe: str
    analyzed_at_utc: str
    latest_price: float | None = None
    market_price_source: str | None = None
    price_change_24h_pct: float | None = None
    ticker: dict[str, Any] = Field(default_factory=dict)
    candle_time_utc: str | None = None
    candles: list[dict[str, Any]] = Field(default_factory=list)
    indicators: dict[str, Any] = Field(default_factory=dict)
    technical: dict[str, Any] = Field(default_factory=dict)
    technical_by_timeframe: dict[str, Any] = Field(default_factory=dict)
    ml: dict[str, Any] = Field(default_factory=dict)
    sentiment: dict[str, Any] = Field(default_factory=dict)
    news_collection: dict[str, Any] = Field(default_factory=dict)
    orderflow: dict[str, Any] = Field(default_factory=dict)
    predictions: dict[str, Any] = Field(default_factory=dict)
    ai_decision: dict[str, Any] = Field(default_factory=dict)
    risk_validation: dict[str, Any] = Field(default_factory=dict)
    risk_sizing: dict[str, Any] = Field(default_factory=dict)
    grok_usage: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    disclaimer: str = "Research output only. No trades are placed. Model outputs can be wrong."


class AnalysisBatchResponse(BaseModel):
    request_id: str
    created_at_utc: str
    results: list[AnalysisResult]
    failures: list[dict[str, str]] = Field(default_factory=list)
    disclaimer: str = "Educational market research only; not financial advice or an instruction to trade."


class HistoryItem(BaseModel):
    id: int
    created_at_utc: str
    symbol: str
    timeframe: str
    action: str
    latest_price: float | None = None
    confidence: float | None = None
    summary: str | None = None


class HistoryDetail(BaseModel):
    id: int
    created_at_utc: str
    symbol: str
    timeframe: str
    payload: dict[str, Any]


class DirectionalMLPrediction(BaseModel):
    available: bool = False
    status: str
    probabilities: dict[str, float] | None = None
    direction: str | None = None
    model: str | None = None
    calibration_status: str | None = None
    historical_samples: int = 0
    holdout_samples: int | None = None
    message: str | None = None


class MarketImpactArticle(BaseModel):
    symbol: str
    article_id: str
    headline: str
    description: str = ""
    source: str
    source_id: str
    original_url: str
    published_at_utc: str | None = None
    retrieved_at_utc: str
    category: str = "other"
    sentiment: str = "unknown"
    sentiment_method: str = "unavailable"
    sentiment_score: float | None = None
    asset_relevance: float | None = None
    freshness: str = "unknown"
    impact: str = "unknown"
    source_quality: str = "unrated"
    impact_prediction: dict[str, DirectionalMLPrediction] = Field(default_factory=dict)
    prediction_horizons: dict[str, str] = Field(default_factory=dict)
    confidence_status: str = "unavailable"
    explanation: str


class MarketImpactSummary(BaseModel):
    total_relevant_articles: int = 0
    positive: int = 0
    negative: int = 0
    neutral: int = 0
    high_impact_events: int = 0
    deduplicated_articles: int = 0
    sentiment_percentages: dict[str, float] | None = None
    latest_update_utc: str | None = None


class MarketImpactResponse(BaseModel):
    status: str
    symbol: str
    retrieved_at_utc: str
    refresh_interval_seconds: int
    scan_status: str
    summary: MarketImpactSummary
    articles: list[MarketImpactArticle] = Field(default_factory=list)
    source_status: list[dict[str, Any]] = Field(default_factory=list)
    sentiment_model: dict[str, Any] = Field(default_factory=dict)
    overall_prediction: dict[str, Any] = Field(default_factory=dict)
    technical_prediction: dict[str, Any] = Field(default_factory=dict)
    orderflow: dict[str, Any] = Field(default_factory=dict)
    market_context: dict[str, Any] = Field(default_factory=dict)
    training_samples_added: int = 0
    data_warnings: list[str] = Field(default_factory=list)
