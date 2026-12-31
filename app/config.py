from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Prime Edge Crypto"
    app_env: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    cors_origins: str = (
        "http://127.0.0.1:5173,http://localhost:5173,"
        "http://127.0.0.1:4173,http://localhost:4173"
    )

    default_symbols: str = "BTC/USDT,ETH/USDT,SOL/USDT"
    default_timeframe: str = "15m"
    default_candle_limit: int = 500
    max_analysis_symbols: int = 8

    xai_api_key: str = ""
    xai_model: str = "grok-4.7"
    xai_enable_web_search: bool = True
    xai_enable_x_search: bool = True
    xai_max_tool_turns: int = 4
    xai_max_retries: int = 2
    news_lookback_hours: int = 72
    news_max_items: int = 8
    news_source_max_articles_per_provider: int = 50
    news_provider_timeout_seconds: int = 10
    news_gdelt_timeout_seconds: int = 8
    asset_aliases_json: str = "{}"
    cryptopanic_api_key: str = ""
    cryptopanic_enabled: bool = False
    coinmarketcal_api_key: str = ""
    coinmarketcal_enabled: bool = False
    coinglass_api_key: str = ""
    coinglass_enabled: bool = False
    binance_market_data_enabled: bool = True
    news_collection_interval_seconds: int = 300
    orderflow_collection_interval_seconds: int = 30
    news_model_name: str = "ProsusAI/finbert"
    finbert_enabled: bool = False
    prediction_min_train_samples: int = 200
    prediction_fee_bps: float = 10.0
    prediction_slippage_bps: float = 5.0
    ensemble_minimum_coverage: float = 0.5
    ensemble_weight_news: float = 0.2
    ensemble_weight_announcement: float = 0.2
    ensemble_weight_event: float = 0.2
    ensemble_weight_orderflow: float = 0.2
    ensemble_weight_technical: float = 0.2

    min_risk_reward: float = 1.5
    history_limit: int = 200
    request_timeout_seconds: int = 60

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    @property
    def default_symbol_list(self) -> list[str]:
        return [x.strip().upper() for x in self.default_symbols.split(",") if x.strip()]

    @property
    def allowed_cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
