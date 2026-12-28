from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Prime Edge Crypto"
    app_env: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000

    default_symbols: str = "BTC/USDT,ETH/USDT,SOL/USDT"
    default_timeframe: str = "15m"
    default_candle_limit: int = 500
    max_analysis_symbols: int = 8

    xai_api_key: str = ""
    xai_model: str = "grok-4.7"
    xai_base_url: str = "https://api.grok.com/v1"
    xai_enable_web_search: bool = True
    xai_enable_x_search: bool = True
    xai_max_tool_turns: int = 4
    news_lookback_hours: int = 24
    news_max_items: int = 8

    openai_api_key: str = ""
    openai_model: str = "gpt-6.3-astra"
    openai_base_url: str = "https://api.openai.com/v1"

    min_risk_reward: float = 1.5
    history_limit: int = 200
    request_timeout_seconds: int = 60

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    @property
    def default_symbol_list(self) -> list[str]:
        return [x.strip().upper() for x in self.default_symbols.split(",") if x.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
