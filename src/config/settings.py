"""Application settings loaded from environment variables and .env."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_FEISHU_WEBHOOK_HOSTS = frozenset({"open.feishu.cn", "open.larksuite.com"})
_FEISHU_WEBHOOK_PATH_PREFIX = "/open-apis/bot/v2/hook/"
_FEISHU_WEBHOOK_TOKEN_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
)


class Settings(BaseSettings):
    """Runtime settings for MacroFlow Copilot Phase 1 ingestion and storage."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        hide_input_in_errors=True,
    )

    fred_api_key: str | None = Field(default=None, alias="FRED_API_KEY")
    cftc_app_token: str | None = Field(default=None, alias="CFTC_APP_TOKEN")
    databento_api_key: str | None = Field(default=None, alias="DATABENTO_API_KEY")

    llm_provider: Literal["mock", "openai_compat", "anthropic_compat", "gemini"] = Field(
        default="mock", alias="LLM_PROVIDER"
    )
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    anthropic_version: str = Field(default="2023-06-01", alias="ANTHROPIC_VERSION")
    llm_api_key: str | None = Field(default=None, alias="LLM_API_KEY")
    llm_base_url: str | None = Field(default=None, alias="LLM_BASE_URL")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0, alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=4096, ge=256, le=65536, alias="LLM_MAX_TOKENS")
    llm_timeout_s: float = Field(default=60.0, gt=0.0, alias="LLM_TIMEOUT_SECONDS")

    feishu_webhook_url: SecretStr | None = Field(default=None, alias="FEISHU_WEBHOOK_URL")
    feishu_signing_secret: SecretStr | None = Field(default=None, alias="FEISHU_SIGNING_SECRET")
    feishu_timeout_seconds: float = Field(
        default=3.0, gt=0.0, le=5.0, alias="FEISHU_TIMEOUT_SECONDS"
    )

    db_path: Path = Field(default=Path("data/macroflow.duckdb"), alias="MACROFLOW_DB_PATH")
    parquet_dir: Path = Field(default=Path("data/parquet"), alias="MACROFLOW_PARQUET_DIR")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    http_timeout_s: float = Field(default=30.0, gt=0.0)
    http_max_retries: int = Field(default=3, ge=0, le=10)
    fred_max_requests_per_minute: int = Field(default=100, ge=1, lt=120)

    fred_base_url: str = "https://api.stlouisfed.org/fred/series/observations"
    nyfed_api_base_url: str = "https://markets.newyorkfed.org/api"
    nyfed_acm_url: str = (
        "https://www.newyorkfed.org/medialibrary/media/research/data_indicators/ACMTermPremium.xls"
    )
    nyfed_rde_url: str = (
        "https://www.newyorkfed.org/medialibrary/media/research/data_indicators/RDE_data.xlsx"
    )
    treasury_dts_url: str = (
        "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/operating_cash_balance"
    )
    treasury_auctions_url: str = (
        "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/treasury_securities_auctions_v2"
    )
    ofr_stfm_url: str = "https://data.financialresearch.gov/v1/series/full"
    ofr_fsi_csv_url: str = (
        "https://www.financialresearch.gov/financial-stress-index/data/fsi.csv"
    )
    fed_ebp_csv_url: str = (
        "https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv"
    )
    cftc_soda_base_url: str = "https://publicreporting.cftc.gov/resource"
    stooq_csv_url: str = "https://stooq.com/q/d/l/"
    binance_vision_base_url: str = "https://data-api.binance.vision/api/v3/klines"
    coinbase_exchange_base_url: str = "https://api.exchange.coinbase.com"

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalize_llm_provider(cls, v: object) -> object:
        if isinstance(v, str):
            norm = v.strip().lower()
            aliases = {
                "openai": "openai_compat",
                "anthropic": "anthropic_compat",
                "claude": "anthropic_compat",
            }
            return aliases.get(norm, norm)
        return v

    @field_validator(
        "fred_api_key",
        "cftc_app_token",
        "databento_api_key",
        "gemini_api_key",
        "openai_api_key",
        "anthropic_api_key",
        "llm_api_key",
        "llm_base_url",
        "feishu_webhook_url",
        "feishu_signing_secret",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @model_validator(mode="after")
    def _validate_feishu_config(self) -> Settings:
        webhook = self.feishu_webhook_url
        secret = self.feishu_signing_secret
        if webhook is None and secret is None:
            return self
        if webhook is None:
            raise ValueError("FEISHU_SIGNING_SECRET 已配置但 FEISHU_WEBHOOK_URL 为空；两项必须同时配置或同时留空")
        if secret is None:
            raise ValueError("FEISHU_WEBHOOK_URL 已配置但 FEISHU_SIGNING_SECRET 为空；拒绝无签名发送")
        self._validate_feishu_webhook_url(webhook.get_secret_value())
        return self

    @staticmethod
    def _validate_feishu_webhook_url(url: str) -> None:
        message = (
            "FEISHU_WEBHOOK_URL 格式无效：仅允许飞书官方 HTTPS 自定义机器人 webhook 地址"
            f"（https://open.feishu.cn{_FEISHU_WEBHOOK_PATH_PREFIX}<token>），"
            "禁止其他 host、端口、userinfo、查询串或 fragment"
        )
        if url != url.strip() or any(ord(ch) < 0x21 or ord(ch) == 0x7F for ch in url):
            raise ValueError(message)
        try:
            parts = urlsplit(url)
            port = parts.port
        except ValueError:
            raise ValueError(message) from None
        if parts.scheme != "https" or parts.hostname not in _FEISHU_WEBHOOK_HOSTS:
            raise ValueError(message)
        if parts.username is not None or parts.password is not None or port is not None:
            raise ValueError(message)
        if parts.query or parts.fragment or "?" in url or "#" in url:
            raise ValueError(message)
        if not parts.path.startswith(_FEISHU_WEBHOOK_PATH_PREFIX):
            raise ValueError(message)
        token = parts.path[len(_FEISHU_WEBHOOK_PATH_PREFIX):]
        if not token or any(ch not in _FEISHU_WEBHOOK_TOKEN_CHARS for ch in token):
            raise ValueError(message)
