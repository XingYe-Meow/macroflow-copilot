"""Broker-free daily market price adapter (close-only, zero technical analysis).

- Equities/ETFs (QQQ, GLD, SPY, TLT): yfinance primary -> Stooq CSV fallback.
- BTC (365-day UTC calendar): Binance Vision mirror primary
  (https://data-api.binance.vision/api/v3/klines) -> Coinbase Exchange fallback.
- US10Y: explicitly reuses FRED:DGS10 (no duplicate scraping).
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from src.analytics.efficiency_suite.schemas import (
    EfficiencyTimeframeLiteral,
    OhlcvBar,
)
from src.config.series_registry import SERIES_REGISTRY, CanonicalUnit, RawUnit, ReleaseScheduleRule
from src.config.settings import Settings
from src.ingestion.base import (
    BaseIngestor,
    IngestionError,
    SchemaDriftError,
    compute_release_timestamp,
)
from src.storage.models import RawSeriesRecord, parse_optional_float

YFinanceFetcher = Callable[[str, date, date], pd.DataFrame]

SUPPORTED_EQUITY_TICKERS: frozenset[str] = frozenset({"QQQ", "GLD", "SPY", "TLT"})

US_EASTERN = ZoneInfo("America/New_York")
_YAHOO_INTRADAY_MAX_LOOKBACK_DAYS = 720
_BINANCE_INTERVAL_MAP: dict[str, tuple[str, int]] = {
    "1H": ("1h", 3_600_000),
    "4H": ("4h", 14_400_000),
    "1D": ("1d", 86_400_000),
}


def yahoo_daily_request(
    ticker: str, start_date: date, end_date: date
) -> tuple[str, dict[str, str | int]]:
    """Build a chart request shared by both daily price consumers."""
    return f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}", {
        "period1": int(datetime.combine(start_date, datetime.min.time(), tzinfo=UTC).timestamp()),
        "period2": int(
            datetime.combine(
                end_date + timedelta(days=1), datetime.min.time(), tzinfo=UTC
            ).timestamp()
        ),
        "interval": "1d",
        "includeAdjustedClose": "true",
    }


def resolve_us10y_series_id() -> str:
    """US10Y strictly reuses FRED:DGS10 rather than duplicate scraping."""
    return "FRED:DGS10"


def _default_yfinance_fetcher(ticker: str, start_date: date, end_date: date) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(
        ticker,
        start=start_date.isoformat(),
        end=(end_date + timedelta(days=1)).isoformat(),
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    return df


def _validate_positive_close(close: float | None, symbol: str, obs_dt: date) -> float:
    if close is None or math.isnan(close) or close <= 0.0:
        raise IngestionError(
            f"Invalid non-positive/NaN close price for {symbol} on {obs_dt}: {close!r}"
        )
    return float(close)


class MarketPricesAdapter(BaseIngestor):
    """Broker-free close-only daily price adapter."""

    def __init__(
        self,
        settings: Settings,
        client: httpx.Client | None = None,
        yfinance_fetcher: YFinanceFetcher | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        self.settings = settings
        self._yf_fetcher = yfinance_fetcher or _default_yfinance_fetcher
        super().__init__(
            client=client,
            timeout_s=settings.http_timeout_s,
            max_retries=settings.http_max_retries,
            sleeper=sleeper if sleeper is not None else __import__("time").sleep,
        )

    def _parse_yfinance_df(
        self,
        ticker: str,
        df: pd.DataFrame,
    ) -> list[RawSeriesRecord]:
        if df is None or df.empty:
            raise IngestionError(f"yfinance returned empty DataFrame for {ticker}")

        close_series: pd.Series
        if isinstance(df.columns, pd.MultiIndex):
            if ("Close", ticker) in df.columns:
                close_series = df[("Close", ticker)]
            elif "Close" in df.columns.get_level_values(0):
                close_series = df["Close"].iloc[:, 0]
            else:
                raise SchemaDriftError(f"yfinance MultiIndex missing Close column for {ticker}")
        else:
            if "Close" not in df.columns:
                raise SchemaDriftError(f"yfinance DataFrame missing Close column for {ticker}")
            close_series = df["Close"]

        seen_dates: set[date] = set()
        records: list[RawSeriesRecord] = []
        for idx, raw_close in close_series.items():
            obs_dt = pd.to_datetime(idx).date()
            if obs_dt in seen_dates:
                raise IngestionError(f"Duplicate date {obs_dt} in yfinance output for {ticker}")
            seen_dates.add(obs_dt)
            close = _validate_positive_close(parse_optional_float(raw_close), ticker, obs_dt)
            records.append(
                RawSeriesRecord(
                    series_id=f"MKT:{ticker}",
                    source="MARKET",
                    observation_date=obs_dt,
                    release_timestamp=compute_release_timestamp(
                        obs_dt, ReleaseScheduleRule.US_EQUITY_CLOSE_1600_ET
                    ),
                    value=close,
                    metadata={
                        "raw_unit": RawUnit.USD_PRICE.value,
                        "canonical_unit": CanonicalUnit.USD_PRICE.value,
                        "unit_multiplier": 1.0,
                        "provider": "yfinance",
                        "calendar": "US_TRADING_DAYS_252",
                    },
                )
            )
        return sorted(records, key=lambda r: r.observation_date)

    def _fetch_stooq_csv(
        self, ticker: str, start_date: date, end_date: date
    ) -> list[RawSeriesRecord]:
        csv_text = self.get_text(
            self.settings.stooq_csv_url,
            params={"s": f"{ticker.lower()}.us", "i": "d"},
        )
        reader = csv.DictReader(io.StringIO(csv_text))
        if (
            reader.fieldnames is None
            or "Date" not in reader.fieldnames
            or "Close" not in reader.fieldnames
        ):
            raise SchemaDriftError(
                f"Stooq CSV for {ticker} missing Date/Close headers (found {reader.fieldnames})"
            )
        seen_dates: set[date] = set()
        records: list[RawSeriesRecord] = []
        for row in reader:
            raw_dt = (row.get("Date") or "").strip()
            if not raw_dt:
                continue
            obs_dt = date.fromisoformat(raw_dt)
            if obs_dt < start_date or obs_dt > end_date:
                continue
            if obs_dt in seen_dates:
                raise IngestionError(f"Duplicate date {obs_dt} in Stooq CSV for {ticker}")
            seen_dates.add(obs_dt)
            close = _validate_positive_close(parse_optional_float(row.get("Close")), ticker, obs_dt)
            records.append(
                RawSeriesRecord(
                    series_id=f"MKT:{ticker}",
                    source="MARKET",
                    observation_date=obs_dt,
                    release_timestamp=compute_release_timestamp(
                        obs_dt, ReleaseScheduleRule.US_EQUITY_CLOSE_1600_ET
                    ),
                    value=close,
                    metadata={
                        "raw_unit": RawUnit.USD_PRICE.value,
                        "canonical_unit": CanonicalUnit.USD_PRICE.value,
                        "unit_multiplier": 1.0,
                        "provider": "stooq",
                        "calendar": "US_TRADING_DAYS_252",
                    },
                )
            )
        if not records:
            raise IngestionError(
                f"Stooq returned no rows for {ticker} in [{start_date}, {end_date}]"
            )
        return sorted(records, key=lambda r: r.observation_date)

    def _fetch_yahoo_chart_json(
        self, ticker: str, start_date: date, end_date: date
    ) -> list[RawSeriesRecord]:
        """Fetch close-only daily prices via Yahoo Finance v8 chart JSON over httpx.

        Avoids Windows curl_cffi CA-bundle path bugs when repo lives under non-ASCII paths.
        """
        url, params = yahoo_daily_request(ticker, start_date, end_date)
        payload = self.get_json(url, params=params)
        try:
            result = payload["chart"]["result"][0]
            timestamps = result["timestamp"]
            indicators = result["indicators"]
            if "adjclose" in indicators and indicators["adjclose"]:
                closes = indicators["adjclose"][0]["adjclose"]
            else:
                closes = indicators["quote"][0]["close"]
        except (KeyError, IndexError, TypeError) as exc:
            raise SchemaDriftError(
                f"Unexpected Yahoo v8 chart payload for {ticker}: {exc}"
            ) from exc

        seen_dates: set[date] = set()
        records: list[RawSeriesRecord] = []
        for ts, raw_close in zip(timestamps, closes, strict=False):
            obs_dt = datetime.fromtimestamp(int(ts), tz=UTC).date()
            if obs_dt < start_date or obs_dt > end_date or obs_dt in seen_dates:
                continue
            if raw_close is None:
                continue
            seen_dates.add(obs_dt)
            close = _validate_positive_close(parse_optional_float(raw_close), ticker, obs_dt)
            records.append(
                RawSeriesRecord(
                    series_id=f"MKT:{ticker}",
                    source="MARKET",
                    observation_date=obs_dt,
                    release_timestamp=compute_release_timestamp(
                        obs_dt, ReleaseScheduleRule.US_EQUITY_CLOSE_1600_ET
                    ),
                    value=close,
                    metadata={
                        "raw_unit": RawUnit.USD_PRICE.value,
                        "canonical_unit": CanonicalUnit.USD_PRICE.value,
                        "unit_multiplier": 1.0,
                        "provider": "yahoo_v8_chart",
                        "calendar": "US_TRADING_DAYS_252",
                    },
                )
            )
        if not records:
            raise IngestionError(
                f"Yahoo v8 chart returned no rows for {ticker} in [{start_date}, {end_date}]"
            )
        return sorted(records, key=lambda r: r.observation_date)

    def fetch_equity_daily(
        self,
        ticker: str,
        start_date: date,
        end_date: date,
    ) -> list[RawSeriesRecord]:
        """Fetch close-only daily prices for QQQ/GLD/SPY/TLT.

        Fallback chain: yfinance -> Yahoo v8 chart JSON (httpx) -> Stooq CSV.
        """
        sym = ticker.strip().upper()
        if sym == "US10Y":
            raise ValueError(f"US10Y must reuse {resolve_us10y_series_id()} via FredAlfredIngestor")
        if sym not in SUPPORTED_EQUITY_TICKERS:
            raise ValueError(
                f"Unsupported equity ticker {sym!r}; expected one of {sorted(SUPPORTED_EQUITY_TICKERS)}"
            )
        try:
            df = self._yf_fetcher(sym, start_date, end_date)
            return self._parse_yfinance_df(sym, df)
        except (IngestionError, RuntimeError, ValueError, KeyError, OSError):
            try:
                return self._fetch_yahoo_chart_json(sym, start_date, end_date)
            except (IngestionError, SchemaDriftError, RuntimeError, ValueError):
                return self._fetch_stooq_csv(sym, start_date, end_date)

    def _fetch_btc_binance_vision(
        self,
        start_date: date,
        end_date: date,
        now_utc: datetime,
        *,
        ethbtc: bool = False,
    ) -> list[RawSeriesRecord]:
        start_ms = int(
            datetime.combine(start_date, datetime.min.time(), tzinfo=UTC).timestamp() * 1000
        )
        end_ms = int(
            datetime.combine(
                end_date + timedelta(days=1), datetime.min.time(), tzinfo=UTC
            ).timestamp()
            * 1000
            - 1
        )
        payload = self.get_json(
            self.settings.binance_vision_base_url,
            params={
                "symbol": "ETHBTC" if ethbtc else "BTCUSDT",
                "interval": "1d",
                "startTime": start_ms,
                "endTime": end_ms,
                "limit": 1000,
            },
        )
        if not isinstance(payload, list):
            raise SchemaDriftError("Binance Vision klines response is not a list")

        records: list[RawSeriesRecord] = []
        seen_dates: set[date] = set()
        for bar in payload:
            if not isinstance(bar, list) or len(bar) < 7:
                raise SchemaDriftError(f"Unexpected Binance Vision bar format: {bar!r}")
            open_time_ms = int(bar[0])
            close_time_ms = int(bar[6])
            close_dt_utc = datetime.fromtimestamp(close_time_ms / 1000.0, tz=UTC)
            # Strictly drop unclosed UTC daily candle to prevent intraday lookahead
            if close_dt_utc > now_utc:
                continue
            obs_dt = datetime.fromtimestamp(open_time_ms / 1000.0, tz=UTC).date()
            if (
                obs_dt >= now_utc.date()
                or obs_dt < start_date
                or obs_dt > end_date
                or obs_dt in seen_dates
            ):
                continue
            seen_dates.add(obs_dt)
            close = _validate_positive_close(
                parse_optional_float(bar[4]), "ETHBTC" if ethbtc else "BTC", obs_dt
            )
            records.append(
                RawSeriesRecord(
                    series_id="MKT:ETHBTC" if ethbtc else "MKT:BTC",
                    source="MARKET",
                    observation_date=obs_dt,
                    release_timestamp=compute_release_timestamp(
                        obs_dt, ReleaseScheduleRule.CRYPTO_UTC_DAILY_CLOSE
                    ),
                    value=close,
                    metadata={
                        "raw_unit": RawUnit.RATIO.value if ethbtc else RawUnit.USD_PRICE.value,
                        "canonical_unit": CanonicalUnit.RATIO.value
                        if ethbtc
                        else CanonicalUnit.USD_PRICE.value,
                        "unit_multiplier": 1.0,
                        "provider": "binance_vision",
                        **({} if ethbtc else {"quote_ccy": "USDT"}),
                        "endpoint": self.settings.binance_vision_base_url,
                        "calendar": "UTC_365_CALENDAR_DAYS",
                    },
                )
            )
        if not records:
            raise IngestionError("Binance Vision returned no closed daily BTC candles")
        return sorted(records, key=lambda r: r.observation_date)

    def _fetch_btc_coinbase(
        self,
        start_date: date,
        end_date: date,
        now_utc: datetime,
        *,
        series_id: str = "MKT:BTC",
    ) -> list[RawSeriesRecord]:
        # The existing MKT:BTC fallback retains its original value and unit.
        spec = SERIES_REGISTRY["MKT:BTC_USD" if series_id == "MKT:BTC" else series_id]
        product = "ETH-BTC" if series_id == "MKT:ETHBTC" else spec.raw_code
        url = f"{self.settings.coinbase_exchange_base_url}/products/{product}/candles"
        payload = self.get_json(
            url,
            params={
                "granularity": 86400,
                "start": f"{start_date.isoformat()}T00:00:00Z",
                "end": f"{(end_date + timedelta(days=1)).isoformat()}T00:00:00Z",
            },
        )
        if not isinstance(payload, list):
            raise SchemaDriftError("Coinbase candles response is not a list")

        records: list[RawSeriesRecord] = []
        seen_dates: set[date] = set()
        for bar in payload:
            # Coinbase format: [time, low, high, open, close, volume]
            if not isinstance(bar, list) or len(bar) < 5:
                raise SchemaDriftError(f"Unexpected Coinbase candle format: {bar!r}")
            open_ts = int(bar[0])
            close_dt_utc = datetime.fromtimestamp(open_ts + 86400, tz=UTC)
            if close_dt_utc > now_utc:
                continue
            obs_dt = datetime.fromtimestamp(open_ts, tz=UTC).date()
            if (
                obs_dt >= now_utc.date()
                or obs_dt < start_date
                or obs_dt > end_date
                or obs_dt in seen_dates
            ):
                continue
            seen_dates.add(obs_dt)
            close = _validate_positive_close(parse_optional_float(bar[4]), product, obs_dt)
            records.append(
                RawSeriesRecord(
                    series_id=series_id,
                    source="MARKET",
                    observation_date=obs_dt,
                    release_timestamp=compute_release_timestamp(
                        obs_dt, ReleaseScheduleRule.CRYPTO_UTC_DAILY_CLOSE
                    ),
                    value=close,
                    metadata={
                        "raw_unit": spec.raw_unit.value,
                        "canonical_unit": spec.canonical_unit.value,
                        **({} if series_id == "MKT:ETHBTC" else {"quote_ccy": "USD"}),
                        "unit_multiplier": 1.0,
                        "provider": "coinbase",
                        "calendar": "UTC_365_CALENDAR_DAYS",
                    },
                )
            )
        if not records:
            raise IngestionError(f"Coinbase returned no closed daily {product} candles")
        return sorted(records, key=lambda r: r.observation_date)

    def fetch_usd_daily(
        self, series_id: str, start_date: date, end_date: date, *, now_utc: datetime | None = None
    ) -> list[RawSeriesRecord]:
        """Closed native Coinbase USD prices only, including historical FX."""
        if series_id not in {"MKT:BTC_USD", "FX:USDTUSD"}:
            raise ValueError("Unsupported Coinbase USD series")
        now = now_utc or datetime.now(UTC)
        if now.tzinfo is None:
            raise ValueError("Expected aware cutoff")
        now = now.astimezone(UTC)
        end_date = min(end_date, now.date() - timedelta(days=1))
        rows: list[RawSeriesRecord] = []
        while start_date <= end_date:
            last = min(start_date + timedelta(days=249), end_date)
            rows.extend(self._fetch_btc_coinbase(start_date, last, now, series_id=series_id))
            start_date = last + timedelta(days=1)
        return rows

    def fetch_ethbtc_daily(
        self, start_date: date, end_date: date, *, now_utc: datetime | None = None
    ) -> list[RawSeriesRecord]:
        """Native pairs only. Bound each request to fit both upstream page sizes."""
        now = now_utc or datetime.now(UTC)
        if now.tzinfo is None:
            raise ValueError("Expected aware cutoff")
        now = now.astimezone(UTC)
        end_date = min(end_date, now.date() - timedelta(days=1))
        rows = []
        while start_date <= end_date:
            last = min(start_date + timedelta(days=249), end_date)
            try:
                chunk = self._fetch_btc_binance_vision(start_date, last, now, ethbtc=True)
            except (IngestionError, RuntimeError, ValueError, httpx.HTTPError, TypeError):
                chunk = self._fetch_btc_coinbase(start_date, last, now, series_id="MKT:ETHBTC")
            rows.extend(chunk)
            start_date = last + timedelta(days=1)
        return rows

    def fetch_btc_daily(
        self,
        start_date: date,
        end_date: date,
        *,
        now_utc: datetime | None = None,
    ) -> list[RawSeriesRecord]:
        """Fetch closed BTC UTC 365-day daily bars (Binance Vision mirror -> Coinbase fallback)."""
        cutoff = now_utc or datetime.now(tz=UTC)
        if cutoff.tzinfo is None:
            raise ValueError("now_utc must be timezone-aware")
        cutoff_utc = cutoff.astimezone(UTC)
        try:
            return self._fetch_btc_binance_vision(start_date, end_date, cutoff_utc)
        except (IngestionError, RuntimeError, ValueError):
            return self._fetch_btc_coinbase(start_date, end_date, cutoff_utc)

    # ------------------------------------------------------------------
    # RFC-001 Multi-Timeframe OHLCV Ingestion (Backend Efficiency Only)
    # ------------------------------------------------------------------

    def fetch_ohlcv_bars(
        self,
        symbol: str,
        timeframe: EfficiencyTimeframeLiteral,
        start_ts: datetime,
        end_ts: datetime,
        *,
        now_utc: datetime | None = None,
    ) -> list[OhlcvBar]:
        from src.analytics.efficiency_suite.market_data import fetch_bars

        return fetch_bars(self, symbol, timeframe, start_ts, end_ts, now_utc)

    fetch_crypto_ohlcv = fetch_ohlcv_bars
    fetch_equity_ohlcv = fetch_ohlcv_bars
