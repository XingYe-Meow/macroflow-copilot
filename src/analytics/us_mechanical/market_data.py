"""Daily session boundaries and conservative availability of closing prices."""

from __future__ import annotations

from datetime import UTC, date, datetime
from functools import lru_cache
from typing import Any

import exchange_calendars as xc
from exchange_calendars.exchange_calendar import ExchangeCalendar

from src.config.series_registry import US_DAILY
from src.storage.models import RawSeriesRecord, ensure_utc_timestamp
from src.storage.us_mechanical_models import NY

TICKERS = {"SPX": "^GSPC", "SPY": "SPY", "VIX": "^VIX", "VIX3M": "^VIX3M"}


@lru_cache(maxsize=8)
def _calendar(year: int) -> ExchangeCalendar:
    return xc.get_calendar("XNYS", start=f"{year - 2}-01-01", end=f"{year + 1}-12-31")


@lru_cache(maxsize=4096)
def close_time(day: date) -> datetime:
    return _calendar(day.year).session_close(day.isoformat()).to_pydatetime()


def due(cutoff: datetime) -> date:
    t = ensure_utc_timestamp(cutoff)
    d = t.astimezone(NY).date()
    cal = _calendar(d.year)
    session = cal.date_to_session(d.isoformat(), direction="previous")
    return (session if cal.session_close(session) <= t else cal.previous_session(session)).date()


def sessions(day: date, n: int) -> list[date]:
    return [v.date() for v in _calendar(day.year).sessions_window(day.isoformat(), -n)]


def next_days(day: date, n: int) -> list[date]:
    return [v.date() for v in _calendar(day.year).sessions_window(day.isoformat(), n + 1)[1:]]


def daily(
    symbol: str,
    day: date,
    value: float,
    seen: datetime,
    provider: str,
    released: datetime | None = None,
) -> RawSeriesRecord | None:
    seen = ensure_utc_timestamp(seen)
    if not _calendar(day.year).is_session(day.isoformat()) or close_time(day) > seen:
        return None
    at = ensure_utc_timestamp(released or seen)
    if at > seen or at < close_time(day):
        raise ValueError("INVALID_RELEASE")
    if symbol not in TICKERS or not 0 < value < float("inf"):
        raise ValueError("INVALID_CLOSE")
    idx = symbol in ("VIX", "VIX3M")
    sid = f"US:{symbol}" if idx else f"US:{symbol}_CLOSE"
    return RawSeriesRecord(
        series_id=sid,
        source="MARKET",
        observation_date=day,
        release_timestamp=at,
        value=value / 100 if idx else value,
        metadata={
            "provider": provider,
            "canonical_unit": US_DAILY[sid],
            "raw_unit": "INDEX_POINTS" if idx else US_DAILY[sid],
            "unit_multiplier": 0.01 if idx else 1.0,
            "time_basis": "documented_release" if released else "first_seen",
            "session_close": close_time(day).isoformat(),
        },
    )


def parse_chart(symbol: str, payload: dict[str, Any], seen: datetime) -> list[RawSeriesRecord]:
    part = payload["chart"]["result"][0]
    if part["meta"]["symbol"] != TICKERS[symbol]:
        raise ValueError("WRONG_SYMBOL")
    rows = {}
    for stamp, value in zip(
        part["timestamp"], part["indicators"]["quote"][0]["close"], strict=True
    ):
        day = datetime.fromtimestamp(int(stamp), UTC).astimezone(NY).date()
        if day in rows:
            raise ValueError("DUPLICATE_SESSION")
        if value is not None:
            line = daily(symbol, day, float(value), seen, "YAHOO_V8")
            if line:
                rows[day] = line
    return [rows[k] for k in sorted(rows)]


def consecutive(rows: list[RawSeriesRecord], day: date, cutoff: datetime) -> list[float]:
    lookup = {r.observation_date: r for r in rows}
    values = []
    for d in reversed(sessions(day, 201)):
        r = lookup.get(d)
        if (
            not r
            or r.value is None
            or r.value <= 0
            or not close_time(d) <= r.release_timestamp <= cutoff
        ):
            break
        values.append(r.value)
    return values[::-1]
