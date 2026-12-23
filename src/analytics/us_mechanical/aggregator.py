"""Assemble a single cutoff from locally visible input versions."""

from __future__ import annotations

from datetime import datetime, timedelta

from src.config.series_registry import ReleaseScheduleRule
from src.ingestion.base import compute_release_timestamp
from src.storage.db import MacroFlowDB
from src.storage.models import RawSeriesRecord, ensure_utc_timestamp
from src.storage.us_mechanical_models import Symbol

from .cta_proxy_engine import crowding, cta
from .gex_engine import gex
from .market_data import close_time, consecutive, due
from .schemas import UsMechanicalCoverage, UsMechanicalSnapshot
from .vol_control_engine import roll


def snapshot(
    db: MacroFlowDB,
    symbol: Symbol,
    cutoff: datetime,
    *,
    horizon: int = 10,
    aum: float = 1e9,
    calendar_only: bool = False,
) -> UsMechanicalSnapshot:
    t = ensure_utc_timestamp(cutoff)
    day = due(t)
    data = (
        {sid: db.query_pit(sid, t, end_date=day) for sid in (f"US:{symbol}_CLOSE", "US:VIX")}
        if calendar_only
        else db.query_us_market_inputs_pit(symbol, t, day)
    )
    price_rows = data[f"US:{symbol}_CLOSE"]
    prices = consecutive(price_rows, day, t)
    failures = []
    releases = [r.release_timestamp for r in price_rows[-len(prices) :]] if prices else []
    price_release = max(releases, default=None)
    if len(prices) < 61:
        failures.append("VOL:INSUFFICIENT_CLOSES")
    if len(prices) < 201:
        failures.append("CTA:WARMUP")

    def current(key: str) -> RawSeriesRecord | None:
        rows = data[key]
        if (
            rows
            and rows[-1].observation_date == day
            and rows[-1].release_timestamp >= close_time(day)
            and (rows[-1].value or 0) > 0
        ):
            releases.append(rows[-1].release_timestamp)
            return rows[-1]
        failures.append(key + ":MISSING_CLOSE")
        return None

    near, far = current("US:VIX"), None if calendar_only else current("US:VIX3M")
    vix = near.value if near else None
    ratio = vix / far.value if vix and far else None
    if ratio is None:
        failures.append("VIX:MISSING_TERM_INPUT")
    chain = None if calendar_only else db.query_us_option_chain_pit(symbol, t, through=day)
    report = rate_release = None
    if not chain:
        failures.append("GEX:MISSING_CHAIN")
    elif chain.day != day:
        failures.append("GEX:STALE_CHAIN")
    else:
        releases.append(chain.release_timestamp)
        rates = data["NYFED:SOFR"]
        rate = 0.0
        if rates and rates[-1].value is not None:
            rate = rates[-1].value / 100
            rate_release = rates[-1].release_timestamp
            releases.append(rate_release)
        else:
            failures.append("SOFR:ZERO_ASSUMED")
        report = gex(chain, rate)
        if report is None:
            failures.append("GEX:NO_ELIGIBLE_CONTRACTS")
        elif report.estimated_deltas:
            failures.append("GEX:ESTIMATED_DELTA")
        if chain.metadata.get("excluded", "0") != "0":
            failures.append("CBOE:EXCLUDED_CONTRACTS")
    cot = (
        {}
        if calendar_only
        else {name: crowding(rows, t) for name, rows in db.query_us_cot_pit(t).items()}
    )
    for key, item in cot.items():
        if item.release_timestamp:
            releases.append(item.release_timestamp)
        if item.weeks < 156:
            failures.append(f"COT:{key}:WARMUP")
        if (
            item.observation_date
            and compute_release_timestamp(
                item.observation_date + timedelta(weeks=1), ReleaseScheduleRule.CFTC_FRIDAY_1530_ET
            )
            <= t
        ):
            failures.append(f"COT:{key}:STALE")
            cot[key] = item.model_copy(update={"crowding": None})
    proxy = None if calendar_only else cta(prices, aum)
    if proxy and len(proxy.shocks) != 5:
        failures.append("CTA:NONPOSITIVE_SCENARIO")
    return UsMechanicalSnapshot(
        symbol=symbol,
        as_of_timestamp=t,
        observation_date=day,
        release_timestamp=max(releases, default=None),
        available=bool(prices or report or near or far or any(c.weeks for c in cot.values())),
        gex=report,
        vol_control=roll(prices, day, horizon, aum=aum, vix=vix),
        cta=proxy,
        cot=cot,
        vix=vix,
        vix3m=far.value if far else None,
        vix_term_ratio=ratio,
        inverted=ratio >= 1 if ratio is not None else None,
        data_coverage=UsMechanicalCoverage(
            closed_sessions=len(prices),
            chain_contracts=len(chain.contracts) if chain else 0,
            latest_close_release=price_release,
            rate_release=rate_release,
            chain_provider=chain.provider if chain else None,
            vix_release=near.release_timestamp if near else None,
            vix3m_release=far.release_timestamp if far else None,
        ),
        degraded_components=sorted(failures),
    )
