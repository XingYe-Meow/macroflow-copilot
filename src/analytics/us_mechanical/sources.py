"""Explicit sync inputs. This module is never imported by the read service."""

from __future__ import annotations

import csv
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from src.config.series_registry import US_COT, ReleaseScheduleRule
from src.config.settings import Settings
from src.ingestion.adapters.market_prices import yahoo_daily_request
from src.ingestion.adapters.us_option_chain import URLS, parse_chain, read_chain
from src.ingestion.base import IngestionError, compute_release_timestamp
from src.ingestion.cftc_soda import CftcSodaIngestor
from src.storage.models import RawSeriesRecord, ensure_utc_timestamp
from src.storage.us_mechanical_models import OptionChainSnapshot

from .market_data import TICKERS, daily, due, parse_chart


class Inputs(BaseModel):
    chains: list[OptionChainSnapshot] = Field(default_factory=list)
    rows: list[RawSeriesRecord] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)


def _fetch(client: httpx.Client, url: str, params: dict | None = None) -> dict[str, Any]:
    for attempt in range(2):
        try:
            response = client.get(url, params=params)
        except httpx.TimeoutException:
            if attempt:
                raise
            time.sleep(0.2)
            continue
        if not attempt and (response.status_code == 429 or response.status_code >= 500):
            delay = response.headers.get("Retry-After", "1")
            if delay.isdigit() and int(delay) <= 2:
                time.sleep(int(delay))
                continue
        response.raise_for_status()
        return response.json()
    raise ValueError("NO_RESPONSE")


def _reason(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP_{exc.response.status_code}"
    if isinstance(exc, httpx.TimeoutException):
        return "TIMEOUT"
    if isinstance(exc, (IngestionError, httpx.HTTPError)):
        return "SOURCE_UNAVAILABLE"
    return "INVALID_PAYLOAD"


_BAD = (
    ValueError,
    TypeError,
    IndexError,
    KeyError,
    AttributeError,
    OverflowError,
    IngestionError,
    httpx.HTTPError,
    OSError,
    csv.Error,
)


def collect(
    symbol: str,
    client: httpx.Client | None,
    root: Path | None,
    start: date,
    end: date,
    clock: Callable[[], datetime],
) -> Inputs:
    batch = Inputs()
    needed = {symbol, "VIX", "VIX3M"}
    missing_cot = set(US_COT)
    if client is not None:
        try:
            data = _fetch(client, URLS[symbol])
            seen = clock()
            chain = parse_chain(symbol, data, seen)
            if chain.day != due(seen):
                batch.failures.append("CBOE:STALE_CHAIN")
            else:
                batch.chains.append(chain)
        except _BAD as exc:
            batch.failures.append("CBOE:" + _reason(exc))
        for key in sorted(needed):
            try:
                data = _fetch(client, *yahoo_daily_request(TICKERS[key], start, end))
                prices = parse_chart(key, data, clock())
                if not prices:
                    raise ValueError("EMPTY_CHART")
                batch.rows.extend(prices)
                needed.remove(key)
            except _BAD as exc:
                batch.failures.append(f"{key}:" + _reason(exc))
        try:
            ingestor = CftcSodaIngestor(Settings(http_max_retries=1), client=client)
            rows = ingestor.fetch_dataset(
                "tff_futures",
                start_date=min(start, end - timedelta(weeks=158)),
                end_date=end,
                contract_codes=tuple(sid.split("_")[-1] for sid in US_COT.values()),
            )
            for r in rows:
                if (
                    r.series_id not in US_COT.values()
                    or r.observation_date.weekday() != 1
                    or r.value is None
                    or r.metadata.get("lev_money_long") is None
                    or r.metadata.get("lev_money_short") is None
                ):
                    batch.failures.append("COT:INVALID_ROW")
                    continue
                key = next(k for k, v in US_COT.items() if v == r.series_id)
                missing_cot.discard(key)
                if (
                    r.metadata.get("asset_mgr_long") is None
                    or r.metadata.get("asset_mgr_short") is None
                ):
                    r = r.model_copy(update={"metadata": {**r.metadata, "asset_mgr_net": None}})
                # The official TFF schedule is authoritative for an initial report.
                # Keep the acquisition clock separate for subsequent corrections.
                batch.rows.append(
                    r.model_copy(
                        update={
                            "metadata": {
                                **r.metadata,
                                "official_release": r.release_timestamp.isoformat(),
                                "retrieved_at": ensure_utc_timestamp(clock()).isoformat(),
                            }
                        }
                    )
                )
        except _BAD as exc:
            batch.failures.append("COT:" + _reason(exc))
    if root is not None:
        if not root.is_dir():
            raise ValueError("INVALID_INPUT_DIRECTORY")
        if not batch.chains:
            for path in sorted((root / "options" / symbol).glob("*")):
                if path.suffix.lower() not in (".csv", ".json"):
                    continue
                try:
                    batch.chains.append(read_chain(path, symbol, clock()))
                except _BAD as exc:
                    batch.failures.append("LOCAL_CHAIN:" + _reason(exc))
        for folder, keys in (("prices", needed), ("cot", missing_cot)):
            for path in sorted((root / folder).glob("*.csv")):
                try:
                    rows = []
                    with path.open(encoding="utf-8-sig", newline="") as f:
                        for line in csv.DictReader(f):
                            k = line["symbol"]
                            if k not in keys:
                                continue
                            day = date.fromisoformat(line["date"])
                            seen = clock()
                            ts = line.get("release_timestamp")
                            released = (
                                ensure_utc_timestamp(datetime.fromisoformat(ts)) if ts else None
                            )
                            if folder == "prices":
                                value = daily(k, day, float(line["close"]), seen, "LOCAL", released)
                                if value:
                                    rows.append(value)
                            else:
                                gate = compute_release_timestamp(
                                    day, ReleaseScheduleRule.CFTC_FRIDAY_1530_ET
                                )
                                if day.weekday() != 1 or not gate <= (released or seen) <= seen:
                                    raise ValueError("BAD_REPORT_DATE")
                                net = float(line["lev_money_net"])
                                rows.append(
                                    RawSeriesRecord(
                                        series_id=US_COT[k],
                                        source="CFTC",
                                        observation_date=day,
                                        release_timestamp=released or seen,
                                        value=net,
                                        metadata={
                                            "lev_money_net": net,
                                            "asset_mgr_net": float(line["asset_mgr_net"])
                                            if line.get("asset_mgr_net")
                                            else None,
                                            "provider": "LOCAL",
                                        },
                                    )
                                )
                    batch.rows.extend(rows)
                except _BAD as exc:
                    batch.failures.append(f"LOCAL_{folder.upper()}:" + _reason(exc))
    return batch
