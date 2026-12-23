"""Delayed option feeds and explicit local imports. No implicit file discovery."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from src.storage.models import ensure_utc_timestamp
from src.storage.us_mechanical_models import OptionChainSnapshot, OptionContract

URLS = {
    s: f"https://cdn.cboe.com/api/global/delayed_quotes/options/{file}.json"
    for s, file in (("SPX", "_SPX"), ("SPY", "SPY"))
}


def parse_chain(symbol: str, body: dict[str, Any], seen: datetime) -> OptionChainSnapshot:
    data = body["data"]
    at = ensure_utc_timestamp(datetime.fromisoformat(body["timestamp"]))
    if data.get("symbol", symbol).lstrip("_^") != symbol:
        raise ValueError("WRONG_SYMBOL")
    contracts = []
    rejected = 0
    for obj in data["options"]:
        m = re.fullmatch(r"(SPXW?|SPY)(\d{6})([CP])(\d{8})", obj["option"].replace(" ", ""))
        if (
            not m
            or obj.get("multiplier", 100) != 100
            or obj.get("iv") is None
            or obj.get("open_interest") is None
        ):
            rejected += 1
            continue
        root, expiration, kind, strike = m.groups()
        contracts.append(
            OptionContract(
                root=root,
                expiry=datetime.strptime(expiration, "%y%m%d").date(),
                strike=int(strike) / 1000,
                kind=kind,
                oi=obj["open_interest"],
                iv=obj["iv"],
                delta=obj.get("delta"),
                multiplier=100,
            )
        )
    return OptionChainSnapshot(
        symbol=symbol,
        observation_ts=at,
        release_timestamp=seen,
        provider="CBOE",
        spot_price=data["current_price"],
        contracts=contracts,
        metadata={"time_basis": "first_seen", "excluded": str(rejected), "iv_unit": "decimal"},
    )


def read_chain(path: Path, symbol: str, seen: datetime) -> OptionChainSnapshot:
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if "data" in raw:
            raw = parse_chain(symbol, raw, seen).model_dump()
    else:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        keys = ("symbol", "observation_ts", "release_timestamp", "spot_price")
        headers = {tuple(row.pop(k, None) for k in keys) for row in rows}
        if len(headers) != 1:
            raise ValueError("MIXED_CHAIN")
        raw = dict(zip(keys, headers.pop(), strict=True))
        for row in rows:
            row["multiplier"] = int(row["multiplier"])
            row["delta"] = row.get("delta") or None
        raw["contracts"] = rows
    if not raw.get("release_timestamp"):
        raw["release_timestamp"] = seen
        raw["metadata"] = {"time_basis": "first_seen"}
    raw["provider"] = "LOCAL"
    result = OptionChainSnapshot.model_validate(raw)
    if result.symbol != symbol or result.release_timestamp > seen:
        raise ValueError("INVALID_LOCAL_CHAIN")
    return result
