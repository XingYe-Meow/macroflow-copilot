"""Validated, time-stamped index and ETF option inputs."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from typing import Literal, Self
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.storage.models import ensure_utc_timestamp

NY = ZoneInfo("America/New_York")
Symbol = Literal["SPX", "SPY"]


class OptionContract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
    root: Literal["SPX", "SPXW", "SPY"]
    expiry: date
    strike: float = Field(gt=0)
    kind: Literal["C", "P"]
    oi: int = Field(ge=0)
    iv: float = Field(ge=0)
    delta: float | None = Field(default=None, ge=-1, le=1)
    multiplier: Literal[100]


class OptionChainSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
    symbol: Symbol
    observation_ts: datetime
    release_timestamp: datetime
    provider: Literal["CBOE", "LOCAL"]
    spot_price: float = Field(gt=0)
    contracts: tuple[OptionContract, ...] = Field(min_length=1)
    metadata: dict[str, str] = Field(default_factory=dict)

    @field_validator("observation_ts", "release_timestamp")
    @classmethod
    def utc(cls, v: datetime) -> datetime:
        return ensure_utc_timestamp(v)

    @field_validator("contracts")
    @classmethod
    def ordered(cls, values: tuple[OptionContract, ...]) -> tuple[OptionContract, ...]:
        keyed = {(c.root, c.expiry, c.kind, c.strike): c for c in values}
        if len(keyed) != len(values):
            raise ValueError("DUPLICATE_CONTRACT")
        return tuple(keyed[k] for k in sorted(keyed))

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if self.release_timestamp < self.observation_ts or any(
            not c.root.startswith(self.symbol) for c in self.contracts
        ):
            raise ValueError("INVALID_CHAIN")
        return self

    @property
    def day(self) -> date:
        return self.observation_ts.astimezone(NY).date()

    @property
    def content_hash(self) -> str:
        content = self.model_dump(
            mode="json", exclude={"release_timestamp", "metadata", "provider"}
        )
        return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
