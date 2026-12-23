"""Public deterministic facts, units and model assumptions."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.storage.us_mechanical_models import Symbol


class Report(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")


class GexReport(Report):
    gross_gex_usd_per_1pct: float = Field(ge=0)
    net_gex_usd_per_1pct: float
    dealer_sign_assumption: Literal["CALL_POSITIVE_PUT_NEGATIVE"] = "CALL_POSITIVE_PUT_NEGATIVE"
    assumption_based: Literal[True] = True
    gamma_flip_level: float | None
    flip_candidates: list[float]
    call_wall: float | None
    put_wall: float | None
    eligible: int
    estimated_deltas: int
    rate: float
    spot_price: float
    observation_ts: datetime
    release_timestamp: datetime
    chain_hash: str


class RolloffEntry(Report):
    day: date
    session_number: int
    amplitude: float
    out20_day: date
    out60_day: date
    out20: float
    out60: float
    rv20: float
    rv60: float
    active_window: Literal[20, 60]
    weight: float
    delta_weight: float
    cumulative_weight_change: float
    flow_usd: float
    cumulative_flow_usd: float


class VolControlReport(Report):
    rv20: float
    rv60: float
    weight: float
    active_window: Literal[20, 60]
    alert: Literal["PRE_DELEVERAGING_RISK", "MECHANICAL_REBUY_WINDOW"] | None
    aum_assumption_usd: float
    calendar: list[RolloffEntry]


class Leg(Report):
    periods: tuple[int, int]
    weight: float
    exposure: float
    flip: float
    distance_ratio: float


class Shock(Report):
    k: int
    price: float
    exposure: float = Field(ge=-1, le=1)
    delta_exposure: float
    flow_usd: float


class CtaExposureReport(Report):
    exposure: float = Field(ge=-1, le=1)
    legs: list[Leg]
    flip: float | None
    shocks: list[Shock]
    aum_assumption_usd: float


class CotCrowdingReport(Report):
    weeks: int
    observation_date: date | None = None
    release_timestamp: datetime | None = None
    lev_money_net: float | None = None
    asset_mgr_net: float | None = None
    percentile: float | None = None
    crowding: Literal["HIGH_LONG", "HIGH_SHORT", "INTERMEDIATE"] | None = None


class UsMechanicalCoverage(Report):
    closed_sessions: int
    chain_contracts: int
    latest_close_release: datetime | None
    rate_release: datetime | None
    chain_provider: str | None
    vix_release: datetime | None
    vix3m_release: datetime | None


class UsMechanicalSnapshot(Report):
    symbol: Symbol
    as_of_timestamp: datetime
    observation_date: date
    release_timestamp: datetime | None
    model_version: str = "us_v1"
    available: bool
    gex: GexReport | None
    vol_control: VolControlReport | None
    cta: CtaExposureReport | None
    cot: dict[str, CotCrowdingReport]
    vix: float | None
    vix3m: float | None
    vix_term_ratio: float | None
    inverted: bool | None
    data_coverage: UsMechanicalCoverage
    degraded_components: list[str]
    assumptions: dict[str, str | float] = Field(
        default_factory=lambda: {
            "basis": "ACT/365",
            "dividend_yield": 0.0,
            "target_vol": 0.1,
            "max_weight": 1.5,
            "price_basis": "raw_close",
            "flow_basis": "hypothetical constant capital",
            "cta": "two equal log P&L lots per sleeve, risk floor 1e-8, constant compound paths",
            "term_structure": "independent of dealer direction",
        }
    )
