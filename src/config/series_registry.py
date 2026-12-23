"""Series registry, canonical unit normalization, and criticality profile loader."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

SourceType = Literal["FRED", "NYFED", "TREASURY", "OFR", "FED", "CFTC", "MARKET"]


class CanonicalUnit(StrEnum):
    """Canonical storage units inside DuckDB raw_series.value."""

    USD_MILLIONS = "USD_MILLIONS"
    PERCENT = "PERCENT"
    INDEX_POINTS = "INDEX_POINTS"
    CONTRACTS = "CONTRACTS"
    USD_PRICE = "USD_PRICE"
    RATIO = "RATIO"


class RawUnit(StrEnum):
    """Raw units returned by upstream official APIs and market feeds."""

    USD_MILLIONS = "USD_MILLIONS"
    USD_BILLIONS = "USD_BILLIONS"
    USD = "USD"
    PERCENT = "PERCENT"
    BPS = "BPS"
    DECIMAL_RATE = "DECIMAL_RATE"
    INDEX_POINTS = "INDEX_POINTS"
    CONTRACTS = "CONTRACTS"
    USD_PRICE = "USD_PRICE"
    RATIO = "RATIO"


class ReleaseScheduleRule(StrEnum):
    """Exact market-visible release clock rules (all converted to UTC via America/New_York)."""

    H41_THURSDAY_1630_ET = "H41_THURSDAY_1630_ET"
    H10_NEXT_MONDAY_1615_ET = "H10_NEXT_MONDAY_1615_ET"
    TREASURY_CLOSE_1700_ET = "TREASURY_CLOSE_1700_ET"
    NYFED_ONRRP_1315_ET = "NYFED_ONRRP_1315_ET"
    FED_IORB_0900_ET = "FED_IORB_0900_ET"
    ICE_HY_OAS_NEXT_BIZ_0800_ET = "ICE_HY_OAS_NEXT_BIZ_0800_ET"
    MOODYS_CREDIT_NEXT_BIZ_1700_ET = "MOODYS_CREDIT_NEXT_BIZ_1700_ET"
    NYFED_RATE_NEXT_BIZ_0800_ET = "NYFED_RATE_NEXT_BIZ_0800_ET"
    NYFED_EFFR_NEXT_BIZ_0900_ET = "NYFED_EFFR_NEXT_BIZ_0900_ET"
    NYFED_SRF_1545_ET = "NYFED_SRF_1545_ET"
    NYFED_SOMA_THURSDAY_1630_ET = "NYFED_SOMA_THURSDAY_1630_ET"
    NYFED_ACM_NEXT_BIZ_1200_ET = "NYFED_ACM_NEXT_BIZ_1200_ET"
    NYFED_RDE_MONTHLY_1200_ET = "NYFED_RDE_MONTHLY_1200_ET"
    TREASURY_DTS_NEXT_BIZ_1600_ET = "TREASURY_DTS_NEXT_BIZ_1600_ET"
    TREASURY_AUCTION_1305_ET = "TREASURY_AUCTION_1305_ET"
    OFR_FSI_T_PLUS_2_1700_ET = "OFR_FSI_T_PLUS_2_1700_ET"
    OFR_STFM_NEXT_BIZ_0900_ET = "OFR_STFM_NEXT_BIZ_0900_ET"
    FED_EBP_MONTHLY_1200_ET = "FED_EBP_MONTHLY_1200_ET"
    CFTC_FRIDAY_1530_ET = "CFTC_FRIDAY_1530_ET"
    US_EQUITY_CLOSE_1600_ET = "US_EQUITY_CLOSE_1600_ET"
    CRYPTO_UTC_DAILY_CLOSE = "CRYPTO_UTC_DAILY_CLOSE"


UNIT_MULTIPLIERS: dict[tuple[RawUnit, CanonicalUnit], float] = {
    (RawUnit.USD_MILLIONS, CanonicalUnit.USD_MILLIONS): 1.0,
    (RawUnit.USD_BILLIONS, CanonicalUnit.USD_MILLIONS): 1000.0,
    (RawUnit.USD, CanonicalUnit.USD_MILLIONS): 1e-6,
    (RawUnit.PERCENT, CanonicalUnit.PERCENT): 1.0,
    (RawUnit.BPS, CanonicalUnit.PERCENT): 0.01,
    (RawUnit.DECIMAL_RATE, CanonicalUnit.PERCENT): 100.0,
    (RawUnit.INDEX_POINTS, CanonicalUnit.INDEX_POINTS): 1.0,
    (RawUnit.CONTRACTS, CanonicalUnit.CONTRACTS): 1.0,
    (RawUnit.USD_PRICE, CanonicalUnit.USD_PRICE): 1.0,
    (RawUnit.RATIO, CanonicalUnit.RATIO): 1.0,
}


def normalize_value(
    value: float | None,
    raw_unit: RawUnit,
    canonical_unit: CanonicalUnit,
) -> tuple[float | None, float]:
    """Convert raw numeric value into its canonical unit.

    Returns ``(normalized_value, multiplier)``. Raises ``ValueError`` if the
    conversion pair is unsupported.
    """
    key = (raw_unit, canonical_unit)
    if key not in UNIT_MULTIPLIERS:
        raise ValueError(f"Unsupported unit conversion: {raw_unit.value} -> {canonical_unit.value}")
    multiplier = UNIT_MULTIPLIERS[key]
    if value is None:
        return None, multiplier
    return float(value) * multiplier, multiplier


class SeriesSpec(BaseModel):
    """Canonical registry entry describing a tracked macro or market series."""

    series_id: str
    source: SourceType
    raw_code: str
    description: str
    raw_unit: RawUnit
    canonical_unit: CanonicalUnit
    release_rule: ReleaseScheduleRule
    wednesday_only: bool = False


FORBIDDEN_NET_LIQUIDITY_SERIES: frozenset[str] = frozenset({"WTREGEN", "FRED:WTREGEN"})
NET_LIQUIDITY_SERIES: tuple[str, str, str] = ("FRED:WALCL", "FRED:WDTGAL", "FRED:RRPONTSYD")

FeatureTier = Literal["TIER_1_BACKBONE", "TIER_2_OVERLAY"]

# Tier 1: Seamless 2018-04..2026-12 backbone series eligible for strict PIT intersection
TIER1_BACKBONE_SERIES: frozenset[str] = frozenset(
    {
        "FRED:WALCL",
        "FRED:WDTGAL",
        "FRED:WRESBAL",
        "FRED:RRPONTSYD",
        "FRED:IOER",
        "FRED:IORB",
        "FRED:SOFR",
        "FRED:EFFR",
        "FRED:BAA10Y",
        "FRED:DGS10",
        "FRED:DGS2",
        "FRED:T10Y2Y",
        "FRED:T10YIE",
        "FRED:DTWEXBGS",
        "NYFED:SOFR",
        "NYFED:EFFR",
        "NYFED:TGCR",
        "NYFED:BGCR",
        "NYFED:SRF_TAKEUP",
        "NYFED:ONRRP_TAKEUP",
        "NYFED:SOMA_TOTAL",
        "NYFED:ACMTP10",
        "NYFED:ACMRNY10",
        "TREASURY:DTS_TGA",
        "TREASURY:AUCTION_3Y",
        "TREASURY:AUCTION_10Y",
        "TREASURY:AUCTION_30Y",
        "OFR:FSI",
        "OFR:FSI_CREDIT",
        "OFR:FSI_EQUITY",
        "OFR:FSI_FUNDING",
        "OFR:FSI_SAFE_ASSETS",
        "OFR:FSI_VOLATILITY",
        "OFR:REPO-DVP_AR_G30-P",
        "FED:EBP",
        "FED:GZ_SPREAD",
        "FED:EBP_RECESSION_PROB",
        "MKT:SPY",
        "MKT:TLT",
        "MKT:QQQ",
        "MKT:GLD",
        "MKT:BTC",
        "MKT:ETHBTC",
        "CFTC:TFF_FUT_133741",
        "CFTC:TFF_FUT_043602",
        "CFTC:TFF_FUT_13874A",
        "CFTC:TFF_FUT_097741",
        "CFTC:TFF_FUT_099741",
        "CFTC:TFF_CMB_043602",
        "CFTC:TFF_CMB_13874A",
        "CFTC:TFF_CMB_097741",
        "CFTC:TFF_CMB_099741",
    }
)

# Tier 2: Short-history / license-capped overlays (LEFT JOIN + availability mask ONLY)
TIER2_OVERLAY_SERIES: frozenset[str] = frozenset(
    {
        "FRED:BAMLH0A0HYM2",
        "NYFED:RDE",
    }
)


def assert_no_tier2_in_backbone(series_ids: Sequence[str]) -> None:
    """Block license-capped / short-history Tier 2 series from Tier 1 dropna intersections."""
    forbidden = sorted({sid.strip() for sid in series_ids if sid.strip() in TIER2_OVERLAY_SERIES})
    if forbidden:
        raise ValueError(
            f"Tier 2 overlay series {forbidden} are strictly forbidden in Tier 1 backbone "
            "dropna(how='any') intersections. Mount them via LEFT JOIN with availability masks."
        )


def assert_allowed_net_liquidity_series(series_code: str) -> None:
    """Block WTREGEN (weekly average TGA) from ever entering net liquidity math."""
    normalized = series_code.strip().upper()
    if normalized in FORBIDDEN_NET_LIQUIDITY_SERIES or normalized.endswith(":WTREGEN"):
        raise ValueError(
            "WTREGEN (weekly-average TGA) is strictly forbidden for net liquidity calculation. "
            "Use Wednesday point-in-time WDTGAL with WALCL and RRPONTSYD instead."
        )


FRED_SERIES_REGISTRY: dict[str, SeriesSpec] = {
    "WALCL": SeriesSpec(
        series_id="FRED:WALCL",
        source="FRED",
        raw_code="WALCL",
        description="Fed Total Assets (Wednesday level, Millions USD)",
        raw_unit=RawUnit.USD_MILLIONS,
        canonical_unit=CanonicalUnit.USD_MILLIONS,
        release_rule=ReleaseScheduleRule.H41_THURSDAY_1630_ET,
        wednesday_only=True,
    ),
    "WDTGAL": SeriesSpec(
        series_id="FRED:WDTGAL",
        source="FRED",
        raw_code="WDTGAL",
        description="Treasury General Account (Wednesday level, Millions USD)",
        raw_unit=RawUnit.USD_MILLIONS,
        canonical_unit=CanonicalUnit.USD_MILLIONS,
        release_rule=ReleaseScheduleRule.H41_THURSDAY_1630_ET,
        wednesday_only=True,
    ),
    "WRESBAL": SeriesSpec(
        series_id="FRED:WRESBAL",
        source="FRED",
        raw_code="WRESBAL",
        description="Reserve Balances with Federal Reserve Banks (Millions USD, x1 ONLY)",
        raw_unit=RawUnit.USD_MILLIONS,
        canonical_unit=CanonicalUnit.USD_MILLIONS,
        release_rule=ReleaseScheduleRule.H41_THURSDAY_1630_ET,
        wednesday_only=True,
    ),
    "RRPONTSYD": SeriesSpec(
        series_id="FRED:RRPONTSYD",
        source="FRED",
        raw_code="RRPONTSYD",
        description="Overnight Reverse Repurchase Agreements (Billions USD -> x1000 to USD_MILLIONS)",
        raw_unit=RawUnit.USD_BILLIONS,
        canonical_unit=CanonicalUnit.USD_MILLIONS,
        release_rule=ReleaseScheduleRule.NYFED_ONRRP_1315_ET,
    ),
    "IORB": SeriesSpec(
        series_id="FRED:IORB",
        source="FRED",
        raw_code="IORB",
        description="Interest Rate on Reserve Balances (%)",
        raw_unit=RawUnit.PERCENT,
        canonical_unit=CanonicalUnit.PERCENT,
        release_rule=ReleaseScheduleRule.FED_IORB_0900_ET,
    ),
    "IOER": SeriesSpec(
        series_id="FRED:IOER",
        source="FRED",
        raw_code="IOER",
        description="Interest Rate on Excess Reserves (pre-2021-07-29 policy floor, %)",
        raw_unit=RawUnit.PERCENT,
        canonical_unit=CanonicalUnit.PERCENT,
        release_rule=ReleaseScheduleRule.FED_IORB_0900_ET,
    ),
    "SOFR": SeriesSpec(
        series_id="FRED:SOFR",
        source="FRED",
        raw_code="SOFR",
        description="Secured Overnight Financing Rate (FRED mirror, T+1 biz 08:00 ET, %)",
        raw_unit=RawUnit.PERCENT,
        canonical_unit=CanonicalUnit.PERCENT,
        release_rule=ReleaseScheduleRule.NYFED_RATE_NEXT_BIZ_0800_ET,
    ),
    "EFFR": SeriesSpec(
        series_id="FRED:EFFR",
        source="FRED",
        raw_code="EFFR",
        description="Effective Federal Funds Rate (FRED mirror, T+1 biz 09:00 ET, %)",
        raw_unit=RawUnit.PERCENT,
        canonical_unit=CanonicalUnit.PERCENT,
        release_rule=ReleaseScheduleRule.NYFED_EFFR_NEXT_BIZ_0900_ET,
    ),
    "DGS10": SeriesSpec(
        series_id="FRED:DGS10",
        source="FRED",
        raw_code="DGS10",
        description="10-Year Treasury Constant Maturity Yield (%)",
        raw_unit=RawUnit.PERCENT,
        canonical_unit=CanonicalUnit.PERCENT,
        release_rule=ReleaseScheduleRule.TREASURY_CLOSE_1700_ET,
    ),
    "DGS2": SeriesSpec(
        series_id="FRED:DGS2",
        source="FRED",
        raw_code="DGS2",
        description="2-Year Treasury Constant Maturity Yield (%)",
        raw_unit=RawUnit.PERCENT,
        canonical_unit=CanonicalUnit.PERCENT,
        release_rule=ReleaseScheduleRule.TREASURY_CLOSE_1700_ET,
    ),
    "T10Y2Y": SeriesSpec(
        series_id="FRED:T10Y2Y",
        source="FRED",
        raw_code="T10Y2Y",
        description="10Y minus 2Y Treasury Spread (%)",
        raw_unit=RawUnit.PERCENT,
        canonical_unit=CanonicalUnit.PERCENT,
        release_rule=ReleaseScheduleRule.TREASURY_CLOSE_1700_ET,
    ),
    "T10YIE": SeriesSpec(
        series_id="FRED:T10YIE",
        source="FRED",
        raw_code="T10YIE",
        description="10-Year Breakeven Inflation Rate (%)",
        raw_unit=RawUnit.PERCENT,
        canonical_unit=CanonicalUnit.PERCENT,
        release_rule=ReleaseScheduleRule.TREASURY_CLOSE_1700_ET,
    ),
    "DTWEXBGS": SeriesSpec(
        series_id="FRED:DTWEXBGS",
        source="FRED",
        raw_code="DTWEXBGS",
        description="Nominal Broad U.S. Dollar Index (H.10 weekly batch release next Mon 16:15 ET)",
        raw_unit=RawUnit.INDEX_POINTS,
        canonical_unit=CanonicalUnit.INDEX_POINTS,
        release_rule=ReleaseScheduleRule.H10_NEXT_MONDAY_1615_ET,
    ),
    "BAMLH0A0HYM2": SeriesSpec(
        series_id="FRED:BAMLH0A0HYM2",
        source="FRED",
        raw_code="BAMLH0A0HYM2",
        description="ICE BofA US High Yield Index Option-Adjusted Spread (%)",
        raw_unit=RawUnit.PERCENT,
        canonical_unit=CanonicalUnit.PERCENT,
        release_rule=ReleaseScheduleRule.ICE_HY_OAS_NEXT_BIZ_0800_ET,
    ),
    "BAA10Y": SeriesSpec(
        series_id="FRED:BAA10Y",
        source="FRED",
        raw_code="BAA10Y",
        description="Moody's Seasoned Baa Corporate Bond Yield Relative to 10Y Treasury (%, T+1 biz 17:00 ET)",
        raw_unit=RawUnit.PERCENT,
        canonical_unit=CanonicalUnit.PERCENT,
        release_rule=ReleaseScheduleRule.MOODYS_CREDIT_NEXT_BIZ_1700_ET,
    ),
}


SERIES_REGISTRY: dict[str, SeriesSpec] = {
    spec.series_id: spec for spec in FRED_SERIES_REGISTRY.values()
}


SERIES_REGISTRY.update(
    {
        "MKT:BTC_USD": SeriesSpec(
            series_id="MKT:BTC_USD",
            source="MARKET",
            raw_code="BTC-USD",
            description="Coinbase native BTC/USD UTC daily close",
            raw_unit=RawUnit.USD_PRICE,
            canonical_unit=CanonicalUnit.USD_PRICE,
            release_rule=ReleaseScheduleRule.CRYPTO_UTC_DAILY_CLOSE,
        ),
        "FX:USDTUSD": SeriesSpec(
            series_id="FX:USDTUSD",
            source="MARKET",
            raw_code="USDT-USD",
            description="Coinbase UTC daily close in USD per USDT",
            raw_unit=RawUnit.RATIO,
            canonical_unit=CanonicalUnit.RATIO,
            release_rule=ReleaseScheduleRule.CRYPTO_UTC_DAILY_CLOSE,
        ),
        "MKT:ETHBTC": SeriesSpec(
            series_id="MKT:ETHBTC",
            source="MARKET",
            raw_code="ETHBTC",
            description="Native ETH/BTC UTC daily close",
            raw_unit=RawUnit.RATIO,
            canonical_unit=CanonicalUnit.RATIO,
            release_rule=ReleaseScheduleRule.CRYPTO_UTC_DAILY_CLOSE,
        ),
        "CFTC:TFF_FUT_133741": SeriesSpec(
            series_id="CFTC:TFF_FUT_133741",
            source="CFTC",
            raw_code="133741",
            description="CME standard BTC futures leveraged funds",
            raw_unit=RawUnit.CONTRACTS,
            canonical_unit=CanonicalUnit.CONTRACTS,
            release_rule=ReleaseScheduleRule.CFTC_FRIDAY_1530_ET,
        ),
    }
)


# Independent overlays, excluded from the regime backbone.
US_COT = {"ES": "CFTC:TFF_FUT_13874A", "NQ": "CFTC:TFF_FUT_209742"}
US_DAILY = {
    "US:SPX_CLOSE": "INDEX_POINTS",
    "US:SPY_CLOSE": "USD_PRICE",
    "US:VIX": "DECIMAL_RATE",
    "US:VIX3M": "DECIMAL_RATE",
    "US:VIX_TERM_RATIO": "RATIO",
    "US:SPX_GEX_GROSS": "USD_PER_1PCT",
    "US:SPY_GEX_GROSS": "USD_PER_1PCT",
    "US:SPX_GEX_FLIP": "INDEX_POINTS",
    "US:SPY_GEX_FLIP": "USD_PRICE",
}
for _contract, _sid in US_COT.items():
    SERIES_REGISTRY[_sid] = SeriesSpec(
        series_id=_sid,
        source="CFTC",
        raw_code=_sid.split("_")[-1],
        description=f"{_contract} leveraged funds",
        raw_unit=RawUnit.CONTRACTS,
        canonical_unit=CanonicalUnit.CONTRACTS,
        release_rule=ReleaseScheduleRule.CFTC_FRIDAY_1530_ET,
    )


class LpplsProfileConfig(BaseModel):
    pos_bubble_window: tuple[int, int]
    neg_bubble_window: tuple[int, int]
    step_dt1: int = Field(gt=0)
    m_range: tuple[float, float]
    omega_range: tuple[float, float]
    min_damping_D: float = Field(gt=0.0)
    min_oscillation_O: float = Field(gt=0.0)
    min_rel_amplitude: float = Field(ge=0.05)
    tc_denom_floor_days: int = Field(ge=3)
    tc_horizon_frac: float = Field(gt=0.0, le=0.5)
    tc_horizon_max_days: int = Field(gt=0)
    max_rel_err: float = Field(gt=0.0)
    ci_warn: float = Field(gt=0.0, lt=1.0)
    ci_strong: float = Field(gt=0.0, lt=1.0)


class BsadfProfileConfig(BaseModel):
    window_size_T: int = Field(gt=0)
    r0_formula: str
    r0_floor: float | None = None
    adf_lag_method: Literal["fixed", "BIC"]
    adf_lag_fixed: int | None = None
    adf_lag_max: int = Field(ge=1)
    forbid_aic: Literal[True] = True
    bootstrap_B: int = Field(ge=500)
    bootstrap_Sb: int = Field(gt=0)
    min_persistence_days: int = Field(gt=0)
    trigger_quantile: Literal[95, 99]


class PreprocessingConfig(BaseModel):
    lppls_transform: Literal["log_price", "synthetic_zero_coupon_log_price"]
    bsadf_transform: Literal["log_price", "yield_level"]
    lppls_duration_years: float | None = None
    lppls_par_value: float | None = None


class CriticalityProfile(BaseModel):
    series_id: str
    calendar_days_per_year: Literal[252, 365]
    calendar_type: Literal["trading_days", "calendar_days_utc"]
    preprocessing: PreprocessingConfig
    lppls: LpplsProfileConfig
    bsadf: BsadfProfileConfig


DEFAULT_PROFILES_PATH = Path(__file__).with_name("criticality_profiles.yaml")


def load_criticality_profiles(
    path: Path = DEFAULT_PROFILES_PATH,
) -> dict[str, CriticalityProfile]:
    """Load and validate asset-specific LPPLS/BSADF criticality profiles."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "profiles" not in raw:
        raise ValueError(f"Invalid criticality profiles YAML structure at {path}")
    return {
        name: CriticalityProfile.model_validate(cfg)
        for name, cfg in raw["profiles"].items()
    }
