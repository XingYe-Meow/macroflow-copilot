"""Pydantic v2 data models for the deterministic Phase 2 analytics kernel.

Unit conventions:
- Dollar balance / flow fields end with ``_usd_m`` (canonical ``USD_MILLIONS``).
- All rate spreads and yield differences end with ``_bps`` (PERCENT diff * 100).
- Level yields and percentage ratios end with ``_pct`` or ``_ratio``.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.analytics.crypto_mechanical.schemas import Snapshot as CryptoSnapshot
from src.analytics.us_mechanical.schemas import UsMechanicalSnapshot
from src.storage.models import (
    BsadfRegimeLiteral,
    PlumbingStatusLiteral,
    RegimeStateLiteral,
    ThesisDirectionLiteral,
    ThesisStatusLiteral,
    TrackTypeLiteral,
)

WarningSeverityLiteral = Literal["INFO", "WARNING", "DEGRADED"]
SpreadRegimeLiteral = Literal["NORMAL", "LOCAL_DELEVERAGING", "GLOBAL_FUNDING_FREEZE", "UNAVAILABLE"]
CurveQuadrantLiteral = Literal[
    "BEAR_FLATTENER",
    "BEAR_STEEPENER",
    "BULL_FLATTENER",
    "BULL_STEEPENER",
    "UNAVAILABLE",
]
TrendDirectionLiteral = Literal["RISING", "FALLING", "FLAT", "UNAVAILABLE"]
TripleSelloffTagLiteral = Literal[
    "NONE",
    "EX_POST_HEDGING",
    "OFFSHORE_DOLLAR_STRESS",
    "UNAVAILABLE",
]
RebalanceDirectionLiteral = Literal[
    "SELL_EQUITY_BUY_BONDS",
    "BUY_EQUITY_SELL_BONDS",
    "NEUTRAL",
    "INACTIVE",
]
ResonanceStateLiteral = Literal["NONE", "LOCAL_CROWDING", "CRITICAL_PHASE"]
CrossValidationTagLiteral = Literal[
    "HIGH_FRAGILITY_PHASE_TRANSITION",
    "LIQUIDITY_DRIVEN_MELTUP",
    "FORCED_LIQUIDATION_EXHAUSTION",
    "ORDERLY_REPRICING",
]


class DataFreshnessWarning(BaseModel):
    """Structured data quality, degradation, or fallback warning."""

    code: str
    series_id: str | None = None
    severity: WarningSeverityLiteral
    message: str


class NetLiquidityPoint(BaseModel):
    """Wednesday point-in-time Fed net liquidity observation (WALCL - WDTGAL - RRPONTSYD)."""

    observation_date: date
    walcl_usd_m: float
    wdtgal_usd_m: float
    rrpontsyd_usd_m: float
    net_liquidity_usd_m: float
    delta_1w_usd_m: float | None = None
    delta_4w_usd_m: float | None = None
    delta_13w_usd_m: float | None = None


class LiquidityPlumbingReport(BaseModel):
    """Money market plumbing and Fed balance-sheet buffer diagnostic."""

    as_of_timestamp: datetime
    plumbing_status: PlumbingStatusLiteral
    latest_net_liquidity: NetLiquidityPoint | None = None
    net_liquidity_history: list[NetLiquidityPoint] = Field(default_factory=list)
    wresbal_usd_m: float | None = None
    on_rrp_usd_m: float | None = None
    on_rrp_ratio: float | None = None
    buffer_exhaustion_warning: bool = False
    sofr_pct: float | None = None
    effr_pct: float | None = None
    tgcr_pct: float | None = None
    iorb_pct: float | None = None
    sofr_iorb_spread_bps: float | None = None
    effr_iorb_spread_bps: float | None = None
    sofr_tail_dispersion_bps: float | None = None
    gcf_tgcr_spread_bps: float | None = None
    spread_basis_source: str | None = None
    repo_dispersion_regime: SpreadRegimeLiteral = "UNAVAILABLE"
    srf_20d_max_usd_m: float | None = None
    srf_20d_max_date: date | None = None
    srf_20d_obs_count: int = 0
    srf_pressure_triggered: bool = False
    ofr_fsi_latest: float | None = None
    ofr_fsi_funding_latest: float | None = None
    rde_value: float | None = None
    rde_status: Literal["OK", "DEGRADED_UNAVAILABLE"] = "DEGRADED_UNAVAILABLE"
    status_reasons: list[str] = Field(default_factory=list)
    warnings: list[DataFreshnessWarning] = Field(default_factory=list)


class CurveQuadrantResult(BaseModel):
    """Discrete yield curve regime classification from ΔDGS2 and ΔDGS10."""

    horizon_days: int
    delta_dgs2_bps: float | None = None
    delta_dgs10_bps: float | None = None
    delta_slope_bps: float | None = None
    quadrant: CurveQuadrantLiteral = "UNAVAILABLE"
    equity_risk_reward_warning: bool = False


class AuctionMicrostructureSummary(BaseModel):
    """Latest Treasury auction demand breakdown for 3Y/10Y/30Y."""

    series_id: str
    term: str
    auction_date: date | None = None
    total_accepted_usd_m: float | None = None
    primary_dealer_takedown_pct: float | None = None
    primary_dealer_delta_pct: float | None = None
    indirect_bidder_pct: float | None = None
    indirect_bidder_delta_pct: float | None = None
    indirect_trend: TrendDirectionLiteral = "UNAVAILABLE"
    bid_to_cover_ratio: float | None = None
    high_yield_pct: float | None = None
    observation_count: int = 0


class RatesCreditReport(BaseModel):
    """Real rates, ACM term premium, curve quadrants, auctions, and credit divergence."""

    as_of_timestamp: datetime
    dgs10_pct: float | None = None
    dgs2_pct: float | None = None
    t10yie_pct: float | None = None
    implied_real_10y_pct: float | None = None
    curve_2s10s_bps: float | None = None
    acm_tp10_bps: float | None = None
    acm_rny10_pct: float | None = None
    quadrant_5d: CurveQuadrantResult
    quadrant_20d: CurveQuadrantResult
    auctions_by_term: dict[str, AuctionMicrostructureSummary] = Field(default_factory=dict)
    ebp_bps: float | None = None
    ebp_delta_bps: float | None = None
    hy_oas_bps: float | None = None
    hy_oas_delta_bps: float | None = None
    credit_divergence_flag: bool = False
    warnings: list[DataFreshnessWarning] = Field(default_factory=list)


class CrossCurrencyBasisResult(BaseModel):
    """CME/ClarusFT synthetic EUR/USD cross-currency basis calculation."""

    sofr_price: float
    estr_price: float
    fx_near: float
    fx_far: float
    days: int
    r_usd: float
    r_eur: float
    implied_eur_rate: float
    basis_bps: float
    quote_source: str = "DIRECT"
    is_mock: bool = False


class TripleSelloffDiagnostic(BaseModel):
    """Simultaneous 10Y yield up + equity down + broad USD down diagnostic."""

    active: bool = False
    tag: TripleSelloffTagLiteral = "UNAVAILABLE"
    delta_dgs10_5d_bps: float | None = None
    equity_5d_ret_pct: float | None = None
    usd_5d_ret_pct: float | None = None
    basis_bps: float | None = None
    basis_stable: bool | None = None
    asian_session_usd_change_pct: float | None = None


class FxOffshoreReport(BaseModel):
    """Broad USD, synthetic cross-currency basis, and ex-post FX hedging report."""

    as_of_timestamp: datetime
    basis: CrossCurrencyBasisResult | None = None
    dtwexbgs_latest: float | None = None
    dtwexbgs_delta_5d_pct: float | None = None
    dtwexbgs_delta_20d_pct: float | None = None
    triple_selloff: TripleSelloffDiagnostic
    warnings: list[DataFreshnessWarning] = Field(default_factory=list)


class RiskParityState(BaseModel):
    """Two-asset risk-parity gross leverage state."""

    target_vol: float
    equity_vol: float
    bond_vol: float
    corr: float
    weight_equity: float
    weight_bond: float
    gross_leverage: float


class RiskParityDeleveragingResult(BaseModel):
    """Forced deleveraging resulting from equity-bond correlation flip."""

    before: RiskParityState
    after: RiskParityState
    forced_deleveraging_pct: float
    leverage_change_pct: float


class CftcContractCrowding(BaseModel):
    """CFTC TFF contract positioning percentile rank and weekly change."""

    contract_key: str
    series_id: str
    observation_date: date | None = None
    weeks_available: int = 0
    lev_money_net: float | None = None
    lev_money_delta_1w: float | None = None
    lev_money_percentile: float | None = None
    asset_mgr_net: float | None = None
    asset_mgr_delta_1w: float | None = None
    asset_mgr_percentile: float | None = None


class MonthEndRebalanceSignal(BaseModel):
    """60/40 month-end / quarter-end pension rebalance signal (T-8 to T-1)."""

    active: bool
    trading_days_to_month_end: int
    equity_mtd_ret_pct: float | None = None
    bond_mtd_ret_pct: float | None = None
    spread_mtd_pct: float | None = None
    equity_qtd_ret_pct: float | None = None
    bond_qtd_ret_pct: float | None = None
    direction: RebalanceDirectionLiteral = "INACTIVE"


class PositioningFlowsReport(BaseModel):
    """Systematic risk-parity/vol-control leverage, CFTC TFF crowding, and month-end flows."""

    as_of_timestamp: datetime
    spy_tlt_window_obs: int = 0
    spy_realized_vol_60d: float | None = None
    tlt_realized_vol_60d: float | None = None
    spy_tlt_corr_60d: float | None = None
    current_risk_parity: RiskParityState | None = None
    vol_control_leverage: float | None = None
    cftc_crowding: dict[str, CftcContractCrowding] = Field(default_factory=dict)
    month_end_rebalance: MonthEndRebalanceSignal | None = None
    warnings: list[DataFreshnessWarning] = Field(default_factory=list)


class LpplsScaleBreakdown(BaseModel):
    """Short / Medium / Long window-group CI breakdown for multi-scale resonance gating."""

    short_ci: float | None = None
    medium_ci: float | None = None
    long_ci: float | None = None
    resonance_state: ResonanceStateLiteral = "NONE"


class CriticalitySignalDetail(BaseModel):
    """Full daily BSADF + multi-window DS LPPLS detail for an asset or deanchor track."""

    series_id: str
    asset_key: str
    track_type: TrackTypeLiteral
    as_of_date: date
    transform_lppls: str | None = None
    transform_bsadf: str
    yield_polarity_note: str | None = None
    bsadf_stat: float | None = None
    bsadf_cv90: float | None = None
    bsadf_cv95: float | None = None
    bsadf_cv99: float | None = None
    bsadf_regime: BsadfRegimeLiteral = "NORMAL"
    bsadf_r0: float | None = None
    bsadf_lag_k: int | None = None
    lppls_pos_ci: float | None = None
    lppls_neg_ci: float | None = None
    lppls_tc_median_days: float | None = None
    lppls_tc_iqr_days: tuple[float, float] | None = None
    valid_windows_count: int = 0
    total_windows_count: int = 0
    pos_scale_breakdown: LpplsScaleBreakdown = Field(default_factory=LpplsScaleBreakdown)
    neg_scale_breakdown: LpplsScaleBreakdown = Field(default_factory=LpplsScaleBreakdown)
    ci_persistence_count_5d: int = 0
    neg_ci_persistence_count_5d: int = 0
    lppls_alert_confirmed: bool = False
    lppls_neg_alert_confirmed: bool = False
    bsadf_persistence_days: int = 0
    bsadf_alert_confirmed: bool = False
    degraded_reason: str | None = None
    warnings: list[DataFreshnessWarning] = Field(default_factory=list)


class CriticalitySummaryReport(BaseModel):
    """Dual-track criticality summary covering asset prices and macro deanchor ratios."""

    as_of_timestamp: datetime
    assets: dict[str, CriticalitySignalDetail] = Field(default_factory=dict)
    macro_deanchor: dict[str, CriticalitySignalDetail] = Field(default_factory=dict)
    warnings: list[DataFreshnessWarning] = Field(default_factory=list)


KillSwitchLayerLiteral = Literal[
    "POLICY_BACKSTOP",
    "PLUMBING_NORMALIZATION_5D",
    "CROWDING_WASHOUT_OR_NEG_BUBBLE",
    "REAL_RATE_CREDIT_DIVERGENCE",
]
RegimeSourceLiteral = Literal["HMM_3STATE_GAUSSIAN", "FALLBACK_PLUMBING_PROXY"]


class RegimeAssessment(BaseModel):
    """Phase 3 three-state Gaussian HMM regime assessment with asymmetric hysteresis."""

    regime_state: RegimeStateLiteral
    raw_regime_state: RegimeStateLiteral
    regime_probs: dict[str, float]
    source: RegimeSourceLiteral
    pending_regime: RegimeStateLiteral | None = None
    pending_streak_days: int = 0
    escalate_confirm_days: int = 2
    deescalate_confirm_days: int = 5
    transition_confirmed_today: bool = False
    feature_zscores: dict[str, float] = Field(default_factory=dict)
    feature_values: dict[str, float | None] = Field(default_factory=dict)
    state_risk_scores: dict[str, float] = Field(default_factory=dict)
    training_window_obs: int = 0
    training_start_date: date | None = None
    training_end_date: date | None = None
    warnings: list[DataFreshnessWarning] = Field(default_factory=list)


RegimeProxyBlock = RegimeAssessment


class RegimeConfirmationStep(BaseModel):
    """Single step of the asymmetric escalation/de-escalation confirmation state machine."""

    raw_state: RegimeStateLiteral
    confirmed_state: RegimeStateLiteral
    pending_state: RegimeStateLiteral | None = None
    pending_streak: int = 0
    transition_confirmed: bool = False


class WalkforwardBacktestRow(BaseModel):
    """One out-of-sample day from the expanding-window causal HMM walk-forward backtest."""

    observation_date: date
    raw_state: RegimeStateLiteral
    confirmed_state: RegimeStateLiteral
    regime_probs: dict[str, float]
    refit_occurred: bool = False


class FaultLineCheckResult(BaseModel):
    """Validation check for a historical macro stress window."""

    name: str
    start_date: date
    end_date: date
    observations: int
    reached_non_calm: bool
    reached_deleveraging: bool
    peak_state: RegimeStateLiteral | None = None
    non_calm_days: int = 0
    deleveraging_days: int = 0


class WalkforwardBacktestReport(BaseModel):
    """Summary and daily trace of the strictly causal 21-day expanding HMM backtest."""

    start_date: date
    end_date: date
    total_days: int
    confirmed_switches: int
    switches_per_year: float
    avg_dwell_days: dict[str, float] = Field(default_factory=dict)
    rows: list[WalkforwardBacktestRow] = Field(default_factory=list)
    fault_line_checks: list[FaultLineCheckResult] = Field(default_factory=list)


class PositionSizingResult(BaseModel):
    """Volatility-scaled position sizing output linked to criticality cross-validation."""

    account_equity_usd: float
    max_risk_pct: float
    horizon_vol: float
    k_sigma: float
    effective_vol_band: float
    direction: ThesisDirectionLiteral
    cross_validation_tag: CrossValidationTagLiteral | None = None
    base_notional_usd: float
    sizing_multiplier: float
    adjusted_notional_usd: float
    forbid_chasing_highs: bool = False
    forbid_naked_short: bool = False
    hard_constraints: list[str] = Field(default_factory=list)
    recommended_structure: str = "LINEAR_WITHIN_VOL_BUDGET"


class EffectiveBetsAuditResult(BaseModel):
    """Covariance eigen-decomposition Meucci Effective Number of Bets audit."""

    asset_count: int
    asset_names: list[str] = Field(default_factory=list)
    enb_normal: float
    enb_crisis: float
    diversification_ratio_normal: float
    diversification_ratio_crisis: float
    portfolio_vol_normal: float
    portfolio_vol_crisis: float
    crisis_vol_multiplier: float
    diversification_collapse_pct: float
    concentration_warning: bool
    eigen_risk_shares_crisis: list[float] = Field(default_factory=list)


class CrossValidationDecision(BaseModel):
    """Deterministic action output from the criticality & macro-plumbing matrix."""

    asset_key: str
    tag: CrossValidationTagLiteral
    linear_long_cap_multiplier: float = 1.0
    forbid_chasing_highs: bool = False
    forbid_naked_short: bool = False
    short_exhaustion_circuit_breaker: bool = False
    deanchor_priority_warning: bool = False
    recommended_structure: str = "REGIME_DRIVEN"
    action_summary: str


class KillSwitchLayerResult(BaseModel):
    """Evaluation outcome for a single macro falsification kill-switch layer."""

    layer: KillSwitchLayerLiteral
    triggered: bool
    summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)


class ThesisKillSwitchEvaluation(BaseModel):
    """Four-layer falsification evaluation for one macro_theses row."""

    thesis_id: str
    instrument: str
    direction: ThesisDirectionLiteral
    current_status: ThesisStatusLiteral
    triggered_any: bool
    triggered_layers: list[KillSwitchLayerLiteral] = Field(default_factory=list)
    layers: list[KillSwitchLayerResult] = Field(default_factory=list)
    recommended_status: ThesisStatusLiteral
    status_mutated: bool = False


class RiskControlsReport(BaseModel):
    """Snapshot-level risk gating and read-only kill-switch summary."""

    cross_validation_decisions: dict[str, CrossValidationDecision] = Field(default_factory=dict)
    active_thesis_evaluations: list[ThesisKillSwitchEvaluation] = Field(default_factory=list)
    any_kill_switch_triggered: bool = False
    warnings: list[DataFreshnessWarning] = Field(default_factory=list)


class FactsPayload(BaseModel):
    """Immutable deterministic snapshot consumed read-only by MCP Server and LLM layer."""

    snapshot_id: str
    as_of_timestamp: datetime
    plumbing_status: PlumbingStatusLiteral
    regime: RegimeAssessment
    cross_validation_tags: dict[str, CrossValidationTagLiteral] = Field(default_factory=dict)
    risk_controls: RiskControlsReport | None = None
    liquidity_plumbing: LiquidityPlumbingReport
    rates_credit: RatesCreditReport
    fx_offshore: FxOffshoreReport
    positioning_flows: PositioningFlowsReport
    criticality: CriticalitySummaryReport
    us_mechanical: UsMechanicalSnapshot | None = Field(default=None, exclude_if=lambda x: x is None)
    crypto_mechanical: CryptoSnapshot | None = Field(default=None, exclude_if=lambda x: x is None)
    data_freshness_warnings: list[DataFreshnessWarning] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
