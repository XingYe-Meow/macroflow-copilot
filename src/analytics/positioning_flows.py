"""Systematic risk-parity deleveraging, vol-control, CFTC TFF crowding, and month-end flows."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, datetime, timedelta

import numpy as np

from src.analytics.models import (
    CftcContractCrowding,
    DataFreshnessWarning,
    MonthEndRebalanceSignal,
    PositioningFlowsReport,
    RebalanceDirectionLiteral,
    RiskParityDeleveragingResult,
    RiskParityState,
)
from src.analytics.us_mechanical.schemas import UsMechanicalSnapshot
from src.analytics.us_mechanical.vol_control_engine import leverage, returns, vols
from src.ingestion.base import is_us_business_day
from src.storage.db import MacroFlowDB
from src.storage.models import RawSeriesRecord

CFTC_TFF_CONTRACTS: dict[str, str] = {
    "UST_10Y": "CFTC:TFF_FUT_043602",
    "SP500": "CFTC:TFF_FUT_13874A",
    "JPY": "CFTC:TFF_FUT_097741",
    "EUR": "CFTC:TFF_FUT_099741",
}

CFTC_PERCENTILE_WINDOW_WEEKS = 156  # 3 years
DEFAULT_TARGET_VOL = 0.10
DEFAULT_MAX_VOL_CONTROL_LEVERAGE = 1.5
TRADING_DAYS_PER_YEAR = 252.0
REBALANCE_ACTIVE_DAYS = 8  # T-8 through T-1
REBALANCE_SPREAD_THRESHOLD = 0.01  # 1% return gap


def compute_risk_parity_leverage(
    target_vol: float,
    equity_vol: float,
    bond_vol: float,
    corr: float,
) -> RiskParityState:
    """Compute equal-risk-contribution two-asset risk parity weights and gross leverage.

    .. math::
        w_e = \\frac{\\sigma_{\\text{target}}}{\\sigma_e \\sqrt{2(1+\\rho)}}, \\quad
        w_b = \\frac{\\sigma_{\\text{target}}}{\\sigma_b \\sqrt{2(1+\\rho)}}, \\quad
        L_{\\text{gross}} = w_e + w_b
    """
    if target_vol <= 0.0 or equity_vol <= 0.0 or bond_vol <= 0.0:
        raise ValueError("Volatilities must be strictly positive")
    if not (-1.0 < corr <= 1.0):
        raise ValueError(f"Correlation must lie in (-1, 1], got {corr}")

    denom = math.sqrt(2.0 * (1.0 + corr))
    w_e = target_vol / (equity_vol * denom)
    w_b = target_vol / (bond_vol * denom)
    return RiskParityState(
        target_vol=target_vol,
        equity_vol=equity_vol,
        bond_vol=bond_vol,
        corr=corr,
        weight_equity=w_e,
        weight_bond=w_b,
        gross_leverage=w_e + w_b,
    )


def simulate_risk_parity_deleveraging(
    target_vol: float,
    equity_vol: float,
    bond_vol: float,
    corr_before: float,
    corr_after: float,
) -> RiskParityDeleveragingResult:
    """Simulate forced gross-leverage compression across an equity-bond correlation shift."""
    before = compute_risk_parity_leverage(target_vol, equity_vol, bond_vol, corr_before)
    after = compute_risk_parity_leverage(target_vol, equity_vol, bond_vol, corr_after)
    leverage_change_pct = (after.gross_leverage / before.gross_leverage - 1.0) * 100.0
    forced_deleveraging_pct = max(0.0, -leverage_change_pct)
    return RiskParityDeleveragingResult(
        before=before,
        after=after,
        forced_deleveraging_pct=forced_deleveraging_pct,
        leverage_change_pct=leverage_change_pct,
    )


def compute_vol_control_leverage(
    realized_vol: float,
    target_vol: float = DEFAULT_TARGET_VOL,
    max_leverage: float = DEFAULT_MAX_VOL_CONTROL_LEVERAGE,
) -> float:
    """Compute volatility-targeting fund exposure capped at max_leverage."""
    if realized_vol <= 0.0:
        raise ValueError("realized_vol must be strictly positive")
    if target_vol <= 0.0 or max_leverage <= 0.0:
        raise ValueError("target_vol and max_leverage must be strictly positive")
    return leverage(realized_vol, target_vol, max_leverage)


def compute_aligned_log_return_stats(
    spy_records: Sequence[RawSeriesRecord],
    tlt_records: Sequence[RawSeriesRecord],
    window: int = 60,
) -> tuple[float, float, float, int]:
    """Compute annualized log-return vols and correlation on STRICT date intersection.

    Never forward-fills missing dates: only dates with positive finite prices in
    BOTH ``SPY`` and ``TLT`` enter the log-return arrays.
    """
    spy_map = {
        r.observation_date: float(r.value)
        for r in spy_records
        if r.value is not None and math.isfinite(r.value) and r.value > 0.0
    }
    tlt_map = {
        r.observation_date: float(r.value)
        for r in tlt_records
        if r.value is not None and math.isfinite(r.value) and r.value > 0.0
    }
    common_dates = sorted(set(spy_map.keys()) & set(tlt_map.keys()))
    if len(common_dates) < 3:
        raise ValueError("Insufficient strictly aligned SPY/TLT dates (need >= 3 prices)")

    p_spy = np.array([spy_map[d] for d in common_dates], dtype=np.float64)
    p_tlt = np.array([tlt_map[d] for d in common_dates], dtype=np.float64)
    r_spy = np.diff(np.log(p_spy))
    r_tlt = np.diff(np.log(p_tlt))

    n_ret = min(window, len(r_spy))
    r_spy_w = r_spy[-n_ret:]
    r_tlt_w = r_tlt[-n_ret:]

    scale = math.sqrt(TRADING_DAYS_PER_YEAR)
    vol_spy = float(np.std(r_spy_w, ddof=1) * scale)
    vol_tlt = float(np.std(r_tlt_w, ddof=1) * scale)
    if vol_spy == 0.0 or vol_tlt == 0.0:
        corr = 0.0
    else:
        corr = float(np.corrcoef(r_spy_w, r_tlt_w)[0, 1])
        corr = max(-0.999999, min(1.0, corr))
    return vol_spy, vol_tlt, corr, n_ret


def _percentile_rank_inclusive(values: Sequence[float], latest: float) -> float | None:
    if not values:
        return None
    count_le = sum(1 for v in values if v <= latest)
    return 100.0 * count_le / len(values)


def _evaluate_cftc_contract(
    contract_key: str,
    series_id: str,
    records: list[RawSeriesRecord],
) -> CftcContractCrowding:
    if not records:
        return CftcContractCrowding(contract_key=contract_key, series_id=series_id)

    window_recs = records[-CFTC_PERCENTILE_WINDOW_WEEKS:]
    lev_series: list[float] = []
    am_series: list[float] = []

    for rec in window_recs:
        lev_val = rec.metadata.get("lev_money_net", rec.value)
        if lev_val is not None:
            lev_series.append(float(lev_val))
        am_val = rec.metadata.get("asset_mgr_net")
        if am_val is not None:
            am_series.append(float(am_val))

    latest_rec = window_recs[-1]
    latest_lev = latest_rec.metadata.get("lev_money_net", latest_rec.value)
    latest_am = latest_rec.metadata.get("asset_mgr_net")

    lev_delta: float | None = None
    if len(lev_series) >= 2:
        lev_delta = lev_series[-1] - lev_series[-2]
    am_delta: float | None = None
    if len(am_series) >= 2:
        am_delta = am_series[-1] - am_series[-2]

    return CftcContractCrowding(
        contract_key=contract_key,
        series_id=series_id,
        observation_date=latest_rec.observation_date,
        weeks_available=len(window_recs),
        lev_money_net=float(latest_lev) if latest_lev is not None else None,
        lev_money_delta_1w=lev_delta,
        lev_money_percentile=(
            _percentile_rank_inclusive(lev_series, float(latest_lev))
            if latest_lev is not None
            else None
        ),
        asset_mgr_net=float(latest_am) if latest_am is not None else None,
        asset_mgr_delta_1w=am_delta,
        asset_mgr_percentile=(
            _percentile_rank_inclusive(am_series, float(latest_am))
            if latest_am is not None
            else None
        ),
    )


def _period_return(records: Sequence[RawSeriesRecord], period_start: date) -> float | None:
    """Return cumulative percentage change from last observation prior to period_start."""
    valid = [r for r in records if r.value is not None and r.value > 0.0]
    if len(valid) < 2:
        return None
    before = [r for r in valid if r.observation_date < period_start]
    if not before:
        return None
    base = float(before[-1].value)
    latest = float(valid[-1].value)
    return latest / base - 1.0


def _business_days_remaining_in_month(as_of_dt: date) -> int:
    """Count remaining US business days in ``[as_of_dt, next_month)`` excluding federal holidays."""
    if as_of_dt.month == 12:
        next_month = date(as_of_dt.year + 1, 1, 1)
    else:
        next_month = date(as_of_dt.year, as_of_dt.month + 1, 1)
    count = 0
    cur = as_of_dt
    while cur < next_month:
        if is_us_business_day(cur):
            count += 1
        cur += timedelta(days=1)
    return count


def evaluate_month_end_rebalance(
    equity_mtd_ret: float | None,
    bond_mtd_ret: float | None,
    trading_days_to_month_end: int,
    equity_qtd_ret: float | None = None,
    bond_qtd_ret: float | None = None,
    *,
    is_quarter_end_month: bool = False,
) -> MonthEndRebalanceSignal:
    """Estimate mechanical 60/40 month-end / quarter-end rebalance direction (T-8 to T-1)."""
    active = 1 <= trading_days_to_month_end <= REBALANCE_ACTIVE_DAYS
    spread_mtd = (
        equity_mtd_ret - bond_mtd_ret
        if (equity_mtd_ret is not None and bond_mtd_ret is not None)
        else None
    )

    if not active:
        return MonthEndRebalanceSignal(
            active=False,
            trading_days_to_month_end=trading_days_to_month_end,
            equity_mtd_ret_pct=equity_mtd_ret * 100.0 if equity_mtd_ret is not None else None,
            bond_mtd_ret_pct=bond_mtd_ret * 100.0 if bond_mtd_ret is not None else None,
            spread_mtd_pct=spread_mtd * 100.0 if spread_mtd is not None else None,
            equity_qtd_ret_pct=equity_qtd_ret * 100.0 if equity_qtd_ret is not None else None,
            bond_qtd_ret_pct=bond_qtd_ret * 100.0 if bond_qtd_ret is not None else None,
            direction="INACTIVE",
        )

    effective_spread = spread_mtd
    if (
        is_quarter_end_month
        and equity_qtd_ret is not None
        and bond_qtd_ret is not None
        and effective_spread is not None
    ):
        qtd_spread = equity_qtd_ret - bond_qtd_ret
        if abs(qtd_spread) > abs(effective_spread):
            effective_spread = qtd_spread

    if effective_spread is None:
        direction: RebalanceDirectionLiteral = "NEUTRAL"
    elif effective_spread > REBALANCE_SPREAD_THRESHOLD:
        direction = "SELL_EQUITY_BUY_BONDS"
    elif effective_spread < -REBALANCE_SPREAD_THRESHOLD:
        direction = "BUY_EQUITY_SELL_BONDS"
    else:
        direction = "NEUTRAL"

    return MonthEndRebalanceSignal(
        active=True,
        trading_days_to_month_end=trading_days_to_month_end,
        equity_mtd_ret_pct=equity_mtd_ret * 100.0 if equity_mtd_ret is not None else None,
        bond_mtd_ret_pct=bond_mtd_ret * 100.0 if bond_mtd_ret is not None else None,
        spread_mtd_pct=spread_mtd * 100.0 if spread_mtd is not None else None,
        equity_qtd_ret_pct=equity_qtd_ret * 100.0 if equity_qtd_ret is not None else None,
        bond_qtd_ret_pct=bond_qtd_ret * 100.0 if bond_qtd_ret is not None else None,
        direction=direction,
    )


def evaluate_positioning_flows(
    db: MacroFlowDB,
    as_of_timestamp: datetime,
    *,
    target_vol: float = DEFAULT_TARGET_VOL,
    corr_window: int = 60,
    us_snapshot: UsMechanicalSnapshot | None = None,
) -> PositioningFlowsReport:
    """Evaluate systematic risk-parity/vol-control leverage, CFTC crowding, and rebalance flow."""
    warnings: list[DataFreshnessWarning] = []

    spy_rows = db.query_pit("MKT:SPY", as_of_timestamp)
    tlt_rows = db.query_pit("MKT:TLT", as_of_timestamp)

    spy_vol: float | None = None
    tlt_vol: float | None = None
    spy_tlt_corr: float | None = None
    n_obs = 0
    current_rp: RiskParityState | None = None
    vc_lev: float | None = None
    if us_snapshot is not None:
        if us_snapshot.vol_control:
            vc_lev = us_snapshot.vol_control.weight
    else:
        from src.analytics.us_mechanical.market_data import consecutive, due

        closed = consecutive(spy_rows, due(as_of_timestamp), as_of_timestamp)
        if len(closed) >= 61:
            vc_lev = leverage(max(vols(returns(closed))), target_vol)
    if vc_lev is None:
        warnings.append(
            DataFreshnessWarning(
                code="VOL_INSUFFICIENT_CLOSES",
                severity="DEGRADED",
                message="The joint volatility budget needs 61 consecutive closed sessions.",
            )
        )

    try:
        spy_vol, tlt_vol, spy_tlt_corr, n_obs = compute_aligned_log_return_stats(
            spy_rows, tlt_rows, window=corr_window
        )
        if n_obs < corr_window:
            warnings.append(
                DataFreshnessWarning(
                    code="SPY_TLT_CORR_WINDOW_PARTIAL",
                    series_id="MKT:SPY",
                    severity="WARNING",
                    message=f"Only {n_obs} strictly intersected SPY/TLT log returns (target: {corr_window}).",
                )
            )
        if spy_vol > 0.0 and tlt_vol > 0.0 and spy_tlt_corr > -1.0:
            current_rp = compute_risk_parity_leverage(target_vol, spy_vol, tlt_vol, spy_tlt_corr)
    except ValueError as exc:
        warnings.append(
            DataFreshnessWarning(
                code="SPY_TLT_STATS_UNAVAILABLE",
                series_id="MKT:SPY",
                severity="DEGRADED",
                message=str(exc),
            )
        )

    cftc_crowding: dict[str, CftcContractCrowding] = {}
    for key, series_id in CFTC_TFF_CONTRACTS.items():
        recs = db.query_pit(series_id, as_of_timestamp)
        crowding = _evaluate_cftc_contract(key, series_id, recs)
        cftc_crowding[key] = crowding
        if crowding.weeks_available == 0:
            warnings.append(
                DataFreshnessWarning(
                    code="CFTC_SERIES_UNAVAILABLE",
                    series_id=series_id,
                    severity="WARNING",
                    message=f"No CFTC TFF records available PIT for {series_id}.",
                )
            )
        elif crowding.weeks_available < CFTC_PERCENTILE_WINDOW_WEEKS:
            warnings.append(
                DataFreshnessWarning(
                    code="CFTC_WINDOW_PARTIAL",
                    series_id=series_id,
                    severity="INFO",
                    message=(
                        f"{series_id} has {crowding.weeks_available} weeks available "
                        f"(target 3Y window: {CFTC_PERCENTILE_WINDOW_WEEKS} weeks)."
                    ),
                )
            )

    as_of_date = as_of_timestamp.date()
    month_start = date(as_of_date.year, as_of_date.month, 1)
    q_month = ((as_of_date.month - 1) // 3) * 3 + 1
    quarter_start = date(as_of_date.year, q_month, 1)
    td_remaining = _business_days_remaining_in_month(as_of_date)

    month_end_signal = evaluate_month_end_rebalance(
        equity_mtd_ret=_period_return(spy_rows, month_start),
        bond_mtd_ret=_period_return(tlt_rows, month_start),
        trading_days_to_month_end=td_remaining,
        equity_qtd_ret=_period_return(spy_rows, quarter_start),
        bond_qtd_ret=_period_return(tlt_rows, quarter_start),
        is_quarter_end_month=as_of_date.month in {3, 6, 9, 12},
    )

    return PositioningFlowsReport(
        as_of_timestamp=as_of_timestamp,
        spy_tlt_window_obs=n_obs,
        spy_realized_vol_60d=spy_vol,
        tlt_realized_vol_60d=tlt_vol,
        spy_tlt_corr_60d=spy_tlt_corr,
        current_risk_parity=current_rp,
        vol_control_leverage=vc_lev,
        cftc_crowding=cftc_crowding,
        month_end_rebalance=month_end_signal,
        warnings=warnings,
    )
