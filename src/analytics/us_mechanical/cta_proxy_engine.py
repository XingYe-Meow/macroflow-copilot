"""Hypothetical vintage P&L relative to a fixed risk budget."""

from __future__ import annotations

from datetime import datetime
from math import exp, isfinite, log, sqrt

from src.config.series_registry import ReleaseScheduleRule
from src.ingestion.base import compute_release_timestamp
from src.storage.models import RawSeriesRecord

from .schemas import CotCrowdingReport, CtaExposureReport, Leg, Shock
from .vol_control_engine import returns, vols

PERIODS = ((10, 20, 0.25), (50, 100, 0.50), (150, 200, 0.25))


def _clip(x: float) -> float:
    return max(-1.0, min(1.0, x))


def _legs(p: list[float], vol: float) -> list[Leg]:
    legs = []
    for a, b, w in PERIODS:
        budget = max(1e-8, vol * sqrt((a + b) / 504))
        pnl = (log(p[-1] / p[-1 - a]) + log(p[-1] / p[-1 - b])) / 2
        flip = sqrt(p[-a] * p[-b])
        legs.append(
            Leg(
                periods=(a, b),
                weight=w,
                exposure=_clip(pnl / budget),
                flip=flip,
                distance_ratio=flip / p[-1] - 1,
            )
        )
    return legs


def _total(legs: list[Leg]) -> float:
    return sum(x.weight * x.exposure for x in legs)


def _root(legs: list[Leg], vol: float) -> float | None:
    if all(abs(x.exposure) == 1 for x in legs):
        return None
    # Freeze today's risk budget. Between saturation points the sum is affine in log price.
    lines = [(log(x.flip), max(1e-8, vol * sqrt(sum(x.periods) / 504)), x.weight) for x in legs]
    knots = sorted({c + s * b for c, b, _ in lines for s in (-1, 1)})

    def f(x: float) -> float:
        return sum(w * _clip((x - c) / b) for c, b, w in lines)

    for left, right in zip(knots, knots[1:], strict=False):
        if (
            all(abs((left + right) / 2 - c) >= b for c, b, _ in lines)
            and abs(f((left + right) / 2)) < 1e-12
        ):
            return None
    for left, right in zip(knots, knots[1:], strict=False):
        low, high = f(left), f(right)
        if low <= 0 <= high and high > low:
            x = left - low * (right - left) / (high - low)
            return exp(x) if any(abs(x - c) < b for c, b, _ in lines) else None
    return None


def cta(prices: list[float], aum: float = 1e9) -> CtaExposureReport | None:
    if not 0 < aum < float("inf"):
        raise ValueError("INVALID_AUM")
    if len(prices) < 201:
        return None
    p = prices[-201:]
    a, b = vols(returns(p))
    legs = _legs(p, max(a, b))
    base = _total(legs)
    shocks = []
    for k in range(-2, 3):
        factor = 1 + k * a / sqrt(52)
        if factor <= 0:
            continue
        path = p + [p[-1] * factor ** (i / 5) for i in range(1, 6)]
        new = _total(_legs(path, max(vols(returns(path)))))
        shocks.append(
            Shock(
                k=k,
                price=path[-1],
                exposure=new,
                delta_exposure=new - base,
                flow_usd=(new - base) * aum,
            )
        )
    return CtaExposureReport(
        exposure=base, legs=legs, flip=_root(legs, max(a, b)), shocks=shocks, aum_assumption_usd=aum
    )


def crowding(rows: list[RawSeriesRecord], cutoff: datetime) -> CotCrowdingReport:
    eligible = []
    for r in rows:
        gate = compute_release_timestamp(
            r.observation_date, ReleaseScheduleRule.CFTC_FRIDAY_1530_ET
        )
        net = r.metadata.get("lev_money_net", r.value)
        if (
            r.observation_date.weekday() == 1
            and max(gate, r.release_timestamp) <= cutoff
            and isinstance(net, (float, int))
            and isfinite(net)
        ):
            eligible.append((r, net))
    eligible = eligible[-156:]
    if not eligible:
        return CotCrowdingReport(weeks=0)
    r, net = eligible[-1]
    pct = label = None
    if len(eligible) == 156:
        values = [v for _, v in eligible]
        pct = 100 * (sum(v < net for v in values) + (values.count(net) + 1) / 2) / 156
        label = "HIGH_LONG" if pct >= 90 else "HIGH_SHORT" if pct <= 10 else "INTERMEDIATE"
    return CotCrowdingReport(
        weeks=len(eligible),
        observation_date=r.observation_date,
        release_timestamp=max(
            r.release_timestamp,
            compute_release_timestamp(r.observation_date, ReleaseScheduleRule.CFTC_FRIDAY_1530_ET),
        ),
        lev_money_net=net,
        asset_mgr_net=r.metadata.get("asset_mgr_net"),
        percentile=pct,
        crowding=label,
    )
