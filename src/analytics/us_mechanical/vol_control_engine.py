"""Closed-session volatility budgets and causal roll scenarios."""

from __future__ import annotations

from datetime import date
from math import fsum, isfinite, log, sqrt

from .market_data import next_days, sessions
from .schemas import RolloffEntry, VolControlReport


def leverage(vol: float, target: float = 0.10, cap: float = 1.5) -> float:
    if vol < 0 or target <= 0 or cap <= 0:
        raise ValueError("INVALID_BUDGET")
    return cap if vol == 0 else min(cap, target / vol)


def returns(prices: list[float]) -> list[float]:
    if any(p <= 0 or not isfinite(p) for p in prices):
        raise ValueError("INVALID_PRICE")
    return [log(b / a) for a, b in zip(prices, prices[1:], strict=False)]


def vols(values: list[float]) -> tuple[float, float]:
    if len(values) < 60:
        raise ValueError("INSUFFICIENT_HISTORY")

    def rv(n: int) -> float:
        return sqrt(252 / n * fsum(x * x for x in values[-n:]))

    return rv(20), rv(60)


def roll(
    prices: list[float], day: date, horizon: int = 10, *, aum: float = 1e9, vix: float | None = None
) -> VolControlReport | None:
    if type(horizon) is not int or not 1 <= horizon <= 10 or not 0 < aum < float("inf"):
        raise ValueError("INVALID_SCENARIO")
    if len(prices) < 61:
        return None
    r = returns(prices[-61:])
    a, b = vols(r)
    w = leverage(max(a, b))
    alert = None
    if vix is not None:
        if a < 0.11 and vix > 0.20:
            alert = "PRE_DELEVERAGING_RISK"
        elif a > 0.22 and vix < a and any(abs(x) > 0.025 for x in r[-20:-15]):
            alert = "MECHANICAL_REBUY_WINDOW"
    days = sessions(day, 60)
    future = next_days(day, horizon)
    entries = []
    for amplitude in (0.0, 0.005, 0.01, 0.02):
        path = r.copy()
        previous = w
        for i, d in enumerate(future):
            path.append(amplitude)
            # Re-sum the two shifted slices to avoid cancellation near zero.
            short, long = vols(path)
            weight = leverage(max(short, long))
            entries.append(
                RolloffEntry(
                    day=d,
                    session_number=i + 1,
                    amplitude=amplitude,
                    out20_day=days[i - 20],
                    out60_day=days[i],
                    out20=r[i - 20],
                    out60=r[i],
                    rv20=short,
                    rv60=long,
                    active_window=20 if short >= long else 60,
                    weight=weight,
                    delta_weight=weight - previous,
                    cumulative_weight_change=weight - w,
                    flow_usd=(weight - previous) * aum,
                    cumulative_flow_usd=(weight - w) * aum,
                )
            )
            previous = weight
    return VolControlReport(
        rv20=a,
        rv60=b,
        active_window=20 if a >= b else 60,
        weight=w,
        alert=alert,
        calendar=entries,
        aum_assumption_usd=aum,
    )
