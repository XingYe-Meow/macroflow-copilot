"""Unsigned option sensitivity and separately labelled dealer scenarios."""

from __future__ import annotations

from math import erf, exp, log, pi, sqrt

import numpy as np

from src.storage.us_mechanical_models import OptionChainSnapshot

from .schemas import GexReport


def _d1(s: float, k: float, iv: float, t: float, r: float) -> float:
    if min(s, k, iv, t) <= 0:
        raise ValueError("INVALID_GAMMA_INPUT")
    return (log(s / k) + (r + iv**2 / 2) * t) / (iv * sqrt(t))


def gamma(s: float, k: float, iv: float, t: float, r: float) -> float:
    return exp(-0.5 * _d1(s, k, iv, t, r) ** 2) / (sqrt(2 * pi) * s * iv * sqrt(t))


def exposure(oi: int, sensitivity: float, spot: float, multiplier: int) -> float:
    return oi * sensitivity * spot**2 * multiplier * 0.01


def zeros(grid: list[float], curve: list[float]) -> list[float]:
    if not any(curve):
        return []
    result = []
    for i, y in enumerate(curve):
        if y == 0:
            if (i == 0 or curve[i - 1] != 0) and (i == len(curve) - 1 or curve[i + 1] != 0):
                result.append(grid[i])
        elif i and (y < 0 < curve[i - 1] or y > 0 > curve[i - 1]):
            result.append(grid[i] - y * (grid[i] - grid[i - 1]) / (y - curve[i - 1]))
    return result


def gex(chain: OptionChainSnapshot, rate: float) -> GexReport | None:
    s = chain.spot_price
    grid = s * np.arange(900, 1101) / 1000
    curve = np.zeros_like(grid)
    gross = 0.0
    walls: dict[str, dict[float, float]] = {"C": {}, "P": {}}
    count = estimated = 0
    for c in chain.contracts:
        days = (c.expiry - chain.day).days
        if not (2 <= days <= 60 and c.oi > 0 and c.iv > 0.01):
            continue
        t = days / 365
        delta = c.delta
        if delta is None:
            delta = (1 + erf(_d1(s, c.strike, c.iv, t, rate) / sqrt(2))) / 2 - int(c.kind == "P")
        if abs(delta) < 0.05:
            continue
        count += 1
        estimated += int(c.delta is None)
        contribution = exposure(c.oi, gamma(s, c.strike, c.iv, t, rate), s, c.multiplier)
        gross += contribution
        bucket = walls[c.kind]
        bucket[c.strike] = bucket.get(c.strike, 0) + contribution
        scale = c.iv * sqrt(t)
        d = (np.log(grid / c.strike) + (rate + c.iv**2 / 2) * t) / scale
        curve += (
            (1 if c.kind == "C" else -1)
            * c.oi
            * c.multiplier
            * 0.01
            * grid
            * np.exp(-0.5 * d * d)
            / (sqrt(2 * pi) * scale)
        )
    if not count:
        return None
    roots = zeros(grid.tolist(), curve.tolist())

    def wall(kind: str) -> float | None:
        return min(walls[kind], key=lambda k: (-walls[kind][k], k), default=None)

    return GexReport(
        gross_gex_usd_per_1pct=gross,
        net_gex_usd_per_1pct=sum(walls["C"].values()) - sum(walls["P"].values()),
        gamma_flip_level=min(roots, key=lambda x: abs(x - s), default=None),
        flip_candidates=roots,
        call_wall=wall("C"),
        put_wall=wall("P"),
        eligible=count,
        estimated_deltas=estimated,
        rate=rate,
        spot_price=s,
        observation_ts=chain.observation_ts,
        release_timestamp=chain.release_timestamp,
        chain_hash=chain.content_hash,
    )
