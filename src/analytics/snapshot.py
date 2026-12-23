"""Deterministic facts_payload snapshot builder and DuckDB persistence."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from src.analytics.bubble_criticality import evaluate_criticality_suite
from src.analytics.crypto_mechanical.aggregator import snapshot as crypto_snapshot
from src.analytics.fx_offshore import evaluate_fx_offshore
from src.analytics.liquidity_plumbing import evaluate_liquidity_plumbing
from src.analytics.models import (
    CrossValidationDecision,
    CrossValidationTagLiteral,
    DataFreshnessWarning,
    FactsPayload,
    RiskControlsReport,
)
from src.analytics.positioning_flows import evaluate_positioning_flows
from src.analytics.rates_credit import evaluate_rates_credit
from src.analytics.regime_hmm import evaluate_regime_hmm
from src.analytics.risk_engine import (
    evaluate_all_active_theses,
    evaluate_cross_validation_action,
)
from src.analytics.us_mechanical.aggregator import snapshot as us_snapshot
from src.ingestion.adapters.futures_provider import FuturesQuoteProvider
from src.storage.db import MacroFlowDB
from src.storage.models import FactsSnapshotRecord, ensure_utc_timestamp


def _make_snapshot_id(as_of_utc: datetime, assets: Sequence[str]) -> str:
    stamp = as_of_utc.strftime("%Y%m%dT%H%M%SZ")
    digest = hashlib.sha256(",".join(sorted(assets)).encode("utf-8")).hexdigest()[:8]
    return f"snap_{stamp}_{digest}"


def build_facts_payload(
    db: MacroFlowDB,
    as_of_timestamp: datetime,
    *,
    futures_provider: FuturesQuoteProvider | None = None,
    assets: Sequence[str] = ("QQQ", "GOLD", "US10Y", "BTC"),
    policy_backstop_events: Sequence[str] = (),
    persist: bool = True,
    export_json_path: Path | None = None,
) -> FactsPayload:
    """Build an immutable deterministic ``facts_payload`` strictly point-in-time."""
    as_of_utc = ensure_utc_timestamp(as_of_timestamp)

    plumbing = evaluate_liquidity_plumbing(db, as_of_utc)
    rates = evaluate_rates_credit(db, as_of_utc)
    fx = evaluate_fx_offshore(db, as_of_utc, futures_provider=futures_provider)
    us = None
    if db.has_us_mechanical():
        candidate = us_snapshot(db, "SPX", as_of_utc)
        # Legacy weekly positioning alone does not opt old databases into the extension.
        if (
            candidate.data_coverage.closed_sessions
            or candidate.gex
            or candidate.vix is not None
            or candidate.data_coverage.vix3m_release is not None
        ):
            us = candidate
    positioning = evaluate_positioning_flows(db, as_of_utc, us_snapshot=us)
    criticality = evaluate_criticality_suite(
        db, as_of_utc, assets=tuple(assets), persist=persist
    )

    # Phase 3: three-state Gaussian HMM with MAD Winsorization and asymmetric hysteresis
    regime_block = evaluate_regime_hmm(
        db,
        as_of_utc,
        plumbing_fallback=plumbing.plumbing_status,
    )

    positive_corr_crowded = (
        positioning.spy_tlt_corr_60d is not None and positioning.spy_tlt_corr_60d > 0.25
    )
    basis_stable = (
        bool(fx.triple_selloff.basis_stable)
        if fx.triple_selloff.basis_stable is not None
        else True
    )
    deanchor_detail = criticality.macro_deanchor.get("QQQ_VS_REAL10Y")
    deanchor_explosive = (
        deanchor_detail is not None
        and deanchor_detail.bsadf_regime in {"EXPLOSIVE_95", "EXPLOSIVE_99"}
    )
    policy_backstop_active = bool(policy_backstop_events)

    cv_decisions: dict[str, CrossValidationDecision] = {
        key: evaluate_cross_validation_action(
            detail=detail,
            plumbing_status=plumbing.plumbing_status,
            positive_corr_crowded=positive_corr_crowded,
            basis_stable=basis_stable,
            deanchor_explosive=deanchor_explosive,
            policy_backstop_active=policy_backstop_active,
        )
        for key, detail in criticality.assets.items()
    }
    cross_tags: dict[str, CrossValidationTagLiteral] = {
        key: dec.tag for key, dec in cv_decisions.items()
    }

    # Strictly read-only kill-switch evaluation (mutate_status=False)
    thesis_evals = evaluate_all_active_theses(
        db,
        as_of_utc,
        plumbing=plumbing,
        rates=rates,
        positioning=positioning,
        criticality=criticality,
        policy_backstop_events=policy_backstop_events,
        mutate_status=False,
    )
    risk_controls = RiskControlsReport(
        cross_validation_decisions=cv_decisions,
        active_thesis_evaluations=thesis_evals,
        any_kill_switch_triggered=any(ev.triggered_any for ev in thesis_evals),
        warnings=[],
    )

    all_warnings: list[DataFreshnessWarning] = [
        *plumbing.warnings,
        *rates.warnings,
        *fx.warnings,
        *positioning.warnings,
        *criticality.warnings,
        *regime_block.warnings,
        *risk_controls.warnings,
    ]

    snapshot_id = _make_snapshot_id(as_of_utc, assets)
    crypto = None
    if {"crypto_venue_metrics", "crypto_etf_daily_flows"}.issubset(db.list_tables()):
        result = crypto_snapshot(db, as_of_utc)
        if result.available:
            crypto = result
    if us is not None:
        # Keep the pre-extension identifier untouched when rebuilding the same cutoff.
        snapshot_id += "_us_" + hashlib.sha256(us.model_dump_json().encode()).hexdigest()[:16]
        all_warnings.extend(
            DataFreshnessWarning(code="US_DEGRADED", severity="DEGRADED", message=c)
            for c in us.degraded_components
        )
    payload = FactsPayload(
        us_mechanical=us,
        crypto_mechanical=crypto,
        snapshot_id=snapshot_id,
        as_of_timestamp=as_of_utc,
        plumbing_status=plumbing.plumbing_status,
        regime=regime_block,
        cross_validation_tags=cross_tags,
        risk_controls=risk_controls,
        liquidity_plumbing=plumbing,
        rates_credit=rates,
        fx_offshore=fx,
        positioning_flows=positioning,
        criticality=criticality,
        data_freshness_warnings=all_warnings,
        metadata={
            "schema_version": "phase3_v1",
            "assets": list(assets),
            "regime_source": regime_block.source,
        },
    )

    if persist:
        db.upsert_facts_snapshot(
            FactsSnapshotRecord(
                snapshot_id=payload.snapshot_id,
                as_of_timestamp=payload.as_of_timestamp,
                regime_state=payload.regime.regime_state,
                regime_probs=payload.regime.regime_probs,
                plumbing_status=payload.plumbing_status,
                payload=payload.model_dump(mode="json"),
            )
        )

    if export_json_path is not None:
        export_json_path.parent.mkdir(parents=True, exist_ok=True)
        export_json_path.write_text(
            json.dumps(payload.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return payload
