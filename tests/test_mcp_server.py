"""Offline unit tests for the strictly read-only MCPServer (mcp 2.x) and audit logger."""

from __future__ import annotations

import asyncio
import math
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from src.analytics import bubble_criticality
from src.analytics.models import (
    CriticalitySignalDetail,
    CriticalitySummaryReport,
    CrossCurrencyBasisResult,
    CrossValidationDecision,
    CurveQuadrantResult,
    FactsPayload,
    FxOffshoreReport,
    LiquidityPlumbingReport,
    NetLiquidityPoint,
    PositioningFlowsReport,
    RatesCreditReport,
    RegimeAssessment,
    RiskControlsReport,
    RiskParityState,
    TripleSelloffDiagnostic,
)
from src.mcp_server.audit_logger import compute_response_sha256
from src.mcp_server.server import (
    RESOURCE_URIS,
    TOOL_NAMES,
    create_mcp_server,
    parse_as_of_date_or_timestamp,
    resolve_criticality_target,
)
from src.storage.db import MacroFlowDB
from src.storage.models import (
    BsadfCriticalValueRecord,
    FactsSnapshotRecord,
    MacroThesisRecord,
    RawSeriesRecord,
)


def _make_sample_facts(
    as_of: datetime | None = None,
    *,
    plumbing_status: str = "GREEN",
    qqq_tag: str = "ORDERLY_REPRICING",
    qqq_pos_ci: float = 0.12,
    qqq_pos_alert: bool = False,
    spy_tlt_corr: float = -0.35,
) -> FactsPayload:
    ts = as_of or datetime(2026, 12, 18, 22, 0, 0, tzinfo=UTC)
    obs_dt = ts.date()
    net_liq = NetLiquidityPoint(
        observation_date=obs_dt,
        walcl_usd_m=7_000_000.0,
        wdtgal_usd_m=700_000.0,
        rrpontsyd_usd_m=300_000.0,
        net_liquidity_usd_m=6_000_000.0,
        delta_1w_usd_m=-25_000.0,
        delta_4w_usd_m=-80_000.0,
        delta_13w_usd_m=-120_000.0,
    )
    plumbing = LiquidityPlumbingReport(
        as_of_timestamp=ts,
        plumbing_status=plumbing_status,  # type: ignore[arg-type]
        latest_net_liquidity=net_liq,
        net_liquidity_history=[net_liq],
        wresbal_usd_m=3_200_000.0,
        on_rrp_usd_m=300_000.0,
        on_rrp_ratio=0.0429,
        sofr_pct=4.31,
        effr_pct=4.33,
        iorb_pct=4.40,
        sofr_iorb_spread_bps=-9.0,
        effr_iorb_spread_bps=-7.0,
        srf_20d_max_usd_m=0.0,
        ofr_fsi_latest=-1.2,
        ofr_fsi_funding_latest=-0.4,
        rde_value=None,
        rde_status="DEGRADED_UNAVAILABLE",
    )
    rates = RatesCreditReport(
        as_of_timestamp=ts,
        dgs10_pct=4.25,
        dgs2_pct=4.10,
        t10yie_pct=2.30,
        implied_real_10y_pct=1.95,
        curve_2s10s_bps=15.0,
        acm_tp10_bps=42.0,
        acm_rny10_pct=3.83,
        quadrant_5d=CurveQuadrantResult(horizon_days=5, quadrant="BEAR_STEEPENER"),
        quadrant_20d=CurveQuadrantResult(horizon_days=20, quadrant="BEAR_STEEPENER"),
        ebp_bps=18.5,
        hy_oas_bps=295.0,
        credit_divergence_flag=False,
    )
    fx = FxOffshoreReport(
        as_of_timestamp=ts,
        basis=CrossCurrencyBasisResult(
            sofr_price=95.74,
            estr_price=97.71,
            fx_near=1.03525,
            fx_far=1.040425,
            days=91,
            r_usd=0.0426,
            r_eur=0.0229,
            implied_eur_rate=0.022711,
            basis_bps=-1.89,
            quote_source="MOCK",
            is_mock=True,
        ),
        dtwexbgs_latest=126.5,
        triple_selloff=TripleSelloffDiagnostic(active=False, tag="NONE", basis_bps=-1.89, basis_stable=True),
    )
    positioning = PositioningFlowsReport(
        as_of_timestamp=ts,
        spy_tlt_window_obs=60,
        spy_realized_vol_60d=0.12,
        tlt_realized_vol_60d=0.055,
        spy_tlt_corr_60d=spy_tlt_corr,
        current_risk_parity=RiskParityState(
            target_vol=0.10,
            equity_vol=0.12,
            bond_vol=0.055,
            corr=spy_tlt_corr,
            weight_equity=0.731,
            weight_bond=1.595,
            gross_leverage=2.326,
        ),
        vol_control_leverage=0.8333,
    )
    qqq_detail = CriticalitySignalDetail(
        series_id="MKT:QQQ",
        asset_key="QQQ",
        track_type="ASSET_PRICE",
        as_of_date=obs_dt,
        transform_lppls="log_price",
        transform_bsadf="log_price",
        bsadf_stat=1.15,
        bsadf_cv95=2.10,
        bsadf_cv99=2.85,
        bsadf_regime="EXPLOSIVE_95" if qqq_pos_alert else "NORMAL",
        lppls_pos_ci=qqq_pos_ci,
        lppls_neg_ci=0.03,
        lppls_tc_median_days=18.0 if qqq_pos_alert else None,
        valid_windows_count=12 if qqq_pos_alert else 2,
        total_windows_count=100,
        lppls_alert_confirmed=qqq_pos_alert,
        lppls_neg_alert_confirmed=False,
    )
    criticality = CriticalitySummaryReport(
        as_of_timestamp=ts,
        assets={"QQQ": qqq_detail},
        macro_deanchor={},
    )
    regime = RegimeAssessment(
        regime_state="CALM",
        raw_regime_state="CALM",
        regime_probs={"CALM": 0.831, "FRICTION": 0.124, "DELEVERAGING": 0.045},
        source="HMM_3STATE_GAUSSIAN",
        training_window_obs=500,
    )
    cv_dec = CrossValidationDecision(
        asset_key="QQQ",
        tag=qqq_tag,  # type: ignore[arg-type]
        linear_long_cap_multiplier=0.5 if qqq_tag == "HIGH_FRAGILITY_PHASE_TRANSITION" else 1.0,
        forbid_chasing_highs=(qqq_tag == "HIGH_FRAGILITY_PHASE_TRANSITION"),
        forbid_naked_short=(qqq_tag == "LIQUIDITY_DRIVEN_MELTUP"),
        recommended_structure=(
            "CALL_OPTION_REPLACEMENT"
            if qqq_tag == "LIQUIDITY_DRIVEN_MELTUP"
            else "REGIME_DRIVEN"
        ),
        action_summary="Deterministic decision.",
    )
    return FactsPayload(
        snapshot_id="snap_20261218T220000Z_test0001",
        as_of_timestamp=ts,
        plumbing_status=plumbing_status,  # type: ignore[arg-type]
        regime=regime,
        cross_validation_tags={"QQQ": qqq_tag},  # type: ignore[arg-type]
        risk_controls=RiskControlsReport(cross_validation_decisions={"QQQ": cv_dec}),
        liquidity_plumbing=plumbing,
        rates_credit=rates,
        fx_offshore=fx,
        positioning_flows=positioning,
        criticality=criticality,
        data_freshness_warnings=[],
        metadata={"schema_version": "phase3_v1"},
    )


def _seed_snapshot_db(db: MacroFlowDB, facts: FactsPayload) -> None:
    db.init_schema()
    db.upsert_facts_snapshot(
        FactsSnapshotRecord(
            snapshot_id=facts.snapshot_id,
            as_of_timestamp=facts.as_of_timestamp,
            regime_state=facts.regime.regime_state,
            regime_probs=facts.regime.regime_probs,
            plumbing_status=facts.plumbing_status,
            payload=facts.model_dump(mode="json"),
        )
    )


def _table_row_counts(db: MacroFlowDB) -> dict[str, int]:
    tables = (
        "raw_series",
        "bsadf_critical_values",
        "criticality_signals",
        "facts_snapshots",
        "macro_theses",
    )
    return {t: int(db.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables}


def test_mcp_allowlist_and_read_only_tool_annotations() -> None:
    with MacroFlowDB(":memory:") as db:
        db.init_schema()
        mcp, _ = create_mcp_server(db=db)

        resources = asyncio.run(mcp.list_resources())
        tools = asyncio.run(mcp.list_tools())

        assert {str(r.uri) for r in resources} == set(RESOURCE_URIS)
        assert {t.name for t in tools} == set(TOOL_NAMES)
        assert len(resources) == 5
        assert len(tools) == 11

        for tool in tools:
            assert tool.annotations is not None
            assert tool.annotations.read_only_hint is True
            assert tool.annotations.destructive_hint is False
            assert tool.annotations.idempotent_hint is True
            assert tool.annotations.open_world_hint is False
            dumped = tool.annotations.model_dump(by_alias=True)
            assert dumped["readOnlyHint"] is True
            assert dumped["destructiveHint"] is False
            assert dumped["idempotentHint"] is True
            assert dumped["openWorldHint"] is False


def test_empty_db_degrades_gracefully_without_writes() -> None:
    with MacroFlowDB(":memory:") as db:
        db.init_schema()
        _, service = create_mcp_server(db=db)
        before = _table_row_counts(db)

        env = service.get_latest_snapshot()
        assert env.read_only is True
        assert env.data["available"] is False
        assert any(w.code == "NO_PERSISTED_SNAPSHOT" for w in env.data_freshness_warnings)
        assert _table_row_counts(db) == before
        assert len(db.query_mcp_audit_logs()) == 1


def test_all_10_endpoints_audit_log_deterministic_hash_and_zero_mutation() -> None:
    facts = _make_sample_facts()
    with MacroFlowDB(":memory:") as db:
        _seed_snapshot_db(db, facts)
        # Seed an ACTIVE thesis whose POLICY_BACKSTOP kill-switch triggers immediately
        db.upsert_macro_thesis(
            MacroThesisRecord(
                thesis_id="th_active_001",
                created_at=datetime(2026, 12, 1, 15, 0, tzinfo=UTC),
                instrument="QQQ",
                direction="SHORT",
                sizing_params={"notional_usd": 10000.0},
                kill_switches={"policy_backstop": {"active": True}},
                status="ACTIVE",
            )
        )
        # Seed one raw series row
        db.upsert_raw_series(
            [
                RawSeriesRecord(
                    series_id="MKT:QQQ",
                    source="MARKET",
                    observation_date=date(2026, 12, 18),
                    release_timestamp=datetime(2026, 12, 18, 21, 0, tzinfo=UTC),
                    value=512.34,
                )
            ]
        )
        counts_before = _table_row_counts(db)
        _, service = create_mcp_server(db=db)

        # Call all 5 Resources
        e1 = service.get_latest_snapshot()
        e2 = service.get_plumbing_daily()
        e3 = service.get_positioning_weekly()
        e4 = service.get_criticality_daily()
        e5 = service.get_risk_kill_switches()
        assert e5.data["any_kill_switch_triggered"] is True
        assert e5.data["active_thesis_evaluations"][0]["status_mutated"] is False
        assert db.query_macro_theses(status="ACTIVE")[0].status == "ACTIVE"

        # Call all 5 Tools
        t1 = service.simulate_deleveraging_shock(rho_new=0.50, vol_multiplier=1.0)
        t2 = service.calculate_position_size(100_000.0, 0.02, 0.076)
        t3 = service.run_cross_currency_basis(95.74, 97.71, 1.03525, 1.040425, days=91)
        t4 = service.run_criticality_scan("QQQ", "2026-12-18")
        t5 = service.query_point_in_time("MKT:QQQ", "2026-12-18")

        all_envs = [e1, e2, e3, e4, e5, t1, t2, t3, t4, t5]
        for env in all_envs:
            assert env.read_only is True
            assert env.trace_id.startswith("mcp_")
            recomputed = compute_response_sha256(
                data=env.data,
                as_of_timestamp=env.as_of_timestamp,
                snapshot_id=env.snapshot_id,
                data_freshness_warnings=env.data_freshness_warnings,
            )
            assert env.response_hash == recomputed

        # Repeated call produces new trace_id but identical deterministic response_hash
        e1_repeat = service.get_latest_snapshot()
        assert e1_repeat.trace_id != e1.trace_id
        assert e1_repeat.response_hash == e1.response_hash

        # Exactly 11 audit log rows persisted (10 + 1 repeat)
        logs = db.query_mcp_audit_logs(limit=50)
        assert len(logs) == 11
        assert {log.trace_id for log in logs} >= {env.trace_id for env in all_envs}

        # Strict zero-mutation invariant across all 5 business tables
        assert _table_row_counts(db) == counts_before


def test_golden_tool_calculations_and_guards() -> None:
    facts = _make_sample_facts(
        qqq_tag="LIQUIDITY_DRIVEN_MELTUP",
        qqq_pos_ci=0.55,
        qqq_pos_alert=True,
    )
    with MacroFlowDB(":memory:") as db:
        _seed_snapshot_db(db, facts)
        _, service = create_mcp_server(db=db)

        # Golden risk parity deleveraging: -0.35 -> +0.50 => 232.6% -> 153.1%, ~34.2%
        rp_env = service.simulate_deleveraging_shock(
            rho_new=0.50,
            vol_multiplier=1.0,
            equity_vol=0.12,
            bond_vol=0.055,
            rho_old=-0.35,
            target_vol=0.10,
        )
        rp = rp_env.data["risk_parity"]
        assert rp["before"]["gross_leverage"] == pytest.approx(2.326, abs=0.005)
        assert rp["after"]["gross_leverage"] == pytest.approx(1.531, abs=0.005)
        assert rp["forced_deleveraging_pct"] == pytest.approx(34.2, abs=0.2)

        with pytest.raises(ValueError):
            service.simulate_deleveraging_shock(rho_new=1.5)
        with pytest.raises(ValueError):
            service.simulate_deleveraging_shock(rho_new=0.2, vol_multiplier=0.0)

        # Golden vol-scaled position size: 26315.79
        sz_base = service.calculate_position_size(100_000.0, 0.02, 0.076)
        assert sz_base.data["base_notional_usd"] == pytest.approx(26315.79, abs=0.01)

        # HIGH_FRAGILITY_PHASE_TRANSITION -> LONG capped 50%
        sz_fragile = service.calculate_position_size(
            100_000.0, 0.02, 0.076, direction="LONG", cross_validation_tag="HIGH_FRAGILITY_PHASE_TRANSITION"
        )
        assert sz_fragile.data["adjusted_notional_usd"] == pytest.approx(13157.90, abs=0.01)

        # LIQUIDITY_DRIVEN_MELTUP from snapshot asset_key lookup -> SHORT zeroed
        sz_short = service.calculate_position_size(
            100_000.0, 0.02, 0.076, direction="SHORT", asset_key="QQQ"
        )
        assert sz_short.data["adjusted_notional_usd"] == 0.0
        assert sz_short.data["forbid_naked_short"] is True

        # Golden CME/ClarusFT basis: implied_eur_rate ~ 2.2711%, basis = -1.89 bps
        basis_env = service.run_cross_currency_basis(95.74, 97.71, 1.03525, 1.040425, days=91)
        assert basis_env.data["implied_eur_rate"] == pytest.approx(0.022711, abs=1e-4)
        assert basis_env.data["basis_bps"] == pytest.approx(-1.89, abs=0.02)


def test_date_normalization_pit_and_wtregen_warning() -> None:
    assert parse_as_of_date_or_timestamp("2026-12-18") == datetime(
        2026, 12, 18, 23, 59, 59, tzinfo=UTC
    )
    assert parse_as_of_date_or_timestamp("2026-12-18T14:30:00Z") == datetime(
        2026, 12, 18, 14, 30, 0, tzinfo=UTC
    )
    with pytest.raises(ValueError):
        parse_as_of_date_or_timestamp("2026-12-18T14:30:00")  # naive rejected

    with MacroFlowDB(":memory:") as db:
        db.init_schema()
        db.upsert_raw_series(
            [
                RawSeriesRecord(
                    series_id="MKT:QQQ",
                    source="MARKET",
                    observation_date=date(2026, 12, 18),
                    release_timestamp=datetime(2026, 12, 18, 21, 0, tzinfo=UTC),
                    value=500.0,
                ),
                RawSeriesRecord(
                    series_id="MKT:QQQ",
                    source="MARKET",
                    observation_date=date(2026, 12, 19),
                    release_timestamp=datetime(2026, 12, 19, 21, 0, tzinfo=UTC),
                    value=999.0,
                ),
            ]
        )
        _, service = create_mcp_server(db=db)

        # Pure date string includes 21:00Z same-day close, excludes next-day release
        res_date = service.query_point_in_time("MKT:QQQ", "2026-12-18")
        assert res_date.data["total_visible_count"] == 1
        assert res_date.data["latest_observation"]["value"] == 500.0

        # Early ISO timestamp before 21:00Z excludes same-day close
        res_early = service.query_point_in_time("MKT:QQQ", "2026-12-18T12:00:00Z")
        assert res_early.data["total_visible_count"] == 0

        # FRED:WTREGEN emits warning
        res_wt = service.query_point_in_time("FRED:WTREGEN", "2026-12-18")
        assert any(w.code == "FORBIDDEN_NET_LIQ_SERIES" for w in res_wt.data_freshness_warnings)


def test_run_criticality_scan_aliases_no_bootstrap_and_pit_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_bootstrap(*args: object, **kwargs: object) -> None:
        raise AssertionError("run_wild_bootstrap_calibration MUST NEVER be called by MCP!")

    monkeypatch.setattr(bubble_criticality, "run_wild_bootstrap_calibration", _forbid_bootstrap)

    assert resolve_criticality_target("QQQ") == ("MKT:QQQ", "QQQ", False)
    assert resolve_criticality_target("MKT:QQQ") == ("MKT:QQQ", "QQQ", False)
    assert resolve_criticality_target("GOLD") == ("MKT:GLD", "GOLD", False)
    assert resolve_criticality_target("US10Y") == ("FRED:DGS10", "US10Y", False)
    assert resolve_criticality_target("BTC") == ("MKT:BTC", "BTC", False)

    start = date(2025, 1, 1)
    rows: list[RawSeriesRecord] = []
    for i in range(260):
        d = start + timedelta(days=i)
        price = 400.0 * math.exp(0.0005 * i + 0.005 * math.sin(i / 7.0))
        rows.append(
            RawSeriesRecord(
                series_id="MKT:QQQ",
                source="MARKET",
                observation_date=d,
                release_timestamp=datetime(d.year, d.month, d.day, 21, 0, tzinfo=UTC),
                value=price,
            )
        )
    target_date = start + timedelta(days=250)

    with MacroFlowDB(":memory:") as db:
        db.init_schema()
        db.upsert_raw_series(rows)
        db.upsert_bsadf_critical_values(
            [
                BsadfCriticalValueRecord(
                    series_id="MKT:QQQ",
                    as_of_date=start + timedelta(days=200),
                    window_size=200,
                    r0=0.14,
                    bootstrap_replications=999,
                    cv_90=1.7,
                    cv_95=2.1,
                    cv_99=2.8,
                )
            ]
        )
        _, service = create_mcp_server(db=db)
        env_alias = service.run_criticality_scan("QQQ", target_date.isoformat())
        env_canonical = service.run_criticality_scan("MKT:QQQ", target_date.isoformat())
        assert env_alias.data["online_bootstrap_executed"] is False
        assert env_alias.data["persisted"] is False
        assert env_alias.data["signal"]["bsadf_stat"] == env_canonical.data["signal"]["bsadf_stat"]
        assert int(db.conn.execute("SELECT COUNT(*) FROM criticality_signals").fetchone()[0]) == 0

        # Inject extreme future spike after target_date -> output must remain bit-identical
        spike_date = target_date + timedelta(days=1)
        db.upsert_raw_series(
            [
                RawSeriesRecord(
                    series_id="MKT:QQQ",
                    source="MARKET",
                    observation_date=spike_date,
                    release_timestamp=datetime(
                        spike_date.year, spike_date.month, spike_date.day, 21, 0, tzinfo=UTC
                    ),
                    value=10_000.0,
                )
            ]
        )
        env_after = service.run_criticality_scan("QQQ", target_date.isoformat())
        assert np.isclose(
            env_after.data["signal"]["bsadf_stat"],
            env_alias.data["signal"]["bsadf_stat"],
            atol=0.0,
            rtol=0.0,
        )
        assert env_after.data["signal"]["lppls_pos_ci"] == env_alias.data["signal"]["lppls_pos_ci"]


def test_file_db_short_lived_connection_releases_lock(tmp_path: Path) -> None:
    db_file = tmp_path / "mcp_lock_test.duckdb"
    with MacroFlowDB(db_file) as init_db:
        _seed_snapshot_db(init_db, _make_sample_facts())

    _, service = create_mcp_server(db_path=db_file)
    env = service.get_latest_snapshot()
    assert env.read_only is True

    # Immediately reopen from another handle; proves short-lived lock was released
    with MacroFlowDB(db_file) as check_db:
        logs = check_db.query_mcp_audit_logs()
        assert len(logs) == 1
        assert logs[0].trace_id == env.trace_id


def test_windows_stdio_hygiene_zero_stdout_bytes() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import src.mcp_server.server as s; s.create_mcp_server(':memory:')",
        ],
        capture_output=True,
        check=True,
    )
    assert proc.stdout == b"", f"Expected 0 stdout bytes on import/init, got: {proc.stdout!r}"
