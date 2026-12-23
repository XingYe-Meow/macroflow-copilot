"""Storage layer unit tests: 6-table schema, idempotency, PIT防穿越, alignment, YAML."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import duckdb
import pytest

from src.config.series_registry import load_criticality_profiles
from src.storage.db import MacroFlowDB
from src.storage.models import RawSeriesRecord


def test_schema_creates_all_six_tables(db: MacroFlowDB) -> None:
    tables = set(db.list_tables())
    expected = {
        "raw_series",
        "bsadf_critical_values",
        "criticality_signals",
        "facts_snapshots",
        "macro_theses",
        "mcp_audit_logs",
        "market_efficiency_metrics",
        "crypto_venue_metrics",
        "crypto_etf_daily_flows",
        "us_option_chain_snapshots",
    }
    assert tables == expected


def test_raw_series_upsert_idempotency(db: MacroFlowDB) -> None:
    rel = datetime(2025, 1, 9, 21, 30, tzinfo=UTC)
    rec1 = RawSeriesRecord(
        series_id="FRED:WALCL",
        source="FRED",
        observation_date=date(2025, 1, 8),
        release_timestamp=rel,
        value=6850000.0,
        metadata={"raw_unit": "USD_MILLIONS", "canonical_unit": "USD_MILLIONS"},
    )
    rec2 = RawSeriesRecord(
        series_id="FRED:WALCL",
        source="FRED",
        observation_date=date(2025, 1, 8),
        release_timestamp=rel,
        value=6851234.0,
        metadata={"raw_unit": "USD_MILLIONS", "canonical_unit": "USD_MILLIONS", "rev": 2},
    )
    assert db.upsert_raw_series([rec1, rec1]) == 2
    count = db.conn.execute("SELECT COUNT(*) FROM raw_series").fetchone()[0]
    assert count == 1

    db.upsert_raw_series([rec2])
    count_after = db.conn.execute("SELECT COUNT(*) FROM raw_series").fetchone()[0]
    assert count_after == 1

    rows = db.query_pit("FRED:WALCL", as_of_timestamp=datetime(2025, 1, 10, 0, 0, tzinfo=UTC))
    assert len(rows) == 1
    assert rows[0].value == pytest.approx(6851234.0)
    assert rows[0].metadata["rev"] == 2


def test_point_in_time_query_prevents_lookahead(db: MacroFlowDB) -> None:
    obs = date(2025, 1, 8)
    rel_initial = datetime(2025, 1, 9, 21, 30, tzinfo=UTC)
    rel_revised = datetime(2025, 1, 16, 21, 30, tzinfo=UTC)

    db.upsert_raw_series(
        [
            RawSeriesRecord(
                series_id="FRED:WALCL",
                source="FRED",
                observation_date=obs,
                release_timestamp=rel_initial,
                value=6800000.0,
            ),
            RawSeriesRecord(
                series_id="FRED:WALCL",
                source="FRED",
                observation_date=obs,
                release_timestamp=rel_revised,
                value=6825000.0,
            ),
        ]
    )

    before_initial = db.query_pit("FRED:WALCL", datetime(2025, 1, 9, 21, 29, tzinfo=UTC))
    assert before_initial == []

    between = db.query_pit("FRED:WALCL", datetime(2025, 1, 10, 0, 0, tzinfo=UTC))
    assert len(between) == 1
    assert between[0].value == pytest.approx(6800000.0)
    assert between[0].release_timestamp == rel_initial

    after_revision = db.query_pit("FRED:WALCL", datetime(2025, 1, 20, 0, 0, tzinfo=UTC))
    assert len(after_revision) == 1
    assert after_revision[0].value == pytest.approx(6825000.0)
    assert after_revision[0].release_timestamp == rel_revised


def test_wednesday_net_liquidity_alignment_query(db: MacroFlowDB) -> None:
    wed = date(2025, 1, 8)
    thu = date(2025, 1, 9)
    rel = datetime(2025, 1, 9, 21, 30, tzinfo=UTC)

    db.upsert_raw_series(
        [
            RawSeriesRecord(
                series_id="FRED:WALCL", source="FRED", observation_date=wed, release_timestamp=rel, value=6800000.0
            ),
            RawSeriesRecord(
                series_id="FRED:WDTGAL", source="FRED", observation_date=wed, release_timestamp=rel, value=700000.0
            ),
            RawSeriesRecord(
                series_id="FRED:RRPONTSYD", source="FRED", observation_date=wed, release_timestamp=rel, value=200000.0
            ),
            # Non-Wednesday rows must never pollute aligned output
            RawSeriesRecord(
                series_id="FRED:WALCL", source="FRED", observation_date=thu, release_timestamp=rel, value=9999999.0
            ),
            RawSeriesRecord(
                series_id="FRED:RRPONTSYD", source="FRED", observation_date=thu, release_timestamp=rel, value=150000.0
            ),
            # Forbidden WTREGEN row must be ignored completely
            RawSeriesRecord(
                series_id="FRED:WTREGEN", source="FRED", observation_date=wed, release_timestamp=rel, value=650000.0
            ),
        ]
    )

    aligned = db.query_wednesday_net_liquidity_alignment()
    assert len(aligned) == 1
    row = aligned[0]
    assert row["observation_date"] == wed
    assert row["net_liquidity_usd_m"] == pytest.approx(5900000.0)


def test_parquet_roundtrip_export(db: MacroFlowDB, tmp_path: Path) -> None:
    rec = RawSeriesRecord(
        series_id="NYFED:SOFR",
        source="NYFED",
        observation_date=date(2025, 1, 8),
        release_timestamp=datetime(2025, 1, 9, 13, 0, tzinfo=UTC),
        value=4.31,
        metadata={"raw_unit": "PERCENT", "p99": 4.42},
    )
    db.upsert_raw_series([rec])

    out_file = tmp_path / "archive" / "raw_series.parquet"
    db.export_table_to_parquet("raw_series", out_file)
    assert out_file.exists()

    rows = duckdb.execute(
        f"SELECT series_id, observation_date, value, metadata FROM read_parquet('{out_file.as_posix()}')"
    ).fetchall()
    assert len(rows) == 1
    assert rows[0][0] == "NYFED:SOFR"
    assert rows[0][1] == date(2025, 1, 8)
    assert rows[0][2] == pytest.approx(4.31)
    assert "4.42" in str(rows[0][3])

    with pytest.raises(ValueError):
        db.export_table_to_parquet("raw_series; DROP TABLE raw_series", out_file)


def test_criticality_profiles_yaml_matches_spec() -> None:
    profiles = load_criticality_profiles()
    assert set(profiles.keys()) == {"QQQ", "GOLD", "US10Y", "BTC"}

    qqq = profiles["QQQ"]
    assert qqq.calendar_days_per_year == 252
    assert qqq.lppls.pos_bubble_window == (60, 630)
    assert qqq.lppls.neg_bubble_window == (25, 150)
    assert qqq.lppls.step_dt1 == 5
    assert qqq.lppls.m_range == (0.15, 0.85)
    assert qqq.lppls.omega_range == (6.0, 13.0)
    assert qqq.lppls.min_damping_D == 0.8
    assert qqq.lppls.min_oscillation_O == 2.5
    assert qqq.lppls.max_rel_err == 0.05
    assert (qqq.lppls.ci_warn, qqq.lppls.ci_strong) == (0.35, 0.60)
    assert qqq.bsadf.window_size_T == 756
    assert qqq.bsadf.adf_lag_method == "fixed"
    assert qqq.bsadf.adf_lag_fixed == 1
    assert qqq.bsadf.forbid_aic is True
    assert (qqq.bsadf.bootstrap_B, qqq.bsadf.bootstrap_Sb) == (999, 252)
    assert qqq.bsadf.min_persistence_days == 7

    gold = profiles["GOLD"]
    assert gold.lppls.pos_bubble_window == (90, 750)
    assert gold.lppls.neg_bubble_window == (35, 180)
    assert gold.lppls.m_range == (0.15, 0.80)
    assert gold.lppls.omega_range == (5.0, 12.0)
    assert gold.lppls.max_rel_err == 0.04
    assert (gold.lppls.ci_warn, gold.lppls.ci_strong) == (0.30, 0.55)
    assert gold.bsadf.window_size_T == 1008
    assert gold.bsadf.min_persistence_days == 9

    us10y = profiles["US10Y"]
    assert us10y.preprocessing.lppls_transform == "synthetic_zero_coupon_log_price"
    assert us10y.preprocessing.bsadf_transform == "yield_level"
    assert us10y.lppls.pos_bubble_window == (45, 360)
    assert us10y.lppls.neg_bubble_window == (20, 180)
    assert us10y.lppls.min_damping_D == 1.0
    assert us10y.lppls.min_oscillation_O == 2.0
    assert us10y.lppls.max_rel_err == 0.025
    assert (us10y.lppls.ci_warn, us10y.lppls.ci_strong) == (0.40, 0.65)
    assert us10y.bsadf.min_persistence_days == 5

    btc = profiles["BTC"]
    assert btc.calendar_days_per_year == 365
    assert btc.lppls.pos_bubble_window == (90, 900)
    assert btc.lppls.neg_bubble_window == (30, 240)
    assert btc.lppls.step_dt1 == 7
    assert btc.lppls.m_range == (0.10, 0.85)
    assert btc.lppls.omega_range == (6.0, 11.5)
    assert btc.lppls.min_damping_D == 1.0
    assert btc.lppls.min_oscillation_O == 3.0
    assert btc.lppls.max_rel_err == 0.12
    assert (btc.lppls.ci_warn, btc.lppls.ci_strong) == (0.45, 0.70)
    assert btc.bsadf.window_size_T == 1095
    assert btc.bsadf.r0_floor == 0.082
    assert btc.bsadf.adf_lag_method == "BIC"
    assert btc.bsadf.adf_lag_max == 6
    assert btc.bsadf.forbid_aic is True
    assert (btc.bsadf.bootstrap_B, btc.bsadf.bootstrap_Sb) == (1999, 365)
    assert btc.bsadf.min_persistence_days == 11
    assert btc.bsadf.trigger_quantile == 99
