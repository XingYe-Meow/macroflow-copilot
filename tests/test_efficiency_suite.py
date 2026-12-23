"""Offline unit tests for RFC-001: efficiency_suite engine, ingestion, tagger, and MCP."""

from __future__ import annotations

import ast
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest

from src.analytics.efficiency_suite import (
    CRYPTO_WINDOW_PROFILES,
    EQUITY_WINDOW_PROFILES,
    EfficiencyWindowConfig,
    MarketEfficiencyMetricRecord,
    OhlcvBar,
    classify_efficiency_regime,
    compute_efficiency_series,
    get_default_window_config,
    load_trade_journal_csv,
    tag_journal_trades,
    validate_efficiency_symbol,
)
from src.config.settings import Settings
from src.ingestion.adapters.market_prices import MarketPricesAdapter
from src.mcp_server.audit_logger import compute_response_sha256
from src.mcp_server.server import create_mcp_server
from src.storage.db import SCHEMA_SQL_PATH, MacroFlowDB

US_ET = ZoneInfo("America/New_York")


def _make_bars_from_closes(
    closes: list[float],
    volumes: list[float],
    *,
    symbol: str = "BTC",
    timeframe: str = "4H",
    shadowless: bool = False,
    start_ts: datetime | None = None,
    step_hours: int = 4,
) -> list[OhlcvBar]:
    base = start_ts or datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    bars: list[OhlcvBar] = []
    for i, (c, v) in enumerate(zip(closes, volumes, strict=True)):
        obs = base + timedelta(hours=step_hours * i)
        rel = obs + timedelta(hours=step_hours)
        prev_c = closes[i - 1] if i > 0 else c
        if shadowless:
            o = prev_c
            h = max(o, c)
            lo = min(o, c)
        else:
            o = prev_c * 0.999 if c >= prev_c else prev_c * 1.001
            h = max(o, c) * 1.005
            lo = min(o, c) * 0.995
        bars.append(
            OhlcvBar(
                symbol=symbol,
                timeframe=timeframe,  # type: ignore[arg-type]
                observation_ts=obs,
                release_timestamp=rel,
                open=o,
                high=h,
                low=lo,
                close=c,
                volume=v,
            )
        )
    return bars


def test_incremental_schema_idempotent_and_pit_query(db: MacroFlowDB) -> None:
    # Calling init_schema repeatedly must stay idempotent and expose all 10 tables.
    db.init_schema()
    tables = set(db.list_tables())
    assert "market_efficiency_metrics" in tables
    assert len(tables) == 10

    db.migrate_efficiency()
    db.migrate_efficiency()
    assert len(db.list_tables()) == 15
    assert db.query_market_efficiency_pit("SPY", "4H", as_of_timestamp=datetime.now(UTC)) == []


def test_monotonic_shadowless_e_path_norm_equals_2_sqrt_n() -> None:
    n = 10
    m = 20
    cfg = EfficiencyWindowConfig(path_window=n, baseline_window=m)
    count = n + m + 5
    up_closes = [100.0 * math.exp(0.01 * i) for i in range(count)]
    dn_closes = [200.0 * math.exp(-0.01 * i) for i in range(count)]
    vols = [1_000_000.0] * count

    up_metrics = compute_efficiency_series(
        _make_bars_from_closes(up_closes, vols, shadowless=True),
        window_config=cfg,
    )
    dn_metrics = compute_efficiency_series(
        _make_bars_from_closes(dn_closes, vols, shadowless=True),
        window_config=cfg,
    )

    expected_norm = 2.0 * math.sqrt(n)
    assert len(up_metrics) == 6
    assert len(dn_metrics) == 6
    for rec in up_metrics:
        assert rec.e_path == pytest.approx(1.0, abs=1e-12)
        assert rec.e_path_norm == pytest.approx(expected_norm, abs=1e-12)
        assert rec.a_time == pytest.approx(1.0, abs=1e-12)
        assert rec.a_vol == pytest.approx(1.0, abs=1e-12)
    for rec in dn_metrics:
        assert rec.e_path == pytest.approx(1.0, abs=1e-12)
        assert rec.e_path_norm == pytest.approx(expected_norm, abs=1e-12)
        assert rec.a_time == pytest.approx(-1.0, abs=1e-12)
        assert rec.a_vol == pytest.approx(-1.0, abs=1e-12)


def test_orthogonality_10x_volume_lowers_e_liq_preserves_e_path_norm() -> None:
    n = 6
    m = 20
    cfg = EfficiencyWindowConfig(path_window=n, baseline_window=m)
    count = n + m + 4

    # Deterministic varied prices & baseline volumes so percentile strictly shifts.
    closes = [100.0 * math.exp(0.004 * i + 0.012 * math.sin(i * 0.8)) for i in range(count)]
    base_vols = [100_000.0 + 15_000.0 * (i % 7) for i in range(count)]
    shocked_vols = list(base_vols)
    # Amplify turnover 10x strictly inside the final path window [count - n, count).
    for i in range(count - n, count):
        shocked_vols[i] = base_vols[i] * 10.0

    base_res = compute_efficiency_series(
        _make_bars_from_closes(closes, base_vols, shadowless=False),
        window_config=cfg,
    )
    shocked_res = compute_efficiency_series(
        _make_bars_from_closes(closes, shocked_vols, shadowless=False),
        window_config=cfg,
    )

    assert shocked_res[-1].e_liq < base_res[-1].e_liq
    assert shocked_res[-1].e_path_norm == pytest.approx(base_res[-1].e_path_norm, abs=0.0, rel=0.0)


def test_a_vol_scale_invariance_at_spy_dollar_volume() -> None:
    """High-turnover ETFs (~$50B/bar like SPY 1D) must never underflow EPS to a_vol=0.0."""
    cfg = EfficiencyWindowConfig(path_window=10, baseline_window=20)
    count = 35
    closes = [600.0 * math.exp(0.003 * i + 0.015 * math.sin(i * 0.7)) for i in range(count)]
    base_vols = [1.0 + 0.2 * (i % 5) for i in range(count)]
    spy_scale_vols = [v * 1e8 for v in base_vols]  # ~$60B/bar dollar turnover

    base_res = compute_efficiency_series(
        _make_bars_from_closes(closes, base_vols, shadowless=False),
        window_config=cfg,
    )
    spy_res = compute_efficiency_series(
        _make_bars_from_closes(closes, spy_scale_vols, shadowless=False),
        window_config=cfg,
    )

    assert abs(spy_res[-1].a_vol) > 1e-4
    for b_rec, s_rec in zip(base_res, spy_res, strict=True):
        assert s_rec.a_vol == pytest.approx(b_rec.a_vol, abs=1e-12)


def test_all_up_all_down_flat_and_zero_volume_guards() -> None:
    cfg = EfficiencyWindowConfig(path_window=5, baseline_window=15)
    count = 25

    flat_bars = _make_bars_from_closes([100.0] * count, [10_000.0] * count, shadowless=True)
    flat_res = compute_efficiency_series(flat_bars, window_config=cfg)
    assert flat_res == []

    zero_vol_closes = [100.0 * math.exp(0.005 * i) for i in range(count)]
    zero_vol_bars = _make_bars_from_closes(zero_vol_closes, [0.0] * count, shadowless=True)
    zv_res = compute_efficiency_series(zero_vol_bars, window_config=cfg)
    assert zv_res == []


def test_four_quadrant_regime_classification_and_profiles() -> None:
    assert classify_efficiency_regime(1.8, 0.75) == "VACUUM_TREND"
    assert classify_efficiency_regime(1.6, 0.25) == "HEAVY_PUSH_EXHAUST"
    assert classify_efficiency_regime(0.6, 0.15) == "WALL_ABSORPTION"
    assert classify_efficiency_regime(0.6, 0.80) == "THIN_CHOP_FILTER"
    assert classify_efficiency_regime(1.2, 0.50) == "TRANSITION"

    assert get_default_window_config("SPY", "1H") == EQUITY_WINDOW_PROFILES["1H"]
    assert get_default_window_config("QQQ", "4H") == EQUITY_WINDOW_PROFILES["4H"]
    assert get_default_window_config("SPY", "1D") == EQUITY_WINDOW_PROFILES["1D"]
    assert get_default_window_config("BTCUSDT", "1H") == CRYPTO_WINDOW_PROFILES["1H"]
    assert get_default_window_config("BTC-USD", "4H") == CRYPTO_WINDOW_PROFILES["4H"]
    assert get_default_window_config("BTC", "1D") == CRYPTO_WINDOW_PROFILES["1D"]


def test_forbidden_index_symbol_spx_rejected() -> None:
    for bad in ("^SPX", "SPX", "^GSPC", "^NDX"):
        with pytest.raises(ValueError, match="SPY|QQQ"):
            validate_efficiency_symbol(bad)

        with pytest.raises(ValueError, match="SPY|QQQ"):
            OhlcvBar(
                symbol=bad,
                timeframe="4H",
                observation_ts=datetime(2026, 12, 10, 14, 30, tzinfo=UTC),
                release_timestamp=datetime(2026, 12, 10, 18, 30, tzinfo=UTC),
                open=5000.0,
                high=5010.0,
                low=4990.0,
                close=5005.0,
                volume=100.0,
            )

    settings = Settings()
    with MarketPricesAdapter(settings) as adapter:
        with pytest.raises(ValueError, match="SPY|QQQ"):
            adapter.fetch_ohlcv_bars(
                "^SPX",
                "4H",
                datetime(2026, 12, 1, 0, 0, tzinfo=UTC),
                datetime(2026, 12, 10, 0, 0, tzinfo=UTC),
            )

    with MacroFlowDB(":memory:") as db:
        db.init_schema()
        _, service = create_mcp_server(db=db)
        with pytest.raises(ValueError, match="SPY|QQQ"):
            service.get_market_efficiency_regime("^SPX", "4H")


def test_yahoo_v8_equity_ohlcv_4h_rth_early_close_unclosed_drop_and_720d_clamp() -> None:
    captured_params: list[dict[str, str]] = []

    def _forbid_yfinance(*args: object, **kwargs: object) -> None:
        raise AssertionError("yfinance MUST NEVER be called by fetch_equity_ohlcv!")

    # Day 1 (historical early-close half-day): 2026-11-27 (Fri after Thanksgiving)
    # 08:30 ET (pre-market, must drop), 09:30/10:30/11:30/12:30 ET (morning only, close 13:00 ET)
    # Day 2 (today): 2026-12-18 (full session bars 09:30..15:30 ET + 16:30 ET post-market drop)
    bars_spec = [
        (datetime(2026, 11, 27, 8, 30, tzinfo=US_ET), 590.0, 591.0, 589.0, 590.5, 1000.0),
        (datetime(2026, 11, 27, 9, 30, tzinfo=US_ET), 591.0, 593.0, 590.0, 592.0, 2000.0),
        (datetime(2026, 11, 27, 10, 30, tzinfo=US_ET), 592.0, 594.0, 591.0, 593.5, 2500.0),
        (datetime(2026, 11, 27, 11, 30, tzinfo=US_ET), 593.5, 595.0, 593.0, 594.0, 1800.0),
        (datetime(2026, 11, 27, 12, 30, tzinfo=US_ET), 594.0, 596.0, 593.5, 595.5, 3000.0),
        (datetime(2026, 12, 18, 9, 30, tzinfo=US_ET), 600.0, 602.0, 599.0, 601.0, 5000.0),
        (datetime(2026, 12, 18, 10, 30, tzinfo=US_ET), 601.0, 603.0, 600.0, 602.5, 4000.0),
        (datetime(2026, 12, 18, 11, 30, tzinfo=US_ET), 602.5, 604.0, 602.0, 603.0, 3500.0),
        (datetime(2026, 12, 18, 12, 30, tzinfo=US_ET), 603.0, 605.0, 602.5, 604.5, 3000.0),
        (datetime(2026, 12, 18, 13, 30, tzinfo=US_ET), 604.5, 606.0, 604.0, 605.0, 4200.0),
        (datetime(2026, 12, 18, 14, 30, tzinfo=US_ET), 605.0, 607.0, 604.5, 606.0, 4800.0),
        (datetime(2026, 12, 18, 15, 30, tzinfo=US_ET), 606.0, 608.0, 605.5, 607.5, 6000.0),
        (datetime(2026, 12, 18, 16, 30, tzinfo=US_ET), 607.5, 609.0, 607.0, 608.0, 1000.0),
    ]
    yahoo_payload = {
        "chart": {
            "result": [
                {
                    "meta": {
                        "symbol": "SPY",
                        "currency": "USD",
                        "exchangeName": "PCX",
                        "dataGranularity": "1h",
                    },
                    "timestamp": [int(b[0].timestamp()) for b in bars_spec],
                    "indicators": {
                        "quote": [
                            {
                                "open": [b[1] for b in bars_spec],
                                "high": [b[2] for b in bars_spec],
                                "low": [b[3] for b in bars_spec],
                                "close": [b[4] for b in bars_spec],
                                "volume": [b[5] for b in bars_spec],
                            }
                        ]
                    },
                }
            ]
        }
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_params.append(dict(request.url.params))
        return httpx.Response(200, json=yahoo_payload)

    settings = Settings()
    client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = MarketPricesAdapter(settings, client=client, yfinance_fetcher=_forbid_yfinance)

    # (a) Intraday cutoff at 11:00 ET on 2026-12-18 + start_ts > 720d old
    cutoff_11 = datetime(2026, 12, 18, 11, 0, tzinfo=US_ET).astimezone(UTC)
    very_old_start = cutoff_11 - timedelta(days=900)
    bars_11 = adapter.fetch_equity_ohlcv(
        "SPY", "4H", very_old_start, cutoff_11 + timedelta(hours=1), now_utc=cutoff_11
    )

    sent_p1 = int(captured_params[-1]["period1"])
    expected_clamped = int((cutoff_11 - timedelta(days=720)).timestamp())
    assert sent_p1 == expected_clamped
    assert bars_11[0].coverage_clamped and bars_11[0].requested_start == very_old_start
    assert bars_11[0].effective_start == cutoff_11 - timedelta(days=720)

    # Early-close half-day emitted with close_ts == 13:00 ET; today's incomplete morning bar dropped!
    assert len(bars_11) == 1
    half_day = bars_11[0]
    assert half_day.close_ts == datetime(2026, 11, 27, 13, 0, tzinfo=US_ET).astimezone(UTC)
    assert half_day.open == pytest.approx(591.0)
    assert half_day.close == pytest.approx(595.5)
    assert half_day.volume == pytest.approx(2000.0 + 2500.0 + 1800.0 + 3000.0)

    # (b) Intraday cutoff at 14:15 ET: morning 4H bar kept (13:30 ET), afternoon 4H bar dropped (16:00 ET).
    cutoff_1415 = datetime(2026, 12, 18, 14, 15, tzinfo=US_ET).astimezone(UTC)
    bars_1415 = adapter.fetch_equity_ohlcv(
        "SPY", "4H", very_old_start, cutoff_1415 + timedelta(hours=4), now_utc=cutoff_1415
    )
    assert len(bars_1415) == 2
    today_morning = bars_1415[1]
    assert today_morning.observation_ts == datetime(2026, 12, 18, 9, 30, tzinfo=US_ET).astimezone(
        UTC
    )
    assert today_morning.close_ts == datetime(2026, 12, 18, 13, 30, tzinfo=US_ET).astimezone(UTC)
    assert today_morning.close == pytest.approx(604.5)
    assert today_morning.volume == pytest.approx(5000.0 + 4000.0 + 3500.0 + 3000.0)
    client.close()


def test_binance_vision_crypto_ohlcv_drops_unclosed_bar() -> None:
    t0 = datetime(2026, 12, 18, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(hours=4)
    cutoff = t1 + timedelta(hours=2)  # Second bar is still in progress!

    payload = [
        [
            int(t0.timestamp() * 1000),
            "90000.0",
            "91000.0",
            "89500.0",
            "90800.0",
            "1200.5",
            int((t0 + timedelta(hours=4)).timestamp() * 1000) - 1,
        ],
        [
            int(t1.timestamp() * 1000),
            "90800.0",
            "92000.0",
            "90500.0",
            "91900.0",
            "800.0",
            int((t1 + timedelta(hours=4)).timestamp() * 1000) - 1,
        ],
    ]

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["symbol"] == "BTCUSDT"
        assert request.url.params["interval"] == "4h"
        return httpx.Response(200, json=payload)

    settings = Settings()
    client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = MarketPricesAdapter(settings, client=client)
    bars = adapter.fetch_crypto_ohlcv("BTCUSDT", "4H", t0, t1 + timedelta(hours=4), now_utc=cutoff)
    client.close()

    assert len(bars) == 1
    assert bars[0].symbol == "BTC"
    assert bars[0].observation_ts == t0
    assert bars[0].close_ts == t1
    assert bars[0].release_timestamp == max(t1, bars[0].acquired_at)
    assert bars[0].environment == "TEST"


def test_journal_tagger_forbids_peeking_unclosed_bar_and_filters_symbol(tmp_path: Path) -> None:
    t0 = datetime(2026, 12, 18, 0, 0, tzinfo=UTC)
    m1 = MarketEfficiencyMetricRecord(
        symbol="BTC",
        timeframe="4H",
        observation_ts=t0,
        release_timestamp=t0 + timedelta(hours=4),  # 04:00Z
        e_path=0.6,
        e_path_norm=1.9,
        e_liq=0.82,
        a_time=0.4,
        a_vol=0.3,
        regime="VACUUM_TREND",
    )
    m2 = MarketEfficiencyMetricRecord(
        symbol="BTC",
        timeframe="4H",
        observation_ts=t0 + timedelta(hours=4),  # 04:00Z
        release_timestamp=t0 + timedelta(hours=8),  # 08:00Z
        e_path=0.1,
        e_path_norm=0.4,
        e_liq=0.88,
        a_time=-0.2,
        a_vol=-0.1,
        regime="THIN_CHOP_FILTER",
    )

    csv_with_symbol = tmp_path / "journal_multi.csv"
    csv_with_symbol.write_text(
        "\n".join(
            [
                "trade_id,symbol,entry_ts,pnl",
                # Before m1 closes (03:30Z) -> UNMATCHED
                "T0,BTCUSDT,2026-12-18T03:30:00Z,50",
                # Exact close of m1 (04:00Z) -> VACUUM_TREND
                "T1,BTCUSDT,2026-12-18T04:00:00Z,200",
                # Mid-bar of m2 (05:30Z) -> MUST match m1 (VACUUM_TREND), NEVER peek m2!
                "T2,BTCUSDT,2026-12-18T05:30:00Z,100",
                # After m2 closes (08:15Z) -> THIN_CHOP_FILTER
                "T3,BTCUSDT,2026-12-18T08:15:00Z,-100",
                # Different symbol -> skipped
                "T4,SPY,2026-12-18T08:15:00Z,999",
            ]
        ),
        encoding="utf-8",
    )

    trades, skipped = load_trade_journal_csv(
        csv_with_symbol, target_symbol="BTCUSDT", currency="USD", fees="NET", single_symbol=True
    )
    assert skipped == 1
    assert len(trades) == 4

    report = tag_journal_trades(
        trades,
        [m1, m2],
        symbol="BTC",
        timeframe="4H",
        skipped_other_symbol_count=skipped,
    )
    by_id = {t.trade_id: t for t in report.tagged_trades}
    assert by_id["T0"].regime == "UNMATCHED"
    assert by_id["T1"].regime == "VACUUM_TREND"
    assert by_id["T2"].regime == "VACUUM_TREND"
    assert by_id["T2"].matched_release_timestamp == m1.release_timestamp
    assert by_id["T2"].staleness_hours == pytest.approx(1.5)
    assert by_id["T3"].regime == "THIN_CHOP_FILTER"

    pivot = {p.regime: p for p in report.regime_pivot}
    vac = pivot["VACUUM_TREND"]
    assert vac.trade_count == 2
    assert vac.win_rate == pytest.approx(1.0)
    assert vac.payoff_ratio is None  # zero losses -> no division by zero
    assert vac.expectancy == pytest.approx(150.0)
    assert vac.total_pnl == pytest.approx(300.0)

    chop = pivot["THIN_CHOP_FILTER"]
    assert chop.trade_count == 1
    assert chop.win_rate == pytest.approx(0.0)
    assert chop.avg_loss == pytest.approx(100.0)
    assert chop.total_pnl == pytest.approx(-100.0)

    # CSV without symbol column attributes all rows to target_symbol
    csv_no_sym = tmp_path / "journal_plain.csv"
    csv_no_sym.write_text(
        "entry_ts,pnl\n2026-12-18T08:15:00Z,120\n2026-12-18T08:30:00Z,-60\n",
        encoding="utf-8",
    )
    plain_trades, plain_skipped = load_trade_journal_csv(
        csv_no_sym, target_symbol="BTCUSDT", currency="USD", fees="NET", single_symbol=True
    )
    assert plain_skipped == 0
    assert all(t.symbol == "BTC" for t in plain_trades)
    plain_report = tag_journal_trades(plain_trades, [m1, m2], symbol="BTC", timeframe="4H")
    assert plain_report.overall_win_rate == pytest.approx(0.5)
    assert plain_report.overall_payoff_ratio == pytest.approx(2.0)
    assert plain_report.overall_expectancy == pytest.approx(30.0)

    # Naive timestamp must be rejected
    csv_naive = tmp_path / "journal_naive.csv"
    csv_naive.write_text("entry_ts,pnl\n2026-12-18T08:15:00,50\n", encoding="utf-8")
    with pytest.raises(ValueError, match="naive"):
        load_trade_journal_csv(
            csv_naive, target_symbol="BTCUSDT", currency="USD", fees="NET", single_symbol=True
        )


def test_mcp_efficiency_tools_audit_zero_mutation_and_path_security(tmp_path: Path) -> None:
    journal_file = tmp_path / "trades.csv"
    journal_file.write_text(
        "trade_id,entry_ts,pnl\nT1,2026-01-06T00:00:00Z,150\nT2,2026-01-06T08:00:00Z,-50\n",
        encoding="utf-8",
    )
    outside_file = tmp_path.parent / "outside_secret.csv"
    secret_env = tmp_path / ".env"
    secret_env.write_text("API_KEY=secret\n", encoding="utf-8")

    with MacroFlowDB(":memory:") as db:
        db.init_schema()
        bars = _make_bars_from_closes(
            [100.0 * math.exp(0.01 * i) for i in range(30)],
            [1_000_000.0] * 30,
            symbol="SPY",
            timeframe="4H",
            shadowless=True,
            start_ts=datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
        )
        cfg = EfficiencyWindowConfig(path_window=5, baseline_window=15)
        db.migrate_efficiency()
        from src.analytics.efficiency_suite.sync import _publish, series_key

        with pytest.raises(ValueError, match="UNVERIFIED"):
            _publish(
                db,
                series_key("SPY", "4H", cfg),
                bars,
                bars[0].observation_ts,
                bars[-1].release_timestamp,
                "mock",
            )
        before_count = db.conn.execute("SELECT COUNT(*) FROM market_efficiency_metrics").fetchone()[
            0
        ]
        assert before_count == 0

        _, service = create_mcp_server(db=db, allowed_csv_roots=[tmp_path])

        env1 = service.get_market_efficiency_regime("SPY", "4H", lookback_bars=5)
        assert env1.read_only is True
        assert env1.data["available"] is False
        assert not env1.data["recent_bars"]
        assert env1.response_hash == compute_response_sha256(
            data=env1.data,
            as_of_timestamp=env1.as_of_timestamp,
            snapshot_id=env1.snapshot_id,
            data_freshness_warnings=env1.data_freshness_warnings,
        )

        env2 = service.audit_trading_journal_by_efficiency(
            str(journal_file), "SPY", "4H", currency="USD", fees="NET", single_symbol=True
        )
        assert env2.read_only is True
        assert env2.data["total_trades"] == 2
        assert env2.data["overall_total_pnl"] == pytest.approx(100.0)
        assert env2.response_hash == compute_response_sha256(
            data=env2.data,
            as_of_timestamp=env2.as_of_timestamp,
            snapshot_id=env2.snapshot_id,
            data_freshness_warnings=env2.data_freshness_warnings,
        )

        # Verify audit log rows and zero business table mutation.
        logs = db.query_mcp_audit_logs(limit=20)
        assert len(logs) == 2
        assert {log.endpoint_name for log in logs} == {
            "get_market_efficiency_regime",
            "audit_trading_journal_by_efficiency",
        }
        assert (
            db.conn.execute("SELECT COUNT(*) FROM market_efficiency_metrics").fetchone()[0]
            == before_count
        )

        # Security checks on csv_path
        with pytest.raises(ValueError, match="\\.\\."):
            service.audit_trading_journal_by_efficiency(f"{tmp_path}/../trades.csv", "SPY", "4H")
        with pytest.raises(ValueError, match="\\.csv"):
            service.audit_trading_journal_by_efficiency(str(secret_env), "SPY", "4H")
        if not outside_file.exists():
            outside_file.write_text("entry_ts,pnl\n2026-01-06T00:00:00Z,10\n", encoding="utf-8")
            created_outside = True
        else:
            created_outside = False
        try:
            with pytest.raises(PermissionError, match="outside allowed"):
                service.audit_trading_journal_by_efficiency(str(outside_file), "SPY", "4H")
        finally:
            if created_outside:
                outside_file.unlink(missing_ok=True)

    # Legacy 6-table DB without market_efficiency_metrics -> graceful degradation, zero DDL!
    with MacroFlowDB(":memory:") as legacy_db:
        legacy_db.conn.execute(SCHEMA_SQL_PATH.read_text(encoding="utf-8"))
        assert "market_efficiency_metrics" not in legacy_db.list_tables()
        _, legacy_svc = create_mcp_server(db=legacy_db, allowed_csv_roots=[tmp_path])
        env_legacy = legacy_svc.get_market_efficiency_regime("SPY", "4H")
        assert env_legacy.data["available"] is False
        assert any(w.code == "NO_EFFICIENCY_METRICS" for w in env_legacy.data_freshness_warnings)
        assert "market_efficiency_metrics" not in legacy_db.list_tables()


def test_zero_ta_ast_audit_on_efficiency_suite() -> None:
    forbidden = {
        "ema",
        "sma",
        "macd",
        "rsi",
        "bollinger",
        "candlestick",
        "candle",
        "kline",
        "klines",
        "vwap",
        "atr",
        "resistance",
        "support",
    }
    targets = sorted(Path("src/analytics/efficiency_suite").glob("*.py")) + [
        Path("src/mcp_server/tools_efficiency.py")
    ]
    assert len(targets) >= 5

    for path in targets:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id.lower() not in forbidden, f"Forbidden TA name {node.id} in {path}"
            elif isinstance(node, ast.FunctionDef):
                for tok in node.name.lower().split("_"):
                    assert tok not in forbidden, f"Forbidden TA function {node.name} in {path}"
            elif isinstance(node, ast.Attribute):
                assert node.attr.lower() not in forbidden, (
                    f"Forbidden TA attribute {node.attr} in {path}"
                )


def test_late_dependency_no_early_label():
    bars = _make_bars_from_closes(
        [100, 101, 102, 103, 104], [10] * 5, symbol="BTC", timeframe="1H", step_hours=1
    )
    late = bars[0].observation_ts + timedelta(hours=9)
    bars[1] = bars[1].model_copy(update={"release_timestamp": late})
    assert (
        compute_efficiency_series(
            bars, window_config=EfficiencyWindowConfig(path_window=2, baseline_window=3)
        )[0].release_timestamp
        == late
    )


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (1.6, 0.8),
        (1.7, 0.65),
        (1.5, 0.1),
        (1.7, 0.30),
        (0.8, 0.1),
        (0.5, 0.20),
        (0.5, 0.70),
        (0.8, 0.9),
    ],
)
def test_strict_thresholds(x, y):
    assert classify_efficiency_regime(x, y) == "TRANSITION"


def test_midrank_direction_and_warmup():
    from src.analytics.efficiency_suite.efficiency_engine import _causal_midrank_percentile as rank

    assert rank([1, 2, 2], 2) == 0.75 and rank([1, 1, 1], 1) == 0.5
    bars = _make_bars_from_closes([100, 101, 102, 103, 104], [1, 1, 1, 10, 100], shadowless=True)
    bars = [b.model_copy(update={"open": b.close + 1, "high": b.close + 1}) for b in bars]
    cfg = EfficiencyWindowConfig(path_window=2, baseline_window=3)

    def run(seq):
        return compute_efficiency_series(seq, window_config=cfg)

    assert not run(bars[:-1])
    assert len(run(bars)) == 1 and run(bars)[0].a_time == 1
    for k in (0, 3):
        assert (
            run(bars)[0].e_liq
            == run(
                [
                    b.model_copy(update={"volume": b.volume * 10}) if i >= k else b
                    for i, b in enumerate(bars)
                ]
            )[0].e_liq
            == 0
        )
    assert not run(
        bars[:2]
        + bars[3:]
        + [bars[-1].model_copy(update={"observation_ts": bars[-1].release_timestamp})]
    )


@pytest.mark.parametrize(
    "bad", ["blank", "decimal", "duplicate", "reverse", "currency", "fees", "mixed", "single"]
)
def test_invalid_journal(tmp_path, bad):
    path = tmp_path / "bad.csv"
    line = "x,BTC,2026-01-02T00:00Z,2026-01-03T00:00Z,5,USD"
    data = "trade_id,symbol,entry_ts,exit_ts,pnl,currency" + chr(10) + line
    if bad == "blank":
        data = data.replace("BTC", "")
    if bad == "decimal":
        data = data.replace(",5,", ',"1,25",')
    if bad == "duplicate":
        data += chr(10) + line
    if bad == "reverse":
        data = data.replace("01-03", "01-01")
    if bad == "mixed":
        data = data.replace("USD", "EUR")
    if bad == "single":
        data = data.replace("symbol,", "").replace("BTC,", "")
    path.write_text(data)
    with pytest.raises(ValueError):
        load_trade_journal_csv(
            path,
            target_symbol="BTC",
            currency=None if bad == "currency" else "USD",
            fees=None if bad == "fees" else "NET",
        )


def test_breakeven_and_late_older_period():
    from src.analytics.efficiency_suite import TradeJournalEntry

    start = datetime(2026, 1, 1, tzinfo=UTC)

    def record(i, release):
        return MarketEfficiencyMetricRecord(
            symbol="BTC",
            timeframe="1H",
            observation_ts=start + timedelta(hours=i),
            release_timestamp=start + timedelta(hours=release),
            e_path=0.1,
            e_path_norm=0.9,
            e_liq=0.5,
            a_time=0,
            a_vol=0,
            regime="TRANSITION",
        )

    trades = [
        TradeJournalEntry(
            instrument="BTCUSDT",
            trade_id=str(i),
            entry_ts=start + timedelta(hours=i, minutes=15),
            pnl=p,
        )
        for i, p in [(3, 0), (747, 20)]
    ]
    report = tag_journal_trades(
        trades, [record(1, 3.1), record(2, 3)], symbol="BTC", timeframe="1H"
    )
    assert report.tagged_trades[0].matched_observation_ts == start + timedelta(hours=2)
    assert report.tagged_trades[1].regime == "UNMATCHED"
    assert report.overall_win_rate == 0.5 and report.matched_summary.breakeven_count == 1
    assert report.matched_summary.payoff_ratio is None


@pytest.mark.parametrize(
    ("target", "kept", "venue", "quote"),
    [("BTCUSDT", "A", "BINANCE", "USDT"), ("BTC-USD", "B", "COINBASE", "USD")],
)
def test_journal_instrument_identity(tmp_path, target, kept, venue, quote):
    csv = tmp_path / "ledger.csv"
    csv.write_text(
        "trade_id,symbol,venue,entry_ts,pnl,pnl_ccy\nA,BTCUSDT,,2026-01-01T00:00Z,100,USD\nB,BTC-USD,,2026-01-01T00:00Z,20,USD\nC,BTC,,2026-01-01T00:00Z,40,USD\nD,BTC,"
        + venue
        + ",2026-01-01T00:00Z,10,USD"
    )
    trades, skip = load_trade_journal_csv(csv, target_symbol=target, currency="USD", fees="NET")
    assert skip == 1 and [t.trade_id for t in trades] == [kept, "C", "D"]
    assert trades[0].canonical_asset == "BTC" and trades[0].pnl_ccy == "USD"
    assert (trades[0].instrument, trades[0].venue, trades[0].quote_ccy) == (target, venue, quote)
    m = MarketEfficiencyMetricRecord(
        symbol="BTC",
        timeframe="1H",
        observation_ts=datetime(2025, 12, 31, 23, tzinfo=UTC),
        release_timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        e_path=0.1,
        e_path_norm=0.9,
        e_liq=0.5,
        a_time=0,
        a_vol=0,
        regime="TRANSITION",
    )
    report = tag_journal_trades(trades, [m], symbol=target, timeframe="1H")
    assert report.matched_trades == 2 and report.tagged_trades[1].reason == "AMBIGUOUS_INSTRUMENT"
    assert report.tagged_trades[0].pnl_ccy == "USD" and report.tagged_trades[0].quote_ccy == quote
