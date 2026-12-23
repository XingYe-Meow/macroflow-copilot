import asyncio
import subprocess
import sys
from datetime import UTC, datetime, timedelta

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from src.analytics.efficiency_suite import EfficiencyWindowConfig, OhlcvBar, sync
from src.analytics.efficiency_suite.sync import _publish, series_key
from src.mcp_server.server import create_mcp_server
from src.storage.db import SCHEMA_SQL_PATH, MacroFlowDB


def test_missing_file_and_missing_audit(tmp_path):
    path = tmp_path / "absent.duckdb"
    server, _ = create_mcp_server(db_path=path)
    with pytest.raises(ToolError, match="AUDIT_UNAVAILABLE"):
        asyncio.run(server.call_tool("get_market_efficiency_regime", {"symbol": "BTC"}))
    assert not path.exists()
    with MacroFlowDB(path) as db:
        db.conn.execute("create table sentinel(x int)")
    with pytest.raises(ToolError, match="AUDIT_UNAVAILABLE"):
        asyncio.run(server.call_tool("get_market_efficiency_regime", {"symbol": "BTC"}))
    with MacroFlowDB(path) as db:
        assert db.list_tables() == ["sentinel"]


def test_dispatch_errors(tmp_path):
    path = tmp_path / "six.duckdb"
    with MacroFlowDB(path) as db:
        db.conn.execute(SCHEMA_SQL_PATH.read_text(encoding="utf8"))
    server, _ = create_mcp_server(db_path=path, allowed_csv_roots=[tmp_path])
    bad = tmp_path / "private.csv"
    bad.write_text("account,secret")
    get = "get_market_efficiency_regime"
    journal = "audit_trading_journal_by_efficiency"
    asyncio.run(server.call_tool(get, {"symbol": "BTC"}))
    errors = []
    for name, args in [
        (get, {}),
        (get, {"symbol": "BTC", "unexpected": 1}),
        ("simulate_deleveraging_shock", {"rho_new": 2}),
        (get, {"symbol": "^SPX"}),
        (get, {"symbol": "BTC", "lookback_bars": "bad"}),
        (get, {"symbol": "BTC", "as_of_date": "bad"}),
        (journal, {"csv_path": "", "symbol": "BTC"}),
        (journal, {"csv_path": str(bad), "symbol": "BTC", "currency": "USD", "fees": "NET"}),
    ]:
        with pytest.raises(ToolError) as exc:
            asyncio.run(server.call_tool(name, args))
        errors.append(str(exc.value))
    with MacroFlowDB(path) as db:
        logs = db.query_mcp_audit_logs()
        assert len(db.list_tables()) == 6
        assert len({r.trace_id for r in logs}) == len(logs) == 9
        assert sum(r.request_args["status"] == "ERROR" for r in logs) == 8
        assert all(any(r.trace_id in e for r in logs) for e in errors)
        assert "private.csv" not in repr(logs) + repr(errors)


T = datetime(2026, 1, 1, tzinfo=UTC)
H = timedelta(hours=1)


def sample(i):
    return OhlcvBar(
        symbol="BTC",
        timeframe="1H",
        observation_ts=T + i * H,
        close_ts=T + (i + 1) * H,
        release_timestamp=T + (i + 1) * H,
        acquired_at=T + (i + 1) * H,
        source="BINANCE",
        environment="PROD",
        response_digest="a" * 64,
        venue="BINANCE",
        open=100,
        high=500,
        low=90,
        close=101 + i,
        volume=100,
    )


def test_versions_revision_gap_and_replay(db, monkeypatch):
    class Clock:
        time = T + 5 * H

        @classmethod
        def now(cls, tz):
            return cls.time

    monkeypatch.setattr(sync, "datetime", Clock)
    db.migrate_efficiency()
    key = series_key("BTC", "1H", EfficiencyWindowConfig(path_window=2, baseline_window=3))
    bars = list(map(sample, range(5)))

    def read(t):
        return db.query_market_efficiency_pit("BTC", "1H", as_of_timestamp=t, key=key)

    def publish(run):
        return _publish(db, key, bars, T, T + 5 * H, run, commit_lease=timedelta(0))

    assert publish("first") == 1
    assert publish("first") == publish("duplicate") == 0
    assert not read(Clock.time - timedelta(microseconds=1))
    original = read(T + 6 * H)
    assert len(original) == 1
    assert not db.query_market_efficiency_pit("BTC", "1H", as_of_timestamp=T + 6 * H)
    assert not db.query_market_efficiency_pit("BTC-USD", "1H", as_of_timestamp=T + 6 * H)
    Clock.time = T + 9 * H
    bars[-1] = bars[-1].model_copy(update={"close": 110, "acquired_at": Clock.time})
    assert publish("second") == 1
    assert original == read(T + 6 * H)
    assert read(Clock.time)[0].e_path != original[0].e_path
    assert db.efficiency_at_entries(key, [(T + 4 * H, T + 6 * H)])[T + 6 * H][0] == original[0]
    Clock.time += H
    bars[1] = bars[1].model_copy(update={"volume": 0, "acquired_at": Clock.time})
    assert publish("invalid") == 0 and not read(Clock.time)
    assert original == read(T + 6 * H)
    with pytest.raises(ValueError):
        publish("first")


def test_audit_failure(db, monkeypatch):
    mcp, _ = create_mcp_server(db=db)

    def fail(record):
        raise OSError("sensitive")

    monkeypatch.setattr(db, "insert_mcp_audit_log", fail)
    with pytest.raises(ToolError, match="AUDIT_UNAVAILABLE"):
        asyncio.run(mcp.call_tool("get_market_efficiency_regime", {"symbol": "BTC"}))
    assert not db.query_mcp_audit_logs()


@pytest.mark.parametrize("initial", [0, 6, 7])
def test_migrate_twice_rollback(tmp_path, initial, monkeypatch):
    from pathlib import Path

    path = tmp_path / "migration.duckdb"
    with MacroFlowDB(path) as db:
        if initial == 6:
            db.conn.execute(SCHEMA_SQL_PATH.read_text(encoding="utf8"))
        if initial == 7:
            db.init_schema()
            # Preserve the pre-RFC-002 seven-table upgrade fixture.
            db.conn.execute("DROP TABLE crypto_venue_metrics; DROP TABLE crypto_etf_daily_flows; DROP TABLE us_option_chain_snapshots")
            db.conn.execute(
                "insert into market_efficiency_metrics values ('BTC','1H',?,?,0,0,0,0,0,'TRANSITION')",
                [T, T + H],
            )
        tables = db.list_tables()

        def content():
            return [db.conn.execute(f"select * from {t}").fetchall() for t in tables]

        original = content()
        read = Path.read_text
        with monkeypatch.context() as patch:
            patch.setattr(
                Path,
                "read_text",
                lambda self, **kw: read(self, **kw) + "; SELECT * FROM missing_relation;",
            )
            with pytest.raises(Exception, match="missing_relation"):
                db.migrate_efficiency()
        assert db.list_tables() == tables
        db.migrate_efficiency()
        db.migrate_efficiency()
        assert len(db.list_tables()) == initial + 5 and content() == original
        assert not db.query_market_efficiency_pit("BTC", "1H", as_of_timestamp=T + H)


def test_fixed_hash_limit_and_journal(db, monkeypatch, tmp_path):
    from src.mcp_server import tools_efficiency

    class Clock:
        time = T + 270 * H

        @classmethod
        def now(cls, tz):
            return cls.time

    monkeypatch.setattr(sync, "datetime", Clock)
    monkeypatch.setattr(tools_efficiency, "datetime", Clock)
    db.migrate_efficiency()
    key = series_key("BTC", "1H")
    bars = [sample(i) for i in range(270)]
    assert _publish(db, key, bars, T, Clock.time, "base", commit_lease=timedelta(0)) == 7
    _, svc = create_mcp_server(db=db, allowed_csv_roots=[tmp_path])
    cutoff = Clock.time.isoformat()

    def lookup():
        return svc.get_market_efficiency_regime("BTC", "1H", cutoff, 5)

    first = lookup()
    assert first.data["available"] and first.snapshot_id is None
    assert len(first.data["recent_bars"]) == 5 and first.data["total_visible_bars"] == 7
    Clock.time += H
    assert not svc.get_market_efficiency_regime("BTC", "1H").data["available"]
    journal = tmp_path / "trades.csv"
    journal.write_text(f"entry_ts,pnl{chr(10)}{cutoff},120{chr(10)}{Clock.time.isoformat()},-60")

    def audit():
        return svc.audit_trading_journal_by_efficiency(
            str(journal), "BTCUSDT", "1H", "USD", "NET", True
        ).data

    report = audit()
    assert report["matched_trades"] == report["unmatched_trades"] == 1 and report["coverage"] == 0.5
    assert report["overall_expectancy"] == 30
    assert all(g["win_rate"] is None for g in report["regime_pivot"] if not g["trade_count"])
    bars[-1] = bars[-1].model_copy(update={"volume": 0, "acquired_at": Clock.time})
    _publish(db, key, bars, T, T + 270 * H, "correction", commit_lease=timedelta(0))
    assert audit()["tagged_trades"] == report["tagged_trades"]
    db.conn.execute(
        "insert into efficiency_results select run_id, timestamp '2099-01-01',timestamp '2099-01-02',revision,dependency_digest,quality,payload from efficiency_results where quality='OK' limit 1"
    )
    monkeypatch.setattr(svc, "_load_latest_snapshot", lambda db: pytest.fail("unrelated snapshot"))
    db.conn.execute(
        "insert into facts_snapshots values ('future',timestamp '2099-01-02','CALM','{}','GREEN','{}')"
    )
    again = lookup()
    assert (
        again.data == first.data
        and again.response_hash == first.response_hash
        and again.trace_id != first.trace_id
    )
    assert svc.get_market_efficiency_regime("BTC", "1H").data["total_visible_bars"] == 6


def test_source_and_environment_partitions(db):
    db.migrate_efficiency()
    cfg = EfficiencyWindowConfig(path_window=2, baseline_window=3)
    a, b = series_key("BTC", "1H", cfg), series_key("BTC-USD", "1H", cfg)
    bars = [sample(i) for i in range(7)]
    for label in ("MOCK", "TEST", "UNKNOWN"):
        with pytest.raises(ValueError, match="UNVERIFIED"):
            _publish(
                db,
                a,
                [x.model_copy(update={"environment": label}) for x in bars],
                T,
                T + 7 * H,
                label,
            )
    assert _publish(db, a, bars, T, T + 7 * H, "primary") == 3
    backup = [
        x.model_copy(update={"source": "COINBASE", "venue": "COINBASE", "close": 130}) for x in bars
    ]
    assert _publish(db, b, backup, T, T + 7 * H, "backup") == 3
    for status, environment in [("FAILED", "PROD"), ("COMPLETE", "MOCK")]:
        run = status + environment
        db.conn.execute(
            "insert into efficiency_runs select ?,series_key,?,?,requested_start,effective_start,effective_end,coverage_clamped,acquired_at,input_digest,detail from efficiency_runs where run_id='primary'",
            [run, status, environment],
        )
        db.conn.execute(
            "insert into efficiency_results select ?,observation_ts,available_at,revision+1,dependency_digest,'GAP',null from efficiency_results where run_id='primary'",
            [run],
        )
    now = datetime.now(UTC)
    main, total = db.efficiency_slice(a, now, 2)
    assert len(main) == 2 and total == 3 and main[0].observation_ts < main[1].observation_ts
    assert (
        main[-1].release_timestamp
        == db.conn.execute(
            "select published_at from efficiency_run_publications where run_id='primary'"
        ).fetchone()[0]
    )
    assert main[-1].e_path > 0 and db.efficiency_slice(b, now, 1)[0][0].e_path == 0
    assert not db.efficiency_slice(series_key("BTC", "1H"), now, 1)[0]


def test_sync_failure_isolated(tmp_path, monkeypatch):
    def failed(*args, **kwargs):
        raise ValueError("SOURCE_EMPTY")

    monkeypatch.setattr(sync.MarketPricesAdapter, "fetch_ohlcv_bars", failed)
    path = tmp_path / "offline.duckdb"
    report = sync.sync_efficiency_metrics(symbols=["BTC"], timeframes=["1H", "4H"], db_path=path)
    assert report["counts"]["FAILED"] == 2
    with MacroFlowDB(path) as db:
        assert db.conn.execute(
            "select count(*) from efficiency_runs where status='FAILED'"
        ).fetchone() == (2,)
        assert db.conn.execute("select count(*) from efficiency_results").fetchone() == (0,)


@pytest.mark.parametrize(
    "mode", ["ok", "rollback", "late", "insert_error", "status_update_late", "commit_error"]
)
def test_commit_wait(db, mode):
    db.migrate_efficiency()
    con = db.conn
    key = series_key("BTC", "1H", EfficiencyWindowConfig(path_window=2, baseline_window=3))

    class Clock:
        time = T + 6 * H

        def now(self):
            return self.time

        def sleep(self, seconds):
            self.time += timedelta(seconds=seconds)

    clock = Clock()

    class Proxy:
        n = 0

        def __getattr__(self, name):
            return getattr(con, name)

        def execute(self, sql, *args):
            if sql.strip().startswith("INSERT INTO efficiency_run_publications"):
                if mode == "insert_error":
                    raise ValueError("PUBLISH_INSERT")
                if mode == "rollback":
                    clock.time += H
            if sql == "COMMIT" and self.n == 1 and mode == "commit_error":
                raise RuntimeError("FAIL_COMMIT")
            result = con.execute(sql, *args)
            if (
                sql.strip().startswith("UPDATE efficiency_runs SET status='PUBLISHED'")
                and mode == "status_update_late"
            ):
                clock.time += H
            if sql == "COMMIT":
                self.n += 1
                if self.n == 1:
                    clock.time += H
                    assert not con.execute("select * from efficiency_run_publications").fetchall()
                    assert not db.efficiency_slice(key, T + 10 * H, 1)[0]
                elif mode == "late":
                    clock.time += H
            return result

    db.conn = Proxy()

    def send():
        return _publish(
            db,
            key,
            [sample(i) for i in range(5)],
            T,
            T + 5 * H,
            "lease",
            now_utc=clock.now,
            sleep=clock.sleep,
            commit_lease=timedelta(milliseconds=50),
        )

    if mode != "ok":
        with pytest.raises((TimeoutError, ValueError, RuntimeError)):
            send()
        assert not db.efficiency_slice(key, T + 20 * H, 1)[0]
        assert not db.efficiency_at_entries(key, [(T + 4 * H, T + 20 * H)])
        assert con.execute("select count(*) from efficiency_run_publications").fetchone()[0] == int(
            mode == "late"
        )
        return
    assert send() == 1
    committed, started, deadline, digest = con.execute(
        "select data_committed_at,publish_started_at,published_at,manifest_sha256 from efficiency_run_publications"
    ).fetchone()
    assert committed == started == T + 7 * H and len(digest) == 64
    assert deadline == clock.time == started + timedelta(milliseconds=50)
    before = deadline - timedelta(microseconds=1)
    assert not db.efficiency_slice(key, before, 1)[0]
    assert db.efficiency_slice(key, deadline, 1)[0][0].release_timestamp == deadline
    entries = db.efficiency_at_entries(key, [(T + 4 * H, before), (T + 4 * H, deadline)])
    assert before not in entries and entries[deadline][0].release_timestamp == deadline


def test_clamped_history_unchanged(db):
    from src.analytics.efficiency_suite.market_data import grid

    db.migrate_efficiency()
    key = series_key("SPY", "1H", EfficiencyWindowConfig(path_window=2, baseline_window=3))
    end = T
    start = end - 900 * 24 * H
    effective = end - 720 * 24 * H

    def make(lo, hi):
        return [
            sample(0).model_copy(
                update=dict(
                    symbol="SPY",
                    venue="PCX",
                    source="YAHOO",
                    observation_ts=t,
                    close_ts=stop,
                    acquired_at=end,
                    release_timestamp=end,
                    requested_start=lo,
                    effective_start=lo,
                    effective_end=hi,
                )
            )
            for t, stop in grid("SPY", "1H", lo, hi).items()
        ]

    old = make(start, effective)
    assert _publish(db, key, old, start, effective, "old") == len(old) - 4

    def history():
        return [
            db.conn.execute(
                f"select * from {table} where observation_ts<? order by observation_ts", [effective]
            ).fetchall()
            for table in ("efficiency_inputs", "efficiency_results")
        ] + [db.efficiency_slice(key, datetime.now(UTC), None, end=effective)]

    original = history()
    rows = [
        b.model_copy(update=dict(requested_start=start, coverage_clamped=True))
        for b in make(effective, end)
    ]
    _publish(db, key, rows, start, end, "clamped")
    assert history() == original
    assert db.conn.execute(
        "select requested_start,effective_start,coverage_clamped from efficiency_runs where run_id='clamped'"
    ).fetchone() == (start, effective, True)


@pytest.mark.parametrize("change", ["type", "pk", "fk"])
def test_contract_preflight(db, change):
    from pathlib import Path

    sql = Path("src/storage/schema_efficiency_versions.sql").read_text(encoding="utf8")
    bad = {
        "type": ("manifest_sha256 VARCHAR", "manifest_sha256 INTEGER"),
        "pk": ("PRIMARY KEY(run_id,observation_ts)", "UNIQUE(run_id,observation_ts)"),
        "fk": ("REFERENCES efficiency_runs(run_id)", ""),
    }[change]
    db.conn.execute(sql.replace(*bad))
    with pytest.raises(ValueError, match="SCHEMA_MISMATCH"):
        db.migrate_efficiency()


def test_report_failure_after_publish(tmp_path, monkeypatch):
    path = tmp_path / "post.duckdb"
    monkeypatch.setattr(
        sync.MarketPricesAdapter,
        "fetch_ohlcv_bars",
        lambda *args, **kwargs: [sample(i) for i in range(24)],
    )

    def fail(*args):
        raise RuntimeError("STATS")

    monkeypatch.setattr(MacroFlowDB, "efficiency_at_entries", fail)
    report = sync.sync_efficiency_metrics(
        symbols=["BTC"],
        timeframes=["1H"],
        now_utc=T + 24 * H,
        lookback_days_override=1,
        db_path=path,
    )
    assert report["counts"]["FAILED"] == 0 and report["results"][0]["status"] == "REPORT_FAILED"
    with MacroFlowDB(path) as check:
        assert check.conn.execute("select status from efficiency_runs").fetchall() == [
            ("PUBLISHED",)
        ]


def test_read_snapshot_survives_concurrent_commit(tmp_path, monkeypatch):
    path = tmp_path / "snapshot.duckdb"
    with MacroFlowDB(path) as reader, MacroFlowDB(path) as writer:
        reader.init_schema()
        reader.migrate_efficiency()
        key = series_key("BTC", "1H")
        _, svc = create_mcp_server(db=reader)
        original = reader.efficiency_slice
        at = T + 270 * H

        def interleave(*args):
            result = original(*args)
            _publish(
                writer,
                key,
                [sample(i) for i in range(270)],
                T,
                at,
                "interleaved",
                now_utc=lambda: at,
                commit_lease=timedelta(0),
            )
            return result

        with monkeypatch.context() as patch:
            patch.setattr(reader, "efficiency_slice", interleave)
            data = svc.get_market_efficiency_regime("BTC", "1H", at.isoformat()).data
            assert not data["available"] and data["total_visible_bars"] == 0
        after = svc.get_market_efficiency_regime("BTC", "1H", at.isoformat()).data
        assert after["available"] and after["total_visible_bars"] == 7


def test_no_inferred_gap_when_coverage_missing(db):
    db.migrate_efficiency()
    with pytest.raises(ValueError, match="UNPROVEN_COVERAGE"):
        _publish(db, series_key("BTC", "1H"), [sample(1)], T, T + 5 * H, "missing")
    assert not db.conn.execute("select * from efficiency_runs").fetchall()


class _LeaseClock:
    time = T + 6 * H

    def now(self):
        return self.time

    def sleep(self, seconds):
        self.time += timedelta(seconds=seconds)


class _TxFault:
    """Delegate to a file-backed temporary database, fault only the second transaction."""

    def __init__(self, conn, clock, mode):
        self.conn = conn
        self.clock = clock
        self.mode = mode
        self.commits = 0
        self.trace = []

    def __getattr__(self, name):
        return getattr(self.conn, name)

    def execute(self, sql, *args):
        statement = " ".join(sql.split())
        self.trace.append(statement)
        if (
            statement.startswith("INSERT INTO efficiency_run_revocations")
            and self.mode == "revoke_error"
        ):
            raise OSError("INJECTED_REVOCATION_FAILURE")
        final = statement == "COMMIT" and self.commits == 1
        if final and self.mode == "disconnect":
            self.conn.close()
            raise ConnectionError("BEFORE_PERSIST")
        result = self.conn.execute(sql, *args)
        if (
            statement.startswith("UPDATE efficiency_runs SET status='PUBLISHED'")
            and self.mode == "pre_timeout"
        ):
            self.clock.time += H
        if statement == "COMMIT":
            self.commits += 1
            if final and self.mode in {"late", "revoke_error"}:
                self.clock.time += timedelta(seconds=1, microseconds=1)
            if final and self.mode == "exact":
                self.clock.time += timedelta(seconds=1)
            if final and self.mode == "lost_response":
                self.conn.close()
                raise ConnectionError("AFTER_PERSIST")
        return result


def _lease_key():
    return series_key("BTC", "1H", EfficiencyWindowConfig(path_window=2, baseline_window=3))


def _send_fault(db, mode):
    clock = _LeaseClock()
    db.conn = _TxFault(db.conn, clock, mode)
    count = _publish(
        db,
        _lease_key(),
        [sample(i) for i in range(5)],
        T,
        T + 5 * H,
        "candidate",
        now_utc=clock.now,
        sleep=clock.sleep,
    )
    return count, clock.time


def _assert_invisible(db):
    key = _lease_key()
    for cutoff in (T + 6 * H + timedelta(seconds=1), T + 8 * H, datetime.now(UTC)):
        assert db.efficiency_slice(key, cutoff, 1) == ([], 0)
        assert db.efficiency_at_entries(key, [(T + 4 * H, cutoff)]) == {}


def _assert_invisible_after_process_restart(path):
    # A new interpreter cannot inherit publication_guard or the in-process denylist.
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import sys
from datetime import UTC, datetime, timedelta
from src.analytics.efficiency_suite.schemas import EfficiencyWindowConfig,series_key
from src.storage.db import MacroFlowDB
key=series_key("BTC","1H",EfficiencyWindowConfig(path_window=2,baseline_window=3))
start=datetime(2026,1,1,tzinfo=UTC)
with MacroFlowDB(sys.argv[1],existing_only=True) as store:
    for cutoff in (start+timedelta(hours=6,seconds=1),datetime.now(UTC)):
        assert store.efficiency_slice(key,cutoff,1)==([],0)
        assert not store.efficiency_at_entries(key,[(start+timedelta(hours=4),cutoff)])
""",
            str(path),
        ],
        check=True,
        timeout=60,
    )


@pytest.mark.parametrize(
    ("mode", "error"),
    [("pre_timeout", TimeoutError), ("disconnect", ConnectionError)],
    ids=["pre_commit_timeout_rollback", "commit_disconnect_before_persist"],
)
def test_uncommitted_publication_restart(tmp_path, mode, error):
    path = tmp_path / "uncommitted.duckdb"
    with MacroFlowDB(path) as db:
        db.migrate_efficiency()
        with pytest.raises(error):
            _send_fault(db, mode)
    _assert_invisible_after_process_restart(path)
    with MacroFlowDB(path, existing_only=True) as reopened:
        assert reopened.conn.execute("SELECT status FROM efficiency_runs").fetchall() == [
            ("STAGED",)
        ]
        for table in ("efficiency_run_publications", "efficiency_run_revocations"):
            assert reopened.conn.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
        _assert_invisible(reopened)


def test_final_commit_exceeds_lease_revoked(tmp_path):
    path = tmp_path / "late.duckdb"
    with MacroFlowDB(path) as db:
        db.migrate_efficiency()
        with pytest.raises(TimeoutError, match="^PUBLICATION_LEASE_EXCEEDED$"):
            _send_fault(db, "late")
        _assert_invisible(db)
    _assert_invisible_after_process_restart(path)
    with MacroFlowDB(path, existing_only=True) as reopened:
        row = reopened.conn.execute("""
            SELECT r.status,x.reason,x.detected_at>p.published_at
            FROM efficiency_runs r JOIN efficiency_run_publications p USING(run_id)
            JOIN efficiency_run_revocations x USING(run_id)
        """).fetchone()
        assert row == ("PUBLISHED", "PUBLICATION_LEASE_EXCEEDED", True)
        _assert_invisible(reopened)
        bars = [sample(i) for i in range(5)]
        with pytest.raises(ValueError, match="REVOKED"):
            _publish(reopened, _lease_key(), bars, T, T + 5 * H, "candidate")
        # A fresh run cannot reuse the quarantined versions as an unchanged baseline.
        assert _publish(reopened, _lease_key(), bars, T, T + 5 * H, "fresh") == 1


def test_final_commit_exceeds_lease_revocation_failure(tmp_path):
    path = tmp_path / "revocation_failure.duckdb"
    with MacroFlowDB(path) as db:
        db.migrate_efficiency()
        with pytest.raises(sync.PublicationQuarantineError, match="candidate") as error:
            _send_fault(db, "revoke_error")
        assert isinstance(error.value.__cause__, OSError)
        assert db.conn.execute("select count(*) from efficiency_run_revocations").fetchone() == (0,)
    with MacroFlowDB(path, existing_only=True) as other:
        with pytest.raises(sync.PublicationQuarantineError):
            other.efficiency_slice(_lease_key(), T + 8 * H, 1)


@pytest.mark.parametrize("mode", ["ok", "exact"])
def test_publication_boundary_after_reopen(tmp_path, mode):
    path = tmp_path / "boundary.duckdb"
    with MacroFlowDB(path) as db:
        db.migrate_efficiency()
        count, ready = _send_fault(db, mode)
        if mode == "exact":
            assert db.conn.clock.time == T + 6 * H + timedelta(seconds=1)
        assert count == 1 and ready == T + 6 * H + timedelta(seconds=1)
        trace = db.conn.trace
        assert db.conn.commits == 2 and trace[-1] == "COMMIT"
        assert sum(q.startswith("UPDATE") for q in trace) == 1
        assert (
            trace.index("COMMIT")
            < next(i for i, q in enumerate(trace) if q.startswith("UPDATE efficiency_runs"))
            < len(trace) - 1
        )
    with MacroFlowDB(path, existing_only=True) as check:
        key = _lease_key()
        before = ready - timedelta(microseconds=1)
        assert check.efficiency_slice(key, before, 1) == ([], 0)
        assert check.efficiency_slice(key, ready, 1)[0][0].release_timestamp == ready
        entries = check.efficiency_at_entries(key, [(T + 4 * H, before), (T + 4 * H, ready)])
        assert list(entries) == [ready] and entries[ready][0].release_timestamp == ready


def test_commit_response_lost_after_persist(tmp_path):
    path = tmp_path / "lost_response.duckdb"
    with MacroFlowDB(path) as db:
        db.migrate_efficiency()
        with pytest.raises(ConnectionError, match="AFTER_PERSIST"):
            _send_fault(db, "lost_response")
    with MacroFlowDB(path, existing_only=True) as check:
        assert check.conn.execute("SELECT count(*) FROM efficiency_run_revocations").fetchone() == (
            1,
        )
        _assert_invisible(check)


def test_quarantine_error_escapes_sync(tmp_path, monkeypatch):
    def quarantine(*args, **kwargs):
        raise sync.PublicationQuarantineError("critical-run")

    monkeypatch.setattr(sync, "_publish", quarantine)
    monkeypatch.setattr(sync.MarketPricesAdapter, "fetch_ohlcv_bars", lambda *a, **kw: [sample(0)])
    with pytest.raises(sync.PublicationQuarantineError, match="critical-run"):
        sync.sync_efficiency_metrics(
            symbols=["BTC"], timeframes=["1H"], now_utc=T + H, db_path=tmp_path / "cli.duckdb"
        )
