"""Offline contracts for the US flow module."""

from __future__ import annotations

import ast
import asyncio
import math
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError
from scipy.stats import norm

from src.mcp_server.server import create_mcp_server
from src.storage.db import MacroFlowDB
from src.storage.models import RawSeriesRecord

DAY = date(2026, 11, 27)
T = datetime(2026, 11, 27, 18, 30, tzinfo=UTC)
H = timedelta(hours=1)
TABLE = "us_option_chain_snapshots"
SNAP = "get_us_mechanical_snapshot"
CAL = "get_vol_control_rolloff_calendar"


def chain(**kwargs):
    from src.storage.us_mechanical_models import OptionChainSnapshot

    return OptionChainSnapshot.model_validate(
        dict(
            symbol="SPX",
            observation_ts=T - H / 4,
            release_timestamp=T,
            provider="CBOE",
            spot_price=100,
            contracts=[contract()],
        )
        | kwargs
    )


def contract(**kwargs):
    return (
        dict(
            root="SPXW",
            expiry=DAY + timedelta(days=30),
            strike=100,
            kind="C",
            oi=1000,
            iv=0.20,
            delta=0.5,
            multiplier=100,
        )
        | kwargs
    )


def row(sid, value=100, ts=T, day=DAY, **metadata):
    return RawSeriesRecord(
        series_id=sid,
        source="CFTC"
        if sid.startswith("CFTC")
        else "NYFED"
        if sid.startswith("NYFED")
        else "MARKET",
        observation_date=day,
        release_timestamp=ts,
        value=value,
        metadata=metadata,
    )


def history(n=201):
    from src.analytics.us_mechanical.market_data import close_time, sessions

    return [
        row("US:SPX_CLOSE", 100 + i % 7, close_time(d), d) for i, d in enumerate(sessions(DAY, n))
    ]


@pytest.mark.parametrize("stage", [2, 3])
def test_isolated_migration(stage):
    with MacroFlowDB() as db:
        migrate = db.migrate_crypto_mechanical if stage == 2 else db.migrate_us_mechanical
        migrate()
        migrate()
        assert set(db.list_tables()) == (
            {"crypto_venue_metrics", "crypto_etf_daily_flows"} if stage == 2 else {TABLE}
        )


def test_migration_mismatch_and_copy():
    with MacroFlowDB() as db:
        db.conn.execute(f"create table {TABLE}(a int)")
        with pytest.raises(ValueError, match="SCHEMA_MISMATCH"):
            db.migrate_us_mechanical()
        assert db.list_tables() == [TABLE]
    sql = Path("src/storage/schema_mechanical_flows.sql").read_text("utf8")
    assert (
        sql.split("-- BEGIN RFC-003")[1].split("-- END RFC-003")[0].strip()
        == Path("docs/migrations/004_us_mechanical.sql").read_text("utf8").strip()
    )


@pytest.mark.parametrize("kind", ["chain", "price"])
def test_versions(db, kind):
    if kind == "chain":
        put = db.upsert_us_option_chain_snapshots

        def make(x, t):
            return chain(spot_price=x, release_timestamp=t)

        def get(t):
            return db.query_us_option_chain_pit("SPX", t).spot_price
    else:
        put = db.upsert_us_daily_series

        def make(x, t):
            return row("US:SPX_CLOSE", x, t)

        def get(t):
            return db.query_pit("US:SPX_CLOSE", t)[0].value

    assert put([make(100, T), make(100, T), make(100, T + H)]) == 1
    assert put([make(101, T + H)]) == 1
    with pytest.raises(ValueError, match="VERSION_CONFLICT"):
        put([make(99, T)])
    assert (get(T), get(T + H)) == (100, 101)


@pytest.mark.parametrize(
    "change", [{"root": "SPY"}, {"multiplier": 10}, {"strike": 0}, {"oi": -1}, {"iv": float("inf")}]
)
def test_reject_bad_contract(change):
    with pytest.raises(ValueError):
        chain(contracts=[contract(**change)])


def test_bad_snapshot():
    with pytest.raises(ValueError):
        chain(contracts=[contract(), contract()])
    with pytest.raises(ValueError):
        chain(release_timestamp=T - H)
    with pytest.raises(ValueError):
        chain(observation_ts=T.replace(tzinfo=None))


def test_calendar():
    from src.analytics.us_mechanical.market_data import close_time, due, next_days

    assert close_time(DAY) == T - H / 2
    assert due(T - H) == date(2026, 11, 25)
    assert due(T) == DAY
    assert next_days(DAY, 1) == [date(2026, 11, 30)]
    assert close_time(date(2026, 7, 6)).hour == 20
    assert close_time(date(2026, 12, 1)).hour == 21


def test_yahoo_raw():
    from src.analytics.us_mechanical.market_data import parse_chart

    data = {
        "chart": {
            "result": [
                {
                    "meta": {"symbol": "SPY"},
                    "timestamp": [int((T - 3 * H).timestamp())],
                    "indicators": {"quote": [{"close": [100]}], "adjclose": [{"adjclose": [90]}]},
                }
            ]
        }
    }
    assert not parse_chart("SPY", data, T - H)
    (r,) = parse_chart("SPY", data, T)
    assert r.value == 100 and r.release_timestamp == T and r.series_id == "US:SPY_CLOSE"
    with pytest.raises(ValueError):
        parse_chart("SPX", data, T)


def test_gamma():
    from src.analytics.us_mechanical.gex_engine import exposure, gamma

    t = 30 / 365
    expected = norm.pdf((math.log(102 / 100) + (0.04 + 0.2**2 / 2) * t) / (0.2 * math.sqrt(t))) / (
        102 * 0.2 * math.sqrt(t)
    )
    assert abs(gamma(102, 100, 0.2, t, 0.04) - expected) < 1e-8
    assert exposure(1000, 0.02, 100, 100) == 200000
    with pytest.raises(ValueError):
        gamma(100, 100, 0.2, 0, 0.04)


def test_unsigned():
    from src.analytics.us_mechanical.gex_engine import gex

    c = chain(contracts=[contract(), contract(kind="P", delta=-0.5)])
    r = gex(c, 0)
    assert r.gross_gex_usd_per_1pct == pytest.approx(2 * gex(chain(), 0).gross_gex_usd_per_1pct)
    assert r.net_gex_usd_per_1pct == 0 and r.gamma_flip_level is None
    assert r.assumption_based and r.dealer_sign_assumption == "CALL_POSITIVE_PUT_NEGATIVE"
    p = gex(chain(contracts=[contract(kind="P")]), 0)
    assert p.net_gex_usd_per_1pct == -p.gross_gex_usd_per_1pct
    assert p.gamma_flip_level is None


@pytest.mark.parametrize(
    "params,ok",
    [({"expiry": DAY + timedelta(days=n)}, 2 <= n <= 60) for n in [1, 2, 60, 61]]
    + [
        ({"iv": 0.01}, False),
        ({"oi": 0}, False),
        ({"delta": 0.049}, False),
        ({"delta": -0.05}, True),
        ({"delta": None}, True),
    ],
)
def test_filter(params, ok):
    from src.analytics.us_mechanical.gex_engine import gex

    assert (gex(chain(contracts=[contract(**params)]), 0) is not None) == ok


def test_flip():
    from src.analytics.us_mechanical.gex_engine import gex, zeros

    assert zeros([1, 2, 3, 4, 5], [-1, 1, 0, -1, 1]) == [1.5, 3, 4.5]
    r = gex(chain(contracts=[contract(strike=95), contract(strike=105, kind="P")]), 0)
    assert 99 < r.gamma_flip_level < 101 and r.call_wall == 95 and r.put_wall == 105


def test_roll():
    from src.analytics.us_mechanical.vol_control_engine import roll

    values = [100.0] * 41 + [100 * math.exp(-0.04)] * 20
    result = roll(values, DAY, 10, aum=1e9)
    assert result.rv20 == pytest.approx(math.sqrt(0.02016))
    assert result.rv60 == pytest.approx(math.sqrt(0.00672))
    assert len(result.calendar) == 40
    first = result.calendar[0]
    assert first.amplitude == 0 and first.rv20 == pytest.approx(0, abs=1e-10)
    assert first.rv60 == pytest.approx(result.rv60)
    assert first.delta_weight == pytest.approx(0.1 / math.sqrt(0.00672) - 0.1 / math.sqrt(0.02016))
    assert first.flow_usd > 0
    assert first.flow_usd == pytest.approx(first.delta_weight * 1e9)
    for a in (0, 0.005, 0.01, 0.02):
        entries = [e for e in result.calendar if e.amplitude == a]
        assert len(entries) == 10 and entries[0].day == date(2026, 11, 30)
        assert sum(e.delta_weight for e in entries) == pytest.approx(
            entries[-1].weight - result.weight
        )
        assert entries[-1].rv20 == pytest.approx(a * math.sqrt(252 * 10 / 20))


def test_roll_bounds():
    from src.analytics.us_mechanical.vol_control_engine import roll

    assert roll([100.0] * 60, DAY) is None
    r = roll([100.0] * 61, DAY, vix=0.21)
    assert r.weight == 1.5 and r.alert == "PRE_DELEVERAGING_RISK"
    assert roll([100.0] * 61, DAY, vix=0.20).alert is None
    assert roll([100.0] * 41 + [90.0] * 20, DAY, vix=0.15).alert == "MECHANICAL_REBUY_WINDOW"


@pytest.mark.parametrize("rate", [-0.05, 0, 0.05])
def test_cta(rate):
    from src.analytics.us_mechanical.cta_proxy_engine import cta

    prices = [100 * math.exp(i * rate) for i in range(201)]
    assert cta(prices[:-1]) is None
    r = cta(prices)
    assert r.exposure == pytest.approx(0 if not rate else math.copysign(1, rate))
    assert len(r.shocks) == 5 and all(-1 <= s.exposure <= 1 for s in r.shocks)
    for leg in r.legs:
        a, b = leg.periods
        assert abs(math.log(leg.flip / prices[-a]) + math.log(leg.flip / prices[-b])) < 1e-6
    assert sum(leg.weight for leg in r.legs) == 1
    if rate == 0:
        assert r.flip == pytest.approx(100)


def test_nonunique():
    from src.analytics.us_mechanical.cta_proxy_engine import cta

    prices = [100.0] * 201
    prices[-100] = 200
    assert cta(prices).flip is None


def test_future_invariance(db):
    from src.analytics.us_mechanical.aggregator import snapshot

    db.upsert_us_daily_series(history() + [row("US:VIX", 0.23), row("US:VIX3M", 0.2)])
    db.upsert_us_option_chain_snapshots([chain()])
    r = snapshot(db, "SPX", T)
    assert r.vix_term_ratio == pytest.approx(1.15) and r.inverted
    assert r.gex.rate == 0 and "SOFR:ZERO_ASSUMED" in r.degraded_components
    assert r.cta and r.vol_control
    db.upsert_raw_series(
        [
            row("NYFED:SOFR", 4.25, T + H),
            row("US:SPX_CLOSE", 1e8, T + H),
            row("US:SPX_CLOSE", 1e9, T, DAY + timedelta(days=3)),
        ]
    )
    db.upsert_us_option_chain_snapshots([chain(spot_price=120, release_timestamp=T + H)])
    assert snapshot(db, "SPX", T).model_dump_json() == r.model_dump_json()
    assert snapshot(db, "SPX", T + H).gex.rate == 0.0425
    assert snapshot(db, "SPX", T + 4 * timedelta(days=1)).gex is None


def test_cot(db):
    from src.analytics.us_mechanical.aggregator import snapshot
    from src.config.series_registry import US_COT

    rows = [
        row(US_COT["ES"], i, T - H, date(2026, 11, 24) - timedelta(weeks=155 - i), lev_money_net=i)
        for i in range(156)
    ]
    db.upsert_raw_series(rows)
    assert snapshot(db, "SPX", T).cot["ES"].percentile is None
    r = snapshot(db, "SPX", T + 4 * H)
    assert r.cot["ES"].percentile == 100 and r.cot["NQ"].weeks == 0


def test_optional_payload(db):
    from src.analytics.models import FactsPayload
    from src.analytics.snapshot import build_facts_payload

    old = build_facts_payload(db, T, assets=(), persist=True)
    assert "us_mechanical" not in old.model_dump()
    db.upsert_us_daily_series(history())
    new = build_facts_payload(db, T, assets=(), persist=True)
    assert new.us_mechanical.vol_control.weight == new.positioning_flows.vol_control_leverage
    assert FactsPayload.model_validate(old.model_dump()) == old
    assert db.conn.execute("select count(*) from facts_snapshots").fetchone()[0] == 2


@pytest.mark.parametrize("code", [403, 429, 503, "TIMEOUT", "INVALID_PAYLOAD"])
def test_fallback(db, code):
    from src.analytics.us_mechanical.sync import sync

    def serve(req):
        if "cboe" in req.url.host:
            if code == "TIMEOUT":
                raise httpx.ReadTimeout("hidden")
            return httpx.Response(code if isinstance(code, int) else 200, json={})
        if "yahoo" in req.url.host:
            symbol = req.url.path.split("/")[-1]
            price = {"^VIX": 22, "^VIX3M": 20, "^GSPC": 5800}[symbol]
            return httpx.Response(
                200,
                json={
                    "chart": {
                        "result": [
                            {
                                "meta": {"symbol": symbol},
                                "timestamp": [int((T - 3 * H).timestamp())],
                                "indicators": {"quote": [{"close": [price]}]},
                            }
                        ]
                    }
                },
            )
        return httpx.Response(200, json=[])

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        report = sync(db, "SPX", T, client=client, clock=lambda: T)
    assert report.snapshot.vix_term_ratio == pytest.approx(1.1)
    assert report.snapshot.gex is None
    assert f"CBOE:{'HTTP_' if isinstance(code, int) else ''}{code}" in report.degraded_components


def test_local_sync(db, tmp_path, monkeypatch):
    from src.analytics.us_mechanical.sync import sync

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected network")

    monkeypatch.setattr(httpx.Client, "send", forbidden)
    p = tmp_path / "options" / "SPX"
    p.mkdir(parents=True)
    (p / "c.json").write_text(chain().model_dump_json(), encoding="utf8")
    (tmp_path / "prices").mkdir()
    (tmp_path / "prices" / "p.csv").write_text(
        "symbol,date,close\nSPX,2026-11-27,100\n", encoding="utf8"
    )
    r = sync(db, "SPX", T, root=tmp_path, clock=lambda: T)
    assert r.snapshot.gex and r.inserted >= 3
    assert sync(db, "SPX", T + H, root=tmp_path, clock=lambda: T + H).inserted == 0
    assert not db.query_pit("US:SPX_CLOSE", T - H / 4)


@pytest.mark.parametrize(
    "name,kwargs",
    [
        (SNAP, {"symbol": "QQQ"}),
        (CAL, {"horizon_days": True}),
        (CAL, {"horizon_days": "5"}),
        (CAL, {"horizon_days": 11}),
        (CAL, {"horizon_days": 0}),
        (CAL, {"as_of_date": "x"}),
        (SNAP, {"as_of_date": "invalid-secret"}),
        (SNAP, {"symbol": 1}),
    ],
)
def test_rejection(db, name, kwargs):
    mcp, _ = create_mcp_server(db=db)
    with pytest.raises(ToolError, match="REQUEST_REJECTED") as exc:
        asyncio.run(mcp.call_tool(name, kwargs))
    (log,) = db.query_mcp_audit_logs()
    assert log.trace_id in str(exc.value) and "secret" not in str(exc.value)
    assert log.request_args["status"] == "ERROR"


def test_audited(db):
    db.upsert_us_daily_series(history())
    mcp, svc = create_mcp_server(db=db)
    a, b = [svc.get_us_mechanical_snapshot("spx", T.isoformat()) for _ in range(2)]
    assert a.trace_id != b.trace_id and a.response_hash == b.response_hash
    assert a.read_only and a.data["cta"] and a.data_freshness_warnings
    for endpoint in (SNAP, CAL):
        asyncio.run(mcp.call_tool(endpoint, {}))
    assert len(db.query_mcp_audit_logs()) == 4
    assert db.conn.execute("select count(*) from raw_series").fetchone()[0] == 201


def test_fail_closed(db, tmp_path, monkeypatch):
    p = tmp_path / "missing.duckdb"
    _, svc = create_mcp_server(db_path=p)
    with pytest.raises(ToolError, match="AUDIT_UNAVAILABLE"):
        svc.get_us_mechanical_snapshot()
    assert not p.exists()
    mcp, svc = create_mcp_server(db=db)
    db.conn.execute(f"drop table {TABLE}")
    with pytest.raises(ToolError, match="US_NOT_MIGRATED"):
        asyncio.run(mcp.call_tool(SNAP, {}))
    assert TABLE not in db.list_tables() and len(db.query_mcp_audit_logs()) == 1

    def fail(*args):
        raise RuntimeError("secret")

    monkeypatch.setattr(db, "insert_mcp_audit_log", fail)
    with pytest.raises(ToolError, match="AUDIT_UNAVAILABLE"):
        svc.get_vol_control_rolloff_calendar()
    db.conn.execute("drop table mcp_audit_logs")
    with pytest.raises(ToolError, match="AUDIT_UNAVAILABLE"):
        asyncio.run(mcp.call_tool(CAL, {}))
    assert "mcp_audit_logs" not in db.list_tables()


def test_static_union():
    # Read both independent guard definitions so future additions remain covered.
    def assigned(path, key):
        tree = ast.parse(Path(path).read_text("utf8"))
        return next(
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == key for t in node.targets)
        )

    api = "tests/test_api.py"
    words = ast.literal_eval(assigned("tests/test_analytics_macro.py", "forbidden"))
    pattern = re.compile(ast.literal_eval(assigned(api, "ta_word_re").args[0]), re.I)
    banned = ast.literal_eval(assigned(api, "explicit_forbidden_tokens"))
    files = [
        *Path("src/analytics/us_mechanical").rglob("*.py"),
        Path("src/ingestion/adapters/us_option_chain.py"),
        Path("src/storage/us_mechanical_models.py"),
        Path("src/mcp_server/tools_us_mechanical.py"),
        Path(__file__),
    ]
    pkg = next(
        node.iter
        for node in ast.walk(ast.parse(Path(api).read_text("utf8")))
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "bad_pkg"
    )
    banned = (*banned, *ast.literal_eval(pkg))
    assert len(files) >= 13
    for path in files:
        text = path.name + "\n" + path.read_text("utf8")
        assert not pattern.search(text.replace("_", " ")), path
        assert not words.intersection(re.findall("[a-z0-9]+", text.lower())), path
        assert not any(t.lower() in text.lower() for t in banned), path


def test_short_history_gap(db):
    from src.analytics.us_mechanical.aggregator import snapshot

    rows = history()
    db.upsert_us_daily_series(rows[:-2] + rows[-1:])
    r = snapshot(db, "SPX", T)
    assert r.data_coverage.closed_sessions == 1
    assert r.vol_control is None and r.cta is None
    assert not snapshot(db, "SPX", T - H).data_coverage.closed_sessions


def test_dual_zero_and_scaling():
    from src.analytics.us_mechanical.vol_control_engine import roll

    p = [100.0] + [80.0] * 60
    r = roll(p, DAY, 1)
    assert r.calendar[0].rv60 == 0 and r.calendar[0].weight == 1.5
    assert roll(p, DAY, 1, aum=2e9).calendar[0].flow_usd == pytest.approx(
        2 * r.calendar[0].flow_usd
    )
    assert r.calendar[0].out60_day < r.calendar[0].out20_day < DAY


def test_saturated_and_unique():
    from src.analytics.us_mechanical.cta_proxy_engine import cta

    p = [100.0] * 201
    for i in range(1, 11):
        p[-i] = 100 * math.exp(0.01 * (11 - i))
    r = cta(p)
    assert r.exposure == 1 and r.flip is None
    other = cta([100 + i % 7 for i in range(201)])
    assert other.flip is not None
    from src.analytics.us_mechanical.vol_control_engine import returns, vols

    vol = max(vols(returns([100 + i % 7 for i in range(201)])))
    assert (
        abs(
            sum(
                leg.weight
                * max(
                    -1,
                    min(
                        1,
                        math.log(other.flip / leg.flip) / (vol * math.sqrt(sum(leg.periods) / 504)),
                    ),
                )
                for leg in other.legs
            )
        )
        < 1e-9
    )
    for s in r.shocks:
        assert s.flow_usd == pytest.approx((s.exposure - r.exposure) * 1e9)


def test_cot_average_rank():
    from src.analytics.us_mechanical.cta_proxy_engine import crowding
    from src.config.series_registry import US_COT

    rows = [
        row(US_COT["NQ"], 0, T, date(2026, 11, 17) - timedelta(weeks=155 - i)) for i in range(156)
    ]
    result = crowding(rows, T)
    assert (
        result.percentile == pytest.approx(100 * 78.5 / 156) and result.crowding == "INTERMEDIATE"
    )
    rows[-1] = rows[-1].model_copy(update={"value": -1.0})
    assert crowding(rows, T).crowding == "HIGH_SHORT"


def test_http_success(db, monkeypatch):
    from src.analytics.us_mechanical.sync import sync
    from src.ingestion.adapters import market_prices

    def blocked(*args):
        pytest.fail("Unexpected provider")

    monkeypatch.setattr(market_prices, "_default_yfinance_fetcher", blocked)

    def handle(req):
        if "cboe" in req.url.host:
            assert req.url.path.endswith("/SPY.json")
            return httpx.Response(
                200,
                json={
                    "timestamp": (T - H / 4).isoformat(),
                    "data": {
                        "symbol": "SPY",
                        "current_price": 100,
                        "options": [
                            {
                                "option": "SPY261218C00100000",
                                "iv": 0.21,
                                "open_interest": 23,
                                "delta": 0.5,
                            },
                            {"option": "SPY1261218P00100000", "iv": 0.21, "open_interest": 20},
                        ],
                    },
                },
            )
        if "yahoo" in req.url.host:
            return httpx.Response(403)
        return httpx.Response(200, json=[])

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        r = sync(db, "SPY", T, client=client, clock=lambda: T)
    assert "SPY:HTTP_403" in r.degraded_components
    assert r.snapshot.gex.eligible == 1 and r.snapshot.gex.call_wall == 100
    assert "CBOE:EXCLUDED_CONTRACTS" in r.degraded_components
    assert not db.query_us_option_chain_pit("SPX", T)
    assert not db.query_us_option_chain_pit("SPY", T - H / 8)
    assert db.query_pit("US:SPY_GEX_GROSS", T)[0].value == r.snapshot.gex.gross_gex_usd_per_1pct


def test_csv_fallback(db, tmp_path):
    from src.analytics.us_mechanical.sync import sync

    p = tmp_path / "options" / "SPX"
    p.mkdir(parents=True)
    (p / "c.csv").write_text(
        "symbol,observation_ts,spot_price,root,kind,strike,oi,iv,expiry,multiplier\n"
        "SPX,2026-11-27T18:05:00Z,100,SPXW,C,100,100,.20,2026-12-18,100\n",
        encoding="utf8",
    )
    (tmp_path / "cot").mkdir()
    (tmp_path / "cot" / "nq.csv").write_text(
        "symbol,date,lev_money_net\nNQ,2026-11-17,123\n", encoding="utf8"
    )
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(403))) as c:
        r = sync(db, "SPX", T, client=c, root=tmp_path, clock=lambda: T)
    assert r.snapshot.gex and "CBOE:HTTP_403" in r.degraded_components
    assert r.snapshot.gex.release_timestamp == T and r.snapshot.cot["NQ"].lev_money_net == 123
    assert db.query_us_option_chain_pit("SPX", T - H / 8) is None


def test_rollback(db, tmp_path, monkeypatch):
    from src.analytics.us_mechanical.sync import sync

    (tmp_path / "prices").mkdir()
    (tmp_path / "prices" / "p.csv").write_text(
        "symbol,date,close\nSPX,2026-11-27,100\n", encoding="utf8"
    )

    def fail(*args):
        assert db.query_pit("US:SPX_CLOSE", T)
        raise ValueError("ROLLBACK_TEST")

    monkeypatch.setattr(db, "upsert_us_option_chain_snapshots", fail)
    with pytest.raises(ValueError, match="ROLLBACK_TEST"):
        sync(db, "SPX", T, root=tmp_path, clock=lambda: T)
    assert not db.query_pit("US:SPX_CLOSE", T)


def test_cli(tmp_path, capsys):
    import json

    from src.analytics.us_mechanical.sync import main

    p = tmp_path / "isolated.duckdb"
    (tmp_path / "prices").mkdir()
    (tmp_path / "prices" / "p.csv").write_text(
        "symbol,date,close,release_timestamp\nSPX,2026-11-27,100,2026-11-27T18:06:00Z\n",
        encoding="utf8",
    )
    args = ["--db-path", str(p), "--offline"]
    with pytest.raises(SystemExit):
        main(args + ["--source", "http"])
    assert not p.exists()
    main(args + ["--migrate"])
    main(args + ["--input-dir", str(tmp_path), "--dry-run"])
    assert json.loads(capsys.readouterr().out)["dry_run"]
    with MacroFlowDB(p) as db:
        assert not db.query_pit("US:SPX_CLOSE", T)
    main(args + ["--input-dir", str(tmp_path)])
    with MacroFlowDB(p) as db:
        assert db.query_pit("US:SPX_CLOSE", T)


def test_one_cutoff_and_transaction(tmp_path, monkeypatch):
    p = tmp_path / "isolated.duckdb"
    with MacroFlowDB(p) as reader, MacroFlowDB(p) as writer:
        reader.init_schema()
        _, svc = create_mcp_server(db=reader)
        read = reader.query_us_market_inputs_pit

        def patched(symbol, t, day):
            data = read(symbol, t, day)
            assert t == T
            writer.upsert_us_option_chain_snapshots([chain()])
            return data

        monkeypatch.setattr(reader, "query_us_market_inputs_pit", patched)
        first = svc.get_us_mechanical_snapshot("SPX", T.isoformat())
        assert first.data["gex"] is None
        second = svc.get_us_mechanical_snapshot("SPX", T.isoformat())
        assert second.data["gex"] and len(reader.query_mcp_audit_logs()) == 2


def test_business_write_and_secret(db, monkeypatch):
    mcp, _ = create_mcp_server(db=db)

    def fail(*args):
        try:
            db.conn.execute(
                "INSERT INTO raw_series (series_id,source,observation_date,release_timestamp) VALUES ('US:VIX','MARKET',current_date,now())"
            )
        except Exception as exc:
            raise ValueError("PRIVATE_INPUT") from exc
        pytest.fail("write succeeded")

    monkeypatch.setattr(db, "query_us_option_chain_pit", fail)
    with pytest.raises(ToolError, match="REQUEST_REJECTED") as exc:
        asyncio.run(mcp.call_tool(SNAP, {}))
    (log,) = db.query_mcp_audit_logs()
    assert "PRIVATE_INPUT" not in str(log) + str(exc.value) and log.trace_id in str(exc.value)
    assert db.conn.execute("select count(*) from raw_series").fetchone()[0] == 0


def test_ok_calendar(db, monkeypatch):
    from src.mcp_server import tools_us_mechanical as tools

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return T

    monkeypatch.setattr(tools, "datetime", Frozen)
    db.upsert_us_daily_series(history() + [row("US:VIX", 0.19)])
    _, svc = create_mcp_server(db=db)
    out = svc.get_vol_control_rolloff_calendar("SPX", 5)
    assert len(out.data["vol_control"]["calendar"]) == 20
    assert not out.data_freshness_warnings
    assert db.query_mcp_audit_logs()[0].request_args["status"] == "OK"
    assert svc.get_us_mechanical_snapshot(as_of_date="2099-01-01").as_of_timestamp == T


def test_current_chain_does_not_hide_due_day(db):
    from src.analytics.us_mechanical.aggregator import snapshot

    now = T + timedelta(days=3) - H
    db.upsert_us_option_chain_snapshots(
        [chain(), chain(observation_ts=now - H, release_timestamp=now)]
    )
    assert snapshot(db, "SPX", now).gex.observation_ts == T - H / 4


def test_no_spurious_legacy_mount(db):
    from src.analytics.snapshot import build_facts_payload
    from src.config.series_registry import US_COT

    db.upsert_raw_series([row(US_COT["ES"], 1, T, date(2026, 11, 17))])
    assert build_facts_payload(db, T, assets=(), persist=False).us_mechanical is None


def test_cot_unavailable_week(db):
    from src.analytics.us_mechanical.aggregator import snapshot
    from src.config.series_registry import US_COT

    db.upsert_raw_series([row(US_COT["ES"], 1, T, date(2026, 11, 10))])
    assert "COT:ES:STALE" in snapshot(db, "SPX", T).degraded_components


def test_calendar_ignores_unrelated_chain(db, monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("calendar should only read daily data")

    monkeypatch.setattr(db, "query_us_option_chain_pit", blocked)
    _, svc = create_mcp_server(db=db)
    assert not svc.get_vol_control_rolloff_calendar().data["available"]


def test_official_report_gate_and_later_correction(db):
    from src.analytics.us_mechanical.sync import sync
    from src.config.series_registry import US_COT

    report = {
        "report_date_as_yyyy_mm_dd": "2026-11-17",
        "cftc_contract_market_code": "13874A",
        "lev_money_positions_long": 32,
        "lev_money_positions_short": 10,
    }

    def respond(req):
        if "cftc" in req.url.host:
            return httpx.Response(200, json=[report])
        return httpx.Response(403)

    gate = datetime(2026, 11, 20, 20, 30, tzinfo=UTC)
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        sync(db, "SPX", T, client=client, clock=lambda: T)
        assert not db.query_pit(US_COT["ES"], gate - timedelta(seconds=1))
        assert db.query_pit(US_COT["ES"], gate)[0].value == 22
        report["lev_money_positions_long"] = 35
        sync(db, "SPX", T + H, client=client, clock=lambda: T + H)
        assert db.query_pit(US_COT["ES"], T)[0].value == 22
        assert db.query_pit(US_COT["ES"], T + H)[0].value == 25
        assert sync(db, "SPX", T + 2 * H, client=client, clock=lambda: T + 2 * H).inserted == 0


def test_replay_preserves_current_derived_revision(db):
    from src.analytics.us_mechanical.sync import sync

    db.upsert_us_option_chain_snapshots([chain(), chain(spot_price=103, release_timestamp=T + H)])
    first = sync(db, "SPX", T, clock=lambda: T)
    current = sync(db, "SPX", T + H, clock=lambda: T + H)
    replay = sync(db, "SPX", T, clock=lambda: T + 2 * H)
    assert replay.snapshot.gex == first.snapshot.gex and current.snapshot.gex != first.snapshot.gex
    assert (
        db.query_pit("US:SPX_GEX_GROSS", T + 2 * H)[0].value
        == current.snapshot.gex.gross_gex_usd_per_1pct
    )


def test_historical_http_no_new_vintage(db):
    from src.analytics.us_mechanical.sync import sync
    from src.config.series_registry import US_COT

    def respond(req):
        if "cftc" in req.url.host:
            return httpx.Response(
                200,
                json=[
                    {
                        "report_date_as_yyyy_mm_dd": "2026-11-17",
                        "cftc_contract_market_code": "13874A",
                        "lev_money_positions_long": 20,
                        "lev_money_positions_short": 10,
                    }
                ],
            )
        return httpx.Response(403)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        sync(db, "SPX", T, clock=lambda: T + H, client=client)
    assert not db.query_pit(US_COT["ES"], T)


def test_same_cutoff_latest_and_legacy_by_id(db):
    from src.analytics.snapshot import build_facts_payload

    old = build_facts_payload(db, T, assets=())
    db.upsert_us_daily_series(history())
    new = build_facts_payload(db, T, assets=())
    assert db.get_latest_facts_snapshot().snapshot_id == new.snapshot_id
    assert db.list_facts_snapshots(limit=1)[0]["snapshot_id"] == new.snapshot_id
    assert db.get_facts_snapshot_by_id(old.snapshot_id).payload == old.model_dump(mode="json")


def test_stale_chain_local_replacement(db, tmp_path):
    from src.analytics.us_mechanical.sync import sync

    p = tmp_path / "options" / "SPX"
    p.mkdir(parents=True)
    (p / "today.json").write_text(chain().model_dump_json(), encoding="utf8")

    def respond(req):
        if "cboe" in req.url.host:
            return httpx.Response(
                200,
                json={
                    "timestamp": "2026-11-25T20:45:00Z",
                    "data": {
                        "current_price": 95,
                        "options": [
                            {"option": "SPX261218C00100000", "iv": 0.19, "open_interest": 2}
                        ],
                    },
                },
            )
        return httpx.Response(403)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = sync(db, "SPX", T, clock=lambda: T, client=client, root=tmp_path)
    assert result.snapshot.gex and result.snapshot.data_coverage.chain_provider == "LOCAL"
    assert "CBOE:STALE_CHAIN" in result.degraded_components


def test_no_phantom_gex_after_ineligible_revision(db):
    from src.analytics.us_mechanical.sync import sync

    db.upsert_us_option_chain_snapshots(
        [chain(), chain(contracts=[contract(oi=0)], release_timestamp=T + H)]
    )
    sync(db, "SPX", T, clock=lambda: T)
    r = sync(db, "SPX", T + H, clock=lambda: T + H)
    assert r.snapshot.gex is None
    assert db.query_pit("US:SPX_GEX_GROSS", T + H)[0].value is None
    assert db.query_pit("US:SPX_GEX_GROSS", T)[0].value > 0


def test_incomplete_cot_is_not_zero(db):
    from src.analytics.us_mechanical.sync import sync

    def respond(req):
        if "cftc" in req.url.host:
            return httpx.Response(
                200,
                json=[
                    {
                        "report_date_as_yyyy_mm_dd": "2026-11-17",
                        "cftc_contract_market_code": "13874A",
                        "lev_money_positions_long": 20,
                    }
                ],
            )
        return httpx.Response(403)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = sync(db, "SPX", T, clock=lambda: T, client=client)
    assert result.snapshot.cot["ES"].weeks == 0
    assert "COT:INVALID_ROW" in result.degraded_components
