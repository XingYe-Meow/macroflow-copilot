"""RFC-002, deterministic fixtures. Never open a production file or a network socket."""

import asyncio
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from src.analytics.crypto_mechanical.aggregator import rotation, snapshot
from src.analytics.crypto_mechanical.carry_basis_engine import carry, funding
from src.analytics.crypto_mechanical.crypto_derivatives import fetch_venues
from src.analytics.crypto_mechanical.etf_flow_engine import etf_flow
from src.analytics.crypto_mechanical.oi_liq_engine import gamma, liquidation
from src.analytics.crypto_mechanical.schemas import Contract, Flow, Option, Venue
from src.mcp_server.server import create_mcp_server
from src.storage.models import RawSeriesRecord

T = datetime(2025, 1, 16, 22, tzinfo=UTC)
D = timedelta(days=1)
H = timedelta(hours=1)
TOOL = "get_btc_mechanical_snapshot"
MAP = "get_btc_liquidation_fragility_map"


def venue(ts=T, name="binance", price=100, btc=10, interval=8, depth=100, rate=0.0001):
    return Venue(
        venue=name,
        symbol="BTCUSD",
        quote_ccy="USD",
        observation_ts=ts,
        release_timestamp=ts,
        spot_price=price,
        oi_usd=price * btc,
        oi_btc=btc,
        funding_rate_interval=rate,
        funding_interval_hours=interval,
        bid_depth_2pct_usd=depth,
        ask_depth_2pct_usd=100,
    )


def raw(sid, day, release, value, **meta):
    return RawSeriesRecord(
        series_id=sid,
        source="MARKET",
        observation_date=day,
        release_timestamp=release,
        value=value,
        metadata=meta,
    )


def flow(day, v=1000):
    return Flow(
        ticker="TOTAL",
        observation_date=day,
        release_timestamp=datetime.combine(day + D, datetime.min.time(), UTC) + 12 * H,
        net_flow_usd=v,
    )


def test_annualization():
    f = funding([venue(), venue(name="hyperliquid", interval=1, btc=30, rate=-0.00002)])
    assert abs(f.annual - (0.0001 * 1095 - 3 * 0.00002 * 8760) / 4) < 1e-9
    assert sorted(f.weights.values()) == [0.25, 0.75]
    assert funding([venue(price=200)]).oi_btc == funding([venue()]).oi_btc


def test_symmetric_ladder():
    hours = [venue(T - i * H, btc=9) for i in range(720, 0, -1)]
    a = liquidation([*hours, venue()])
    b = liquidation([*hours, venue(depth=50)])
    assert a.cir_down == pytest.approx(0.05)
    assert b.cir_down == 2 * a.cir_down
    assert a.cir_up == a.cir_down
    assert a.down_usd == 5
    assert liquidation([*hours, venue(depth=0)]).cir_down is None
    assert liquidation([venue()]).cir_down is None
    aged = liquidation(hours[:-168] + [venue(T - i * H) for i in range(168, -1, -1)])
    assert aged.down_usd == pytest.approx(2.5)


def test_thursday_cutoff(db):
    cftc = "CFTC:TFF_FUT_133741"
    tue = date(2025, 1, 14)
    fri = T + D - 90 * timedelta(minutes=1)
    db.upsert_raw_series(
        [raw(cftc, tue - 7 * i * D, fri - 7 * i * D, 999, lev_money_short=20 - i) for i in range(3)]
        + [
            raw("MKT:BTC", tue - 7 * i * D, T - (8 + 7 * i) * D + 7 * D, 100, quote_ccy="USD")
            for i in range(2)
        ]
    )
    db.upsert_crypto_etf_daily_flows(
        [flow(T.date() - i * D) for i in range(16) if (T.date() - i * D).weekday() < 5]
    )
    before = snapshot(db, T)
    assert before.etf_flow.end_date == tue - 7 * D
    assert before.etf_flow.sessions == 4  # Jan 1 closed
    assert before.etf_flow.rho_carry == 0.125
    assert max(x.observation_date for x in db.query_crypto_etf_flows_pit(T)) == T.date() - D
    assert snapshot(db, fri).etf_flow.end_date == tue
    db.upsert_crypto_venue_metrics([venue(T + D, price=1e8)])
    assert snapshot(db, T) == before


@pytest.mark.parametrize(
    "change,net,spread,label",
    [
        (1, 1000, 0.09, "ORGANIC_SPOT_DEMAND"),
        (6, 1000, 0.09, "CARRY_DRIVEN_FLOW"),
        (-5, -1000, 0.03, "BASIS_UNWIND_OUTFLOW"),
        (0, -1000, 0.06, "DIRECTIONAL_CAPITULATION"),
        (-1, -1000, 0.09, "DIRECTIONAL_CAPITULATION"),
        (-5, -1000, 0.09, "UNCLASSIFIED_OUTFLOW"),
    ],
)
def test_short_week(change, net, spread, label):
    end = date(2025, 1, 21)
    rows = [flow(end - i * D, net) for i in (6, 5, 4, 0, -1)]
    result = etf_flow(end, change, 100, rows, spread, None)
    assert result.sessions == 4 and result.net_flow_usd == net * 4
    assert result.label == label
    assert result.rho_carry == (None if net < 0 else min(1, change / 8))
    assert etf_flow(end, change, 100, rows[1:], spread, None).rho_carry is None


def test_contract_roll():
    def leg(day, expiry, price):
        return Contract(day=day, expiry_date=expiry, price=price, spot=100, sofr=0.04)

    d = T.date()
    prior = [leg(d - D, d + 5 * D, 101)]
    today = [leg(d, d + 5 * D, 101), leg(d, d + 35 * D, 102)]
    assert carry(prior).dte == 6
    assert carry(prior + today).transition == "ROLL_TRANSITION"
    result = carry(prior + [leg(d - D, d + 35 * D, 103)] + today)
    assert result.dte == 35
    assert result.spread == pytest.approx(0.02 * 365 / 35 - 0.04)
    assert result.slope == pytest.approx(0.02 * 365 / 35 - 0.03 * 365 / 36)


def test_gamma_units():
    call = Option(kind="C", strike=100, iv=0.2, expiry=T + 365 * D, oi=1)
    g = gamma([call], 100, T)
    assert g.gross_gex_usd_per_1pct == pytest.approx(1.984762737)
    assert g.deribit_gamma_flip is None
    both = gamma([call, call.model_copy(update={"kind": "P"})], 100, T)
    assert both.assumed_net_gex_usd_per_1pct == 0 and both.deribit_gamma_flip is None


@pytest.mark.parametrize(
    "a,b,label",
    [
        (0.02, -0.02, "NEUTRAL_RANGE"),
        (0.03, 0.03, "ALT_RISK_ON_ROTATION"),
        (-0.03, -0.03, "BTC_DOMINANCE_CONCENTRATION"),
        (0.03, 0, "DIVERGENT_TRANSITION"),
        (None, 0, "UNAVAILABLE"),
    ],
)
def test_rotation(a, b, label):
    assert rotation(a, b) == label


def test_migration_and_revision(db):
    db.migrate_crypto_mechanical()
    db.migrate_crypto_mechanical()
    assert len(db.list_tables()) == 10
    db.upsert_crypto_venue_metrics([venue(), venue()])
    db.upsert_crypto_venue_metrics(
        [venue(price=121).model_copy(update={"release_timestamp": T + H})]
    )
    assert [v.spot_price for v in db.query_crypto_venue_metrics_pit(T)] == [100]
    assert [v.spot_price for v in db.query_crypto_venue_metrics_pit(T + H)] == [121]
    db.conn.execute("drop table crypto_etf_daily_flows; create table crypto_etf_daily_flows(x int)")
    with pytest.raises(ValueError, match="SCHEMA_MISMATCH"):
        db.migrate_crypto_mechanical()


def test_429():
    def handler(req):
        if "hyperliquid" not in req.url.host:
            return httpx.Response(429)
        if b"l2Book" in req.content:
            return httpx.Response(
                200, json={"levels": [[{"px": "97", "sz": "1"}], [{"px": "103", "sz": "1"}]]}
            )
        if b"fundingHistory" in req.content:
            return httpx.Response(
                200, json=[{"fundingRate": "0.0001", "time": int(T.timestamp() * 1000)}]
            )
        return httpx.Response(
            200,
            json=[
                {"universe": [{"name": "BTC"}]},
                [{"openInterest": "10", "oraclePx": "100", "funding": "0.0001"}],
            ],
        )

    rows, errors = fetch_venues(httpx.Client(transport=httpx.MockTransport(handler)), T)
    assert len(rows) == 1 and list(funding(rows).weights.values()) == [1]
    assert "binance:HTTP_429" in errors


@pytest.mark.parametrize(
    "name,args",
    [(TOOL, {"as_of_ts": "sensitive"}), (MAP, {"secret": "sensitive"}), (TOOL, {"as_of_ts": 2})],
)
def test_rejection(db, name, args):
    mcp, _ = create_mcp_server(db=db)
    with pytest.raises(ToolError) as err:
        asyncio.run(mcp.call_tool(name, args))
    (log,) = db.query_mcp_audit_logs()
    assert log.endpoint_name == name and log.trace_id in str(err.value)
    assert "sensitive" not in str(log) + str(err.value)


def test_mcp(db):
    mcp, s = create_mcp_server(db=db)
    a = s.get_btc_mechanical_snapshot(T.isoformat())
    b = s.get_btc_mechanical_snapshot(T.isoformat())
    assert a.trace_id != b.trace_id and a.response_hash == b.response_hash
    assert a.as_of_timestamp == T and not a.data["available"]
    asyncio.run(mcp.call_tool(MAP, {}))
    assert len(db.query_mcp_audit_logs()) == 3
    db.conn.execute("drop table crypto_venue_metrics")
    with pytest.raises(ToolError, match="CRYPTO_NOT_MIGRATED"):
        asyncio.run(mcp.call_tool(TOOL, {}))
    assert len(db.query_mcp_audit_logs()) == 4 and "crypto_venue_metrics" not in db.list_tables()


def test_no_db(tmp_path):
    path = tmp_path / "absent.duckdb"
    mcp, _ = create_mcp_server(db_path=path)
    with pytest.raises(ToolError, match="AUDIT_UNAVAILABLE"):
        asyncio.run(mcp.call_tool(MAP, {}))
    assert not path.exists()


def test_asof_rates_and_compact_chain(db):
    from src.analytics.crypto_mechanical.schemas import CHAIN

    day = T.date()
    db.upsert_raw_series(
        [
            raw("MKT:BTC", day, T, 100, quote_ccy="USD"),
            raw("NYFED:SOFR", day - D, T - H, 4),
            raw("NYFED:SOFR", day, T + H, 9),
            raw("CME:BTC_FUT_202502", day, T, 101, expiry_date="2025-02-28", multiplier=5),
        ]
        + [
            raw(CHAIN, day, T - i * H, 100, observation_ts=(T - i * H).isoformat(), contracts=[])
            for i in (0, 1, 2)
        ]
    )
    assert db.query_crypto_carry_inputs_pit(T + D)[0].sofr == 0.04
    assert len(db.query_crypto_derivatives_pit(T - H)) == 2
    assert len(db.query_crypto_derivatives_pit(T)) == 3


def test_five_day_and_floor():
    day = date(2025, 2, 11)
    rows = [flow(day - i * D) for i in (0, 1, 4, 5, 6)]
    assert etf_flow(day, 1, 100, rows, 0.04, None).rho_carry == 0.1
    assert (
        Flow(
            ticker="IBIT", observation_date=T.date(), net_flow_usd=1, release_timestamp=T
        ).release_timestamp
        == T + 14 * H
    )


@pytest.mark.parametrize("fallback", [True, False])
def test_native_ethbtc(test_settings, fallback):
    from src.ingestion.adapters.market_prices import MarketPricesAdapter

    def handler(req):
        if "coinbase" in req.url.host:
            assert fallback and "ETH-BTC" in req.url.path
            return httpx.Response(200, json=[[s, 0, 0, 0, 0.05, 100] for s in starts])
        assert req.url.params["symbol"] == "ETHBTC"
        if fallback:
            return httpx.Response(429)
        return httpx.Response(
            200, json=[[s * 1000, 0, 0, 0, 0.05, 100, (s + 86400) * 1000 - 1] for s in starts]
        )

    starts = [int((T - i * D).replace(hour=0).timestamp()) for i in (0, 1)]
    adapter = MarketPricesAdapter(
        test_settings,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleeper=lambda _: None,
    )
    (r,) = adapter.fetch_ethbtc_daily(T.date() - D, T.date(), now_utc=T)
    assert r.series_id == "MKT:ETHBTC" and r.metadata["canonical_unit"] == "RATIO"
    assert r.observation_date == T.date() - D


def test_sources_and_hourly_replay(db, test_settings):
    from src.analytics.crypto_mechanical.cme_futures import fetch_futures
    from src.analytics.crypto_mechanical.sync import synchronize

    def handler(req):
        path = req.url.path
        if "ProductCalendar" in path:
            return httpx.Response(
                200, json=[{"lastTrade": "01/31/2025"}, {"lastTrade": "02/28/2025"}]
            )
        if "Settlements" in path:
            return httpx.Response(
                200,
                json={
                    "settlements": [
                        {"month": m, "settle": "1,000"} for m in ("JAN 25", "FEB 25", "TOTAL")
                    ]
                },
            )
        if "deribit" in req.url.host:
            data = {
                "get_instruments": [
                    {
                        "instrument_name": "BTC-X",
                        "expiration_timestamp": int((T + 30 * D).timestamp() * 1000),
                        "option_type": "call",
                        "strike": 100,
                        "contract_size": 1,
                    }
                ],
                "get_book_summary_by_currency": [
                    {"instrument_name": "BTC-X", "mark_iv": 45, "open_interest": 200}
                ],
                "get_index_price": {"index_price": 102},
            }
            return httpx.Response(200, json={"result": data[path.split("/")[-1]]})
        raise httpx.ReadTimeout("sensitive")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    months = fetch_futures(client, T.date(), T)
    assert [r.series_id for r in months] == ["CME:BTC_FUT_202501", "CME:BTC_FUT_202502"]
    assert months[1].metadata == {"expiry_date": "2025-02-28", "multiplier": 5}
    for _ in range(2):
        synchronize(db, client, test_settings, {"hourly"}, now=T)
    (chain,) = db.query_crypto_derivatives_pit(T)
    assert chain.metadata["contracts"][0]["iv"] == 0.45
    result = snapshot(db, T)
    assert result.deribit_gamma.gross_gex_usd_per_1pct > 0
    assert "okx:TIMEOUT" in result.degraded_components
    assert db.conn.execute(
        "select count(*) from raw_series where series_id like 'DERIBIT:%'"
    ).fetchone() == (1,)


def test_csv_fallback(db, tmp_path, test_settings):
    from src.analytics.crypto_mechanical.sync import synchronize

    path = tmp_path / "flows.csv"
    path.write_text(
        "ticker,observation_date,net_flow_usd,release_timestamp\nTOTAL,2025-01-16,-1300000,2025-01-16T22:00:00Z\n"
    )

    def handler(req):
        return httpx.Response(403)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    for dry in (True, False):
        report = synchronize(db, client, test_settings, {"daily"}, now=T, etf_csv=path, dry_run=dry)
        assert "ETF:CSV_FALLBACK" in report.degraded_components
        assert not db.query_crypto_etf_flows_pit(T + 13 * H)
        assert len(db.query_crypto_etf_flows_pit(T + 14 * H)) == int(not dry)


def test_mcp_audit_failure(db, monkeypatch):
    def fail(record):
        raise OSError("secret")

    monkeypatch.setattr(db, "insert_mcp_audit_log", fail)
    mcp, _ = create_mcp_server(db=db)
    with pytest.raises(ToolError, match="AUDIT_UNAVAILABLE") as err:
        asyncio.run(mcp.call_tool(TOOL, {}))
    assert "secret" not in str(err.value) and not db.query_mcp_audit_logs()


@pytest.mark.parametrize("failed", ["binance", "bybit", "okx", "hyperliquid"])
def test_single_venue_failure(db, failed, test_settings):
    from src.analytics.crypto_mechanical.sync import synchronize

    stamp = int(T.timestamp() * 1000)
    book = {"bids": [["99", "1"], ["97", "2"]], "asks": [["101", "1"], ["103", "2"]]}
    rates = [{"fundingTime": stamp - i * 3600000, "fundingRate": 0.0001} for i in (0, 8)]

    def handler(req):
        path = req.url.path.split("/")[-1]
        if failed in req.url.host or "deribit" in req.url.host:
            return httpx.Response(429)
        if "hyperliquid" in req.url.host:
            if b"l2Book" in req.content:
                data = {"levels": [book["bids"], book["asks"]]}
            elif b"fundingHistory" in req.content:
                data = [{"fundingRate": 0.00001, "time": stamp}]
            else:
                data = [{"universe": [{"name": "BTC"}]}, [{"oraclePx": 100, "openInterest": 1}]]
        else:
            data = {
                "ticker": {"price": 1},
                "premiumIndex": {"indexPrice": 100},
                "openInterest": {"openInterest": 1},
                "fundingRate": rates,
                "depth": book,
                "instruments": {"data": [{"ctValCcy": "BTC", "ctType": "linear", "ctVal": 0.01}]},
                "index-tickers": {"data": [{"idxPx": 100}]},
                "open-interest": {"data": [{"oi": 100}]},
                "funding-rate-history": {"data": rates},
                "books": {"data": [book]},
                "tickers": {"result": {"list": [{"indexPrice": 100, "openInterest": 1}]}},
                "history": {"result": {"list": rates}},
                "orderbook": {"result": {"b": book["bids"], "a": book["asks"]}},
            }[path]
        return httpx.Response(200, json=data)

    # A failed refresh must not silently restore an earlier sample for this same hour.
    db.upsert_crypto_venue_metrics([venue(name=failed)])
    synchronize(
        db,
        httpx.Client(transport=httpx.MockTransport(handler)),
        test_settings,
        {"hourly"},
        now=T + timedelta(minutes=10),
    )
    result = snapshot(db, T + H)
    assert failed + ":HTTP_429" in result.degraded_components
    assert list(result.funding.weights.values()) == pytest.approx([1 / 3] * 3)
    assert result.funding.oi_btc == 3
    assert snapshot(db, T).funding.oi_btc == 10


def test_cftc_weekly(db, test_settings):
    from src.analytics.crypto_mechanical.sync import synchronize

    def handler(req):
        assert "133741" in req.url.params["$where"]
        return httpx.Response(
            200,
            json=[
                {
                    "report_date_as_yyyy_mm_dd": "2025-07-01",
                    "cftc_contract_market_code": "133741",
                    "lev_money_positions_long": 30,
                    "lev_money_positions_short": 12,
                }
            ],
        )

    now = datetime(2025, 7, 8, tzinfo=UTC)
    synchronize(
        db, httpx.Client(transport=httpx.MockTransport(handler)), test_settings, {"weekly"}, now=now
    )
    (r,) = db.query_pit("CFTC:TFF_FUT_133741", now)
    assert r.release_timestamp == datetime(2025, 7, 7, 19, 30, tzinfo=UTC)
    assert r.value == 18 and r.metadata["lev_money_short"] == 12


def test_realized_vol_and_returns(db):
    import math

    db.upsert_raw_series(
        [
            raw("MKT:ETHBTC", T.date() - i * D, T - i * D + H, 0.04 * math.exp(-0.002 * i))
            for i in range(1, 62)
        ]
    )
    r = snapshot(db, T).ethbtc_risk_appetite
    assert r.log_change_20d == pytest.approx(0.04)
    assert r.log_change_60d == pytest.approx(0.12)
    assert r.realized_vol_60d == pytest.approx(0)
    assert r.risk_appetite_tag == "ALT_RISK_ON_ROTATION"


def test_rollback(db, test_settings, tmp_path, monkeypatch):
    from src.analytics.crypto_mechanical.sync import synchronize

    path = tmp_path / "input.csv"
    path.write_text("ticker,observation_date,net_flow_usd\nTOTAL,2025-01-14,1\n")

    def fail(records):
        raise RuntimeError("storage failure")

    monkeypatch.setattr(db, "upsert_raw_series", fail)
    with pytest.raises(RuntimeError, match="storage failure"):
        synchronize(
            db,
            httpx.Client(transport=httpx.MockTransport(lambda _: pytest.fail())),
            test_settings,
            {"daily"},
            now=T,
            csv_only=True,
            etf_csv=path,
        )
    assert not db.query_crypto_etf_flows_pit(T)


def test_dated_sofr_backfill(db):
    d = T.date() - 14 * D
    db.upsert_raw_series(
        [
            raw("MKT:BTC", d, T - 13 * D, 100, quote_ccy="USD"),
            raw("NYFED:SOFR", d - D, T - 14 * D, 4),
            raw("NYFED:SOFR", T.date() - D, T - H, 9),
            raw("CME:BTC_FUT_202502", d, T, 101, expiry_date="2025-02-28", multiplier=5),
        ]
    )
    assert db.query_crypto_carry_inputs_pit(T)[0].sofr == 0.04


def test_unique_flip():
    legs = [
        Option(kind=kind, strike=k, iv=0.3, expiry=T + 365 * D, oi=1)
        for kind, k in (("C", 90), ("P", 110))
    ]
    result = gamma(legs, 100, T)
    assert 90 < result.deribit_gamma_flip < 110
    assert result.proxy == "CONVENTIONAL_CALL_POS_PUT_NEG_PROXY"


def test_migration_matches_offline_sql(db):
    from pathlib import Path

    from src.storage.db import SCHEMA_MECHANICAL_FLOWS_SQL_PATH

    schema = SCHEMA_MECHANICAL_FLOWS_SQL_PATH.read_text(encoding="utf8")
    assert schema.split("-- BEGIN RFC-002\n")[1].split("-- END RFC-002")[0] == Path(
        "docs/migrations/003_crypto_mechanical.sql"
    ).read_text(encoding="utf8")
    db.conn.execute("drop table crypto_venue_metrics;drop table crypto_etf_daily_flows")
    db.migrate_efficiency()
    old = set(db.list_tables())
    db.migrate_crypto_mechanical()
    assert set(db.list_tables()) == old | {"crypto_venue_metrics", "crypto_etf_daily_flows"}


def test_farside_complete_only():
    from src.analytics.crypto_mechanical.crypto_etf_flows import fetch_flows

    def handler(req):
        return httpx.Response(
            200,
            text="""<table><tr><th>Date</th><th>IBIT</th><th>FBTC</th><th>Total</th></tr>
        <tr><td>13 Jan 2025</td><td>10</td><td>(2.5)</td><td></td></tr>
        <tr><td>14 Jan 2025</td><td>10</td><td></td><td></td></tr>
        <tr><td>15 Jan 2025</td><td>10</td><td>10</td><td>19.9</td></tr></table>""",
        )

    rows = fetch_flows(httpx.Client(transport=httpx.MockTransport(handler)), T)
    assert [r.net_flow_usd for r in rows if r.ticker == "TOTAL"] == [7_500_000, 19_900_000]


def test_zero_net_and_negative_slope():
    end = date(2025, 1, 21)
    for net, label in [(0, "ZERO_FLOW"), (-1000, "BASIS_UNWIND_OUTFLOW")]:
        rows = [flow(end - i * D, net) for i in (6, 5, 4, 0)]
        result = etf_flow(end, -1, 100, rows, 0.07, -0.001)
        assert result.rho_carry is None and result.label == label


def test_mcp_read_view_and_business_error(db, monkeypatch):
    mcp, service = create_mcp_server(db=db)
    db.upsert_crypto_venue_metrics([venue()])

    def fail(cutoff):
        raise RuntimeError("PRIVATE_PATH")

    monkeypatch.setattr(db, "query_crypto_venue_metrics_pit", fail)
    with pytest.raises(ToolError) as err:
        asyncio.run(mcp.call_tool(TOOL, {"as_of_ts": T.isoformat()}))
    (log,) = db.query_mcp_audit_logs()
    assert log.request_args["status"] == "ERROR" and log.trace_id in str(err.value)
    assert "PRIVATE_PATH" not in str(err.value) + str(log)
    assert db.conn.execute("select count(*) from crypto_venue_metrics").fetchone() == (1,)


def test_snapshot_concurrent_revision(tmp_path, monkeypatch):
    from src.storage.db import MacroFlowDB

    path = tmp_path / "isolated.duckdb"
    with MacroFlowDB(path) as reader, MacroFlowDB(path) as writer:
        reader.init_schema()
        reader.upsert_crypto_venue_metrics([venue()])
        _, service = create_mcp_server(db=reader)
        original = reader.query_crypto_venue_metrics_pit

        def interleave(cutoff):
            out = original(cutoff)
            writer.upsert_raw_series([raw("MKT:ETHBTC", T.date() - D, T, 0.055)])
            return out

        monkeypatch.setattr(reader, "query_crypto_venue_metrics_pit", interleave)
        assert (
            service.get_btc_mechanical_snapshot(T.isoformat()).data["ethbtc_risk_appetite"]["ratio"]
            is None
        )
        assert (
            service.get_btc_mechanical_snapshot(T.isoformat()).data["ethbtc_risk_appetite"]["ratio"]
            == 0.055
        )


# B01. CME and leveraged-fund short changes must share the same dated USD spot.
B01_DAY = date(2025, 2, 11)
B01_CLOSE = datetime(2025, 2, 12, tzinfo=UTC)
B01_CUTOFF = datetime(2025, 2, 14, 20, 30, tzinfo=UTC)


def _seed_usd_window(db, *, quote="USDT", net=1000, change=2):
    d = B01_DAY
    db.upsert_raw_series(
        [
            raw("CFTC:TFF_FUT_133741", d - 7 * D, B01_CUTOFF - 7 * D, 999, lev_money_short=10),
            raw("CFTC:TFF_FUT_133741", d, B01_CUTOFF, 999, lev_money_short=10 + change),
            raw(
                "MKT:BTC",
                d,
                B01_CLOSE,
                100,
                provider="binance_vision",
                **({"quote_ccy": quote} if quote else {}),
            ),
            raw("CME:BTC_FUT_202503", d, B01_CLOSE, 99, expiry_date="2025-03-13", multiplier=5),
            raw("NYFED:SOFR", d - D, B01_CLOSE - H, 4),
        ]
    )
    db.upsert_crypto_etf_daily_flows([flow(d - i * D, net) for i in (0, 1, 4, 5, 6)])


def test_b01_non_parity_and_native_precedence(db):
    _seed_usd_window(db)
    db.upsert_raw_series([raw("FX:USDTUSD", B01_DAY, B01_CLOSE, 0.98, provider="coinbase")])
    fx = snapshot(db, B01_CUTOFF)
    expected = (99 - 98) / 98 * 365 / 30
    assert abs(fx.carry_basis.basis_ann - expected) < 1e-9
    assert abs(fx.carry_basis.spread - (expected - 0.04)) < 1e-9
    assert abs(fx.etf_flow.delta_short_usd - 980) < 1e-9
    assert abs(fx.etf_flow.rho_carry - 0.196) < 1e-9
    for value in (fx.carry_basis, fx.etf_flow):
        assert value.spot_usd == 98
        assert value.spot_audit.quote_ccy == "USDT"
        assert value.spot_audit.source == "MKT:BTC"
        assert value.spot_audit.provider == "binance_vision"
        assert value.spot_audit.fx_rate == 0.98
        assert value.spot_audit.fx_source == "FX:USDTUSD"
        assert value.spot_audit.fx_release_timestamp == B01_CLOSE
        assert value.spot_audit.conversion_method == "PIT_USDT_USD_FX"
    db.upsert_raw_series(
        [
            raw("MKT:BTC_USD", B01_DAY, B01_CUTOFF + H, 98, provider="coinbase", quote_ccy="USD"),
            raw("FX:USDTUSD", B01_DAY, B01_CUTOFF + H, 0.90),
        ]
    )
    assert snapshot(db, B01_CUTOFF) == fx
    native = snapshot(db, B01_CUTOFF + H)
    assert native.carry_basis.spread == fx.carry_basis.spread
    assert native.carry_basis.basis_ann == fx.carry_basis.basis_ann
    assert native.etf_flow.delta_short_usd == fx.etf_flow.delta_short_usd
    assert native.etf_flow.rho_carry == fx.etf_flow.rho_carry
    for value in (native.carry_basis, native.etf_flow):
        assert value.spot_usd == 98
        assert value.spot_audit.source == "MKT:BTC_USD"
        assert value.spot_audit.conversion_method == "NATIVE_USD"
        assert value.spot_audit.fx_rate is None


@pytest.mark.parametrize("ccy", ["USDT", None, "EUR"])
def test_b01_no_parity_or_previous_day_fallback(db, ccy):
    _seed_usd_window(db, quote=ccy)
    db.upsert_raw_series(
        [
            raw("MKT:BTC_USD", B01_DAY - D, B01_CLOSE - D, 99, quote_ccy="USD"),
            raw(
                "CME:BTC_FUT_202503",
                B01_DAY - D,
                B01_CLOSE - D,
                100,
                expiry_date="2025-03-13",
                multiplier=5,
            ),
            raw("FX:USDTUSD", B01_DAY - D, B01_CLOSE - D, 0.99),
            raw("FX:USDTUSD", B01_DAY, B01_CUTOFF + H, 0.98),
        ]
    )
    result = snapshot(db, B01_CUTOFF)
    assert result.carry_basis.day == B01_DAY
    assert result.carry_basis.basis_ann is None and result.carry_basis.spread is None
    assert result.etf_flow.delta_short_usd is None and result.etf_flow.rho_carry is None
    assert result.carry_basis.spot_usd is None and result.etf_flow.spot_usd is None
    assert "BTC_USD_SPOT:MISSING_FX_CONVERSION" in result.degraded_components
    later = snapshot(db, B01_CUTOFF + H)
    assert later.etf_flow.spot_usd == (98 if ccy == "USDT" else None)


def test_b01_visible_fx_revision_and_usd_fallback(db):
    _seed_usd_window(db)
    db.upsert_raw_series(
        [
            raw("FX:USDTUSD", B01_DAY, B01_CLOSE, 0.98),
            raw("FX:USDTUSD", B01_DAY, B01_CUTOFF + H, 0.94),
            raw("MKT:BTC", B01_DAY, B01_CUTOFF + 2 * H, 96, quote_ccy="USD", provider="coinbase"),
        ]
    )
    for offset, spot in enumerate((98, 94, 96)):
        cutoff = B01_CUTOFF + offset * H
        result = snapshot(db, cutoff)
        assert db.query_crypto_carry_inputs_pit(cutoff)[0].spot == spot
        assert result.etf_flow.spot_usd == result.carry_basis.spot_usd == spot
    assert result.etf_flow.spot_audit.conversion_method == "NATIVE_USD"
    assert result.etf_flow.spot_audit.quote_ccy == "USD"
    assert result.etf_flow.spot_audit.fx_rate is None


def test_b01_outflow_uses_converted_short_value(db):
    _seed_usd_window(db, net=-282, change=-1)
    db.upsert_raw_series([raw("FX:USDTUSD", B01_DAY, B01_CLOSE, 0.98)])
    result = snapshot(db, B01_CUTOFF)
    assert result.etf_flow.delta_short_usd == -490
    assert result.etf_flow.label == "DIRECTIONAL_CAPITULATION"


@pytest.mark.parametrize("prior,last", [(14, 16), (14, 15), (1, 15), (None, 16)])
def test_b01_cftc_report_calendar(db, prior, last):
    cutoff = datetime(2026, 12, 18, 20, 30, tzinfo=UTC)
    db.upsert_raw_series(
        [
            raw("CFTC:TFF_FUT_133741", date(2026, 12, i), cutoff, 0, lev_money_short=i)
            for i in (prior, last)
            if i
        ]
    )
    assert "CFTC:NON_TUESDAY_REPORT" not in snapshot(db, cutoff - H).degraded_components
    result = snapshot(db, cutoff)
    assert "CFTC:NON_TUESDAY_REPORT" in result.degraded_components
    assert result.etf_flow.rho_carry is None


@pytest.mark.parametrize("fallback", [True, False])
def test_b01_daily_sync_quotes_and_closed_utc(db, test_settings, fallback):
    from src.analytics.crypto_mechanical.sync import synchronize
    from src.config.series_registry import SERIES_REGISTRY

    starts = [int((B01_CLOSE - d).timestamp()) for d in (D, timedelta(0))]

    def handler(req):
        if "binance" in req.url.host:
            if fallback:
                return httpx.Response(403)
            return httpx.Response(
                200, json=[[s * 1000, 0, 0, 0, 100, 0, (s + 86400) * 1000 - 1] for s in starts]
            )
        if "coinbase" in req.url.host:
            product = req.url.path.split("/")[-2]
            price = {"BTC-USD": 98, "USDT-USD": 0.98, "ETH-BTC": 0.04}[product]
            assert req.url.params["granularity"] == "86400"
            return httpx.Response(200, json=[[s, 0, 0, 0, price, 10] for s in starts])
        return httpx.Response(403)

    report = synchronize(
        db,
        httpx.Client(transport=httpx.MockTransport(handler)),
        test_settings,
        {"daily"},
        start=B01_DAY,
        now=B01_CLOSE + H,
    )
    (legacy,) = db.query_pit("MKT:BTC", B01_CLOSE)
    assert legacy.value == (98 if fallback else 100)
    assert legacy.metadata["quote_ccy"] == ("USD" if fallback else "USDT")
    for sid, pair, value in (("MKT:BTC_USD", "BTC-USD", 98), ("FX:USDTUSD", "USDT-USD", 0.98)):
        assert SERIES_REGISTRY[sid].raw_code == pair
        (r,) = db.query_pit(sid, B01_CLOSE + 2 * D)
        assert r.observation_date == B01_DAY and r.release_timestamp == B01_CLOSE
        assert r.metadata["quote_ccy"] == "USD" and r.metadata["provider"] == "coinbase"
        assert r.value == value and not db.query_pit(sid, B01_CLOSE - timedelta(microseconds=1))
        assert sid + ":COINBASE_FALLBACK" not in report.degraded_components


def test_b01_cftc_without_cme_and_audited_output(db):
    d = B01_DAY
    db.upsert_raw_series(
        [
            raw("CFTC:TFF_FUT_133741", d - 7 * D, B01_CUTOFF - 7 * D, 0, lev_money_short=10),
            raw("CFTC:TFF_FUT_133741", d, B01_CUTOFF, 0, lev_money_short=12),
            raw("MKT:BTC", d, B01_CLOSE, 100, quote_ccy="USDT", provider="binance_vision"),
            raw("FX:USDTUSD", d, B01_CLOSE, 0.98, provider="coinbase"),
        ]
    )
    db.upsert_crypto_etf_daily_flows([flow(d - i * D) for i in (0, 1, 4, 5, 6)])
    _, service = create_mcp_server(db=db)
    data = service.get_btc_mechanical_snapshot(B01_CUTOFF.isoformat()).data
    assert data["carry_basis"]["basis_ann"] is None
    assert data["etf_flow"]["spot_usd"] == 98
    assert data["etf_flow"]["spot_audit"]["fx_provider"] == "coinbase"
    assert data["etf_flow"]["rho_carry"] == pytest.approx(0.196, abs=1e-9)
    assert "CFTC:NON_TUESDAY_REPORT" not in data["degraded_components"]
    assert "BTC_USD_SPOT:MISSING_FX_CONVERSION" not in data["degraded_components"]


@pytest.mark.parametrize("invalid", [0, -1, None])
def test_b01_invalid_latest_fx_cannot_revive_previous_value(db, invalid):
    _seed_usd_window(db)
    db.upsert_raw_series(
        [
            raw("FX:USDTUSD", B01_DAY, B01_CLOSE, 0.98),
            raw("FX:USDTUSD", B01_DAY, B01_CUTOFF, invalid),
        ]
    )
    result = snapshot(db, B01_CUTOFF)
    assert result.carry_basis.spot_usd is None and result.etf_flow.spot_usd is None
    assert result.carry_basis.spot_audit.conversion_method is None
    assert result.etf_flow.label == "UNAVAILABLE"
    assert "BTC_USD_SPOT:MISSING_FX_CONVERSION" in result.degraded_components


def test_b01_legacy_crypto_snapshot_omitted_fields():
    from src.analytics.crypto_mechanical.schemas import Carry, Etf

    assert Carry.model_validate({"basis_ann": 0.04, "spread": 0.01}).spot_audit is None
    assert Etf.model_validate({"delta_short_usd": 5, "rho_carry": 0.2}).spot_usd is None
