"""Offline unit tests for the US Eastern APScheduler job orchestrator."""

from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from src.config.settings import Settings
from src.ingestion.base import IngestionError
from src.scheduler.jobs import (
    _DB_WRITE_LOCK,
    ET_TZ,
    JOB_REGISTRY,
    build_scheduler,
    list_registered_jobs,
    run_job_once,
)
from src.storage.db import MacroFlowDB
from src.storage.models import FactsSnapshotRecord, RawSeriesRecord


@pytest.fixture(autouse=True)
def _clean_feishu_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("FEISHU_WEBHOOK_URL", "FEISHU_SIGNING_SECRET", "FEISHU_TIMEOUT_SECONDS"):
        monkeypatch.delenv(key, raising=False)


def test_scheduler_timezone_and_bootstrap_isolation(tmp_path: Path) -> None:
    jobs = list_registered_jobs(reference_time=datetime(2026, 12, 18, 12, 0, tzinfo=UTC))
    assert len(jobs) == 6
    for spec in jobs:
        assert spec.timezone == "America/New_York"
        assert spec.next_run_et is not None
        assert spec.next_run_utc is not None

    heavy_jobs = [j.job_id for j in jobs if j.runs_wild_bootstrap]
    assert heavy_jobs == ["sunday_offline_bootstrap"]
    for spec in jobs:
        if spec.job_id != "sunday_offline_bootstrap":
            assert spec.is_offline_heavy is False

    sched = build_scheduler(db_path=tmp_path / "sched.duckdb", background=True)
    assert str(sched.timezone) == str(ET_TZ)
    assert len(sched.get_jobs()) == 6


def test_all_jobs_dry_run_no_network_no_db_mutation(tmp_path: Path) -> None:
    db_file = tmp_path / "dry.duckdb"
    for job_id in JOB_REGISTRY:
        res = run_job_once(
            job_id,
            db_path=db_file,
            dry_run=True,
            settings=Settings(_env_file=None),
        )
        assert res.status == "DRY_RUN"
        assert res.dry_run is True
        assert res.rows_upserted == 0
        assert res.details["timezone"] == "America/New_York"
    assert not db_file.exists()


def test_single_job_manual_trigger_mocked(tmp_path: Path) -> None:
    db_file = tmp_path / "manual.duckdb"
    as_of = datetime(2026, 12, 18, 22, 30, tzinfo=UTC)
    sample_rec = RawSeriesRecord(
        series_id="NYFED:SOFR",
        source="NYFED",
        observation_date=date(2026, 12, 18),
        release_timestamp=datetime(2026, 12, 21, 13, 0, tzinfo=UTC),
        value=4.16,
    )
    mock_nyfed = MagicMock()
    mock_nyfed.fetch_reference_rate.return_value = [sample_rec]
    mock_fred = MagicMock()
    mock_fred.fetch_series.return_value = []

    res = run_job_once(
        "morning_rates_plumbing",
        db_path=db_file,
        dry_run=False,
        as_of_timestamp=as_of,
        settings=Settings(_env_file=None),
        ingestor_overrides={"nyfed": mock_nyfed, "fred": mock_fred},
    )
    assert res.status == "OK"
    assert res.runs_wild_bootstrap is False
    assert res.rows_upserted >= 1
    assert res.snapshot_id is not None

    # Sunday offline bootstrap invokes injected callable without touching daily paths
    mock_boot = MagicMock(return_value={"QQQ": {"status": "OK", "cv_95": 2.1}})
    res_sun = run_job_once(
        "sunday_offline_bootstrap",
        db_path=db_file,
        dry_run=False,
        as_of_timestamp=as_of,
        settings=Settings(_env_file=None),
        ingestor_overrides={"bootstrap_fn": mock_boot},
    )
    assert res_sun.status == "OK"
    assert res_sun.runs_wild_bootstrap is True
    assert res_sun.rows_upserted == 1
    mock_boot.assert_called_once()


# --- Feishu notification integration through the public run_job_once seam ---

SYNTHETIC_HOOK = (
    "https://open.feishu.cn/open-apis/bot/v2/hook/00000000-0000-0000-0000-000000000000"
)
SYNTHETIC_SECRET = "{{SECRET_CANARY_9z"
HOOK_TOKEN_FRAGMENT = "00000000-0000-0000-0000-000000000000"


class FeishuRecorder:
    def __init__(self, responder: Any = None) -> None:
        self.requests: list[httpx.Request] = []
        self._responder = responder or (
            lambda req: httpx.Response(200, json={"code": 0, "msg": "success"})
        )

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._responder(request)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler), trust_env=False)


def feishu_settings(tmp_path: Path, *, enabled: bool = True) -> Settings:
    return Settings(
        _env_file=None,
        FEISHU_WEBHOOK_URL=SYNTHETIC_HOOK if enabled else None,
        FEISHU_SIGNING_SECRET=SYNTHETIC_SECRET if enabled else None,
        FEISHU_TIMEOUT_SECONDS=3.0,
        FRED_API_KEY=None,
        CFTC_APP_TOKEN=None,
        MACROFLOW_DB_PATH=tmp_path / "notify.duckdb",
        MACROFLOW_PARQUET_DIR=tmp_path / "parquet",
    )


def post_close_overrides(*, ofr_error: str | None = None) -> dict[str, Any]:
    market = MagicMock()
    market.fetch_equity_daily.return_value = []
    market.fetch_btc_daily.return_value = []
    ofr = MagicMock()
    ofr.fetch_ofr_fsi.return_value = []
    ofr.fetch_fed_ebp.return_value = []
    if ofr_error is not None:
        ofr.fetch_ofr_fsi.side_effect = IngestionError(ofr_error)
    return {"market": market, "ofr": ofr}


def read_snapshot(db_file: Path, snapshot_id: str) -> FactsSnapshotRecord | None:
    with MacroFlowDB(db_file) as db:
        return db.get_facts_snapshot_by_id(snapshot_id)


def test_post_close_notification_sends_once_and_records_delivery(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db_file = tmp_path / "notify.duckdb"
    recorder = FeishuRecorder()
    client = recorder.client()
    caplog.set_level(logging.INFO)
    try:
        res = run_job_once(
            "post_close_market_criticality",
            db_path=db_file,
            settings=feishu_settings(tmp_path),
            ingestor_overrides=post_close_overrides(),
            feishu_client=client,
        )
    finally:
        client.close()
    assert res.status == "OK"
    assert res.snapshot_id is not None
    assert len(recorder.requests) == 1
    body = recorder.requests[0].content.decode("utf-8")
    assert res.snapshot_id in body
    assert "无历史基准" in body
    assert "MacroFlow 收盘事实摘要" in body
    assert "UTC" in body and ("EST" in body or "EDT" in body)
    assert SYNTHETIC_SECRET not in body
    assert HOOK_TOKEN_FRAGMENT not in body
    assert res.details["feishu_notification"]["status"] == "ACCEPTED"
    assert SYNTHETIC_SECRET not in json.dumps(res.details)
    assert "feishu_notification status=ACCEPTED" in caplog.text
    assert SYNTHETIC_SECRET not in caplog.text
    assert HOOK_TOKEN_FRAGMENT not in caplog.text
    record = read_snapshot(db_file, res.snapshot_id)
    assert record is not None


def test_post_close_change_section_compares_against_strictly_earlier_snapshot(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "change.duckdb"
    first_recorder = FeishuRecorder()
    client = first_recorder.client()
    try:
        first = run_job_once(
            "post_close_market_criticality",
            db_path=db_file,
            settings=feishu_settings(tmp_path),
            ingestor_overrides=post_close_overrides(),
            feishu_client=client,
        )
    finally:
        client.close()
    assert first.snapshot_id is not None
    record = read_snapshot(db_file, first.snapshot_id)
    assert record is not None
    current_status = record.payload["plumbing_status"]
    current_tags = dict(record.payload["cross_validation_tags"])
    previous_status = "AMBER" if current_status != "AMBER" else "RED"
    previous_tags = dict(current_tags)
    previous_tags["QQQ"] = (
        "FORCED_LIQUIDATION_EXHAUSTION"
        if current_tags.get("QQQ") != "FORCED_LIQUIDATION_EXHAUSTION"
        else "ORDERLY_REPRICING"
    )
    previous_payload = dict(record.payload)
    previous_payload["plumbing_status"] = previous_status
    previous_payload["cross_validation_tags"] = previous_tags
    previous_payload["snapshot_id"] = "snap_20260101T000000Z_deadbeef"
    previous_payload["as_of_timestamp"] = (
        record.as_of_timestamp - timedelta(hours=1)
    ).isoformat()
    with MacroFlowDB(db_file) as db:
        db.init_schema()
        db.conn.execute("DELETE FROM facts_snapshots")
        db.upsert_facts_snapshot(
            FactsSnapshotRecord(
                snapshot_id="snap_20260101T000000Z_deadbeef",
                as_of_timestamp=record.as_of_timestamp - timedelta(hours=1),
                regime_state=record.regime_state,
                regime_probs=record.regime_probs,
                plumbing_status=previous_status,
                payload=previous_payload,
            )
        )

    second_recorder = FeishuRecorder()
    client2 = second_recorder.client()
    try:
        second = run_job_once(
            "post_close_market_criticality",
            db_path=db_file,
            settings=feishu_settings(tmp_path),
            ingestor_overrides=post_close_overrides(),
            feishu_client=client2,
        )
    finally:
        client2.close()
    assert second.snapshot_id is not None
    assert len(second_recorder.requests) == 1
    body = second_recorder.requests[0].content.decode("utf-8")
    assert "较上一快照的变化" in body
    assert f"{previous_status} → {current_status}" in body
    assert "cross_validation_tags[QQQ]" in body
    assert second.snapshot_id in body


def test_only_approved_live_task_sends_zero_network_elsewhere(tmp_path: Path) -> None:
    db_file = tmp_path / "gates.duckdb"
    recorder = FeishuRecorder()
    client = recorder.client()
    try:
        morning_mock_nyfed = MagicMock()
        morning_mock_nyfed.fetch_reference_rate.return_value = []
        morning_mock_fred = MagicMock()
        morning_mock_fred.fetch_series.return_value = []
        res_morning = run_job_once(
            "morning_rates_plumbing",
            db_path=db_file,
            settings=feishu_settings(tmp_path),
            ingestor_overrides={"nyfed": morning_mock_nyfed, "fred": morning_mock_fred},
            feishu_client=client,
        )
        assert res_morning.status == "OK"
        assert "feishu_notification" not in res_morning.details
        assert len(recorder.requests) == 0

        res_dry = run_job_once(
            "post_close_market_criticality",
            db_path=tmp_path / "dry.duckdb",
            dry_run=True,
            settings=feishu_settings(tmp_path),
            feishu_client=client,
        )
        assert res_dry.status == "DRY_RUN"
        assert len(recorder.requests) == 0

        res_hist = run_job_once(
            "post_close_market_criticality",
            db_path=db_file,
            as_of_timestamp=datetime(2026, 12, 18, 22, 15, tzinfo=UTC),
            settings=feishu_settings(tmp_path),
            ingestor_overrides=post_close_overrides(),
            feishu_client=client,
        )
        assert res_hist.details["feishu_notification"]["status"] == "SKIPPED"
        assert res_hist.details["feishu_notification"]["reason_code"] == "explicit_as_of"
        assert len(recorder.requests) == 0

        mock_boot = MagicMock(return_value={})
        res_sun = run_job_once(
            "sunday_offline_bootstrap",
            db_path=db_file,
            settings=feishu_settings(tmp_path),
            ingestor_overrides={"bootstrap_fn": mock_boot},
            feishu_client=client,
        )
        assert res_sun.status == "OK"
        assert "feishu_notification" not in res_sun.details
        assert len(recorder.requests) == 0

        failing_market = MagicMock()
        failing_market.fetch_equity_daily.side_effect = RuntimeError("boom")
        res_failed = run_job_once(
            "post_close_market_criticality",
            db_path=db_file,
            settings=feishu_settings(tmp_path),
            ingestor_overrides={"market": failing_market, "ofr": MagicMock()},
            feishu_client=client,
        )
        assert res_failed.status == "FAILED"
        assert len(recorder.requests) == 0
    finally:
        client.close()


def test_unconfigured_or_unapproved_never_reads_previous_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "noprev.duckdb"
    calls: list[int] = []
    real_list = MacroFlowDB.list_facts_snapshots

    def forbidden(self: MacroFlowDB, *, limit: int = 30) -> list[dict[str, Any]]:
        calls.append(limit)
        raise AssertionError("previous-state read must not happen")

    monkeypatch.setattr(MacroFlowDB, "list_facts_snapshots", forbidden)
    recorder = FeishuRecorder()
    client = recorder.client()
    try:
        res_disabled = run_job_once(
            "post_close_market_criticality",
            db_path=db_file,
            settings=feishu_settings(tmp_path, enabled=False),
            ingestor_overrides=post_close_overrides(),
            feishu_client=client,
        )
        assert res_disabled.status == "OK"
        assert res_disabled.details["feishu_notification"]["status"] == "DISABLED"
        assert len(recorder.requests) == 0

        morning_nyfed = MagicMock()
        morning_nyfed.fetch_reference_rate.return_value = []
        morning_fred = MagicMock()
        morning_fred.fetch_series.return_value = []
        res_morning = run_job_once(
            "morning_rates_plumbing",
            db_path=db_file,
            settings=feishu_settings(tmp_path),
            ingestor_overrides={"nyfed": morning_nyfed, "fred": morning_fred},
            feishu_client=client,
        )
        assert res_morning.status == "OK"
        assert len(recorder.requests) == 0

        res_hist = run_job_once(
            "post_close_market_criticality",
            db_path=db_file,
            as_of_timestamp=datetime(2026, 12, 18, 22, 15, tzinfo=UTC),
            settings=feishu_settings(tmp_path),
            ingestor_overrides=post_close_overrides(),
            feishu_client=client,
        )
        assert res_hist.details["feishu_notification"]["status"] == "SKIPPED"
        assert res_hist.details["feishu_notification"]["reason_code"] == "explicit_as_of"
        assert len(recorder.requests) == 0
    finally:
        client.close()
    assert calls == []

    def spy(self: MacroFlowDB, *, limit: int = 30) -> list[dict[str, Any]]:
        calls.append(limit)
        return real_list(self, limit=limit)

    monkeypatch.setattr(MacroFlowDB, "list_facts_snapshots", spy)
    recorder2 = FeishuRecorder()
    client2 = recorder2.client()
    try:
        res_live = run_job_once(
            "post_close_market_criticality",
            db_path=db_file,
            settings=feishu_settings(tmp_path),
            ingestor_overrides=post_close_overrides(),
            feishu_client=client2,
        )
    finally:
        client2.close()
    assert res_live.details["feishu_notification"]["status"] == "ACCEPTED"
    assert res_live.details["feishu_notification"]["reason_code"] == "provider_accepted"
    assert calls == [30]


def test_http_send_does_not_hold_write_lock_or_db_connection(tmp_path: Path) -> None:
    db_file = tmp_path / "lock.duckdb"
    outcome: dict[str, Any] = {"acquired": False}

    def responder(request: httpx.Request) -> httpx.Response:
        def probe() -> None:
            with _DB_WRITE_LOCK:
                with MacroFlowDB(db_file) as db:
                    db.upsert_raw_series(
                        [
                            RawSeriesRecord(
                                series_id="MKT:SPY",
                                source="MARKET",
                                observation_date=date(2026, 12, 18),
                                release_timestamp=datetime(2026, 12, 18, 21, 0, tzinfo=UTC),
                                value=1.0,
                            )
                        ]
                    )
                outcome["acquired"] = True

        thread = threading.Thread(target=probe)
        thread.start()
        thread.join(timeout=5.0)
        return httpx.Response(200, json={"code": 0, "msg": "success"})

    recorder = FeishuRecorder(responder)
    client = recorder.client()
    try:
        res = run_job_once(
            "post_close_market_criticality",
            db_path=db_file,
            settings=feishu_settings(tmp_path),
            ingestor_overrides=post_close_overrides(),
            feishu_client=client,
        )
    finally:
        client.close()
    assert res.status == "OK"
    assert len(recorder.requests) == 1
    assert outcome["acquired"] is True
    assert res.details["feishu_notification"]["status"] == "ACCEPTED"


def test_delivery_failure_does_not_alter_snapshot_or_compute_status(tmp_path: Path) -> None:
    def state_fields(db_file: Path, snapshot_id: str) -> dict[str, Any]:
        record = read_snapshot(db_file, snapshot_id)
        assert record is not None
        return {
            "plumbing_status": record.payload["plumbing_status"],
            "regime_state": record.payload["regime"]["regime_state"],
            "cross_validation_tags": record.payload["cross_validation_tags"],
            "warning_count": len(record.payload["data_freshness_warnings"]),
        }

    ok_db = tmp_path / "ok.duckdb"
    ok_recorder = FeishuRecorder()
    ok_client = ok_recorder.client()
    try:
        res_ok = run_job_once(
            "post_close_market_criticality",
            db_path=ok_db,
            settings=feishu_settings(tmp_path),
            ingestor_overrides=post_close_overrides(),
            feishu_client=ok_client,
        )
    finally:
        ok_client.close()

    def timeout_responder(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout-canary")

    fail_db = tmp_path / "fail.duckdb"
    fail_recorder = FeishuRecorder(timeout_responder)
    fail_client = fail_recorder.client()
    try:
        res_fail = run_job_once(
            "post_close_market_criticality",
            db_path=fail_db,
            settings=feishu_settings(tmp_path),
            ingestor_overrides=post_close_overrides(),
            feishu_client=fail_client,
        )
    finally:
        fail_client.close()

    assert res_ok.status == res_fail.status == "OK"
    assert res_ok.snapshot_id is not None and res_fail.snapshot_id is not None
    assert state_fields(ok_db, res_ok.snapshot_id) == state_fields(fail_db, res_fail.snapshot_id)
    assert res_ok.details["feishu_notification"]["status"] == "ACCEPTED"
    assert res_fail.details["feishu_notification"]["status"] == "UNKNOWN"
    assert "timeout-canary" not in json.dumps(res_fail.details)


def test_partial_warning_propagates_and_free_text_warning_not_sent(tmp_path: Path) -> None:
    db_file = tmp_path / "partial.duckdb"
    recorder = FeishuRecorder()
    client = recorder.client()
    try:
        res = run_job_once(
            "post_close_market_criticality",
            db_path=db_file,
            settings=feishu_settings(tmp_path),
            ingestor_overrides=post_close_overrides(ofr_error="CANARY_INGESTION_ERROR_TEXT"),
            feishu_client=client,
        )
    finally:
        client.close()
    assert res.status == "PARTIAL_WARNING"
    assert any("CANARY_INGESTION_ERROR_TEXT" in warning for warning in res.warnings)
    assert len(recorder.requests) == 1
    body = recorder.requests[0].content.decode("utf-8")
    assert "PARTIAL_WARNING" in body
    assert "CANARY_INGESTION_ERROR_TEXT" not in body
    assert res.details["feishu_notification"]["status"] == "ACCEPTED"


def test_precise_snapshot_used_even_when_newer_latest_row_exists(tmp_path: Path) -> None:
    db_file = tmp_path / "precise.duckdb"
    seed_client_recorder = FeishuRecorder()
    seed_client = seed_client_recorder.client()
    try:
        seed = run_job_once(
            "post_close_market_criticality",
            db_path=db_file,
            settings=feishu_settings(tmp_path, enabled=False),
            ingestor_overrides=post_close_overrides(),
            feishu_client=seed_client,
        )
    finally:
        seed_client.close()
    assert seed.snapshot_id is not None
    record = read_snapshot(db_file, seed.snapshot_id)
    assert record is not None
    future_id = "snap_20991231T235959Z_aaaaaaaa"
    future_payload = dict(record.payload)
    future_payload["snapshot_id"] = future_id
    future_payload["as_of_timestamp"] = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    future_payload["plumbing_status"] = "AMBER" if record.payload["plumbing_status"] != "AMBER" else "RED"
    future_payload["cross_validation_tags"] = {"QQQ": "FORCED_LIQUIDATION_EXHAUSTION"}
    with MacroFlowDB(db_file) as db:
        db.init_schema()
        db.conn.execute("DELETE FROM facts_snapshots")
        db.upsert_facts_snapshot(
            FactsSnapshotRecord(
                snapshot_id=future_id,
                as_of_timestamp=datetime.now(UTC) + timedelta(days=1),
                regime_state=record.regime_state,
                regime_probs=record.regime_probs,
                plumbing_status=future_payload["plumbing_status"],
                payload=future_payload,
            )
        )
        latest = db.get_latest_facts_snapshot()
        assert latest is not None and latest.snapshot_id == future_id

    recorder = FeishuRecorder()
    client = recorder.client()
    try:
        res = run_job_once(
            "post_close_market_criticality",
            db_path=db_file,
            settings=feishu_settings(tmp_path),
            ingestor_overrides=post_close_overrides(),
            feishu_client=client,
        )
    finally:
        client.close()
    assert res.snapshot_id is not None and res.snapshot_id != future_id
    assert len(recorder.requests) == 1
    body = recorder.requests[0].content.decode("utf-8")
    assert res.snapshot_id in body
    assert future_id not in body
    assert "无历史基准" in body
    assert "FORCED_LIQUIDATION_EXHAUSTION" not in body
