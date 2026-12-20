"""APScheduler 3.x US Eastern (America/New_York) operational rhythm orchestrator.

Hard isolation contract:
- Daily/weekly operational jobs NEVER run Wild Bootstrap online.
- ONLY ``sunday_offline_bootstrap`` invokes ``run_weekly_bootstrap_calibration()``.
- All jobs share a single DuckDB write lock and run with ``max_instances=1``,
  ``coalesce=True``, ``misfire_grace_time=1800``.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import httpx
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.schedulers.base import BaseScheduler
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from pydantic import BaseModel, Field

from src.analytics.backfill import run_weekly_bootstrap_calibration
from src.analytics.snapshot import build_facts_payload
from src.config.settings import Settings
from src.ingestion.adapters.market_prices import MarketPricesAdapter
from src.ingestion.base import IngestionError
from src.ingestion.cftc_soda import CftcSodaIngestor
from src.ingestion.fred_alfred import FredAlfredIngestor
from src.ingestion.nyfed_markets import NyFedMarketsIngestor
from src.ingestion.ofr_fed_ebp import OfrFedEbpIngestor
from src.ingestion.treasury_fiscal import TreasuryFiscalIngestor
from src.notifications.feishu import (
    FeishuDeliveryResult,
    NotificationFactsDTO,
    capture_previous_public_state,
    log_delivery,
    project_snapshot_record,
    send_feishu_notification,
)
from src.storage.db import MacroFlowDB
from src.storage.models import ensure_utc_timestamp

ET_TZ = ZoneInfo("America/New_York")
DEFAULT_MISFIRE_GRACE_TIME_S = 1800
_DB_WRITE_LOCK = threading.RLock()
_FEISHU_NOTIFY_JOB_ID = "post_close_market_criticality"
_LOGGER = logging.getLogger("src.scheduler.jobs")
_CFTC_TRACKED_CODES = ("043602", "13874A", "097741", "099741")
_FRED_DAILY_RATES_CODES = ("IORB", "SOFR", "EFFR", "DGS10", "DGS2", "T10Y2Y", "T10YIE", "BAMLH0A0HYM2", "BAA10Y")
_FRED_H41_CODES = ("WALCL", "WDTGAL", "WRESBAL", "RRPONTSYD")


class ScheduledJobSpec(BaseModel):
    """Metadata and Cron definition for one US Eastern scheduled job."""

    job_id: str
    description: str
    day_of_week: str
    hour: int = Field(ge=0, le=23)
    minute: int = Field(ge=0, le=59)
    timezone: str = "America/New_York"
    is_offline_heavy: bool = False
    runs_wild_bootstrap: bool = False
    rebuilds_snapshot: bool = True
    next_run_et: str | None = None
    next_run_utc: str | None = None


class JobExecutionResult(BaseModel):
    """Structured outcome returned by ``run_job_once``."""

    job_id: str
    status: Literal["DRY_RUN", "OK", "PARTIAL_WARNING", "FAILED"]
    dry_run: bool
    started_at_utc: datetime
    finished_at_utc: datetime
    elapsed_s: float
    rows_upserted: int = 0
    snapshot_id: str | None = None
    runs_wild_bootstrap: bool = False
    details: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


JOB_REGISTRY: dict[str, ScheduledJobSpec] = {
    "morning_rates_plumbing": ScheduledJobSpec(
        job_id="morning_rates_plumbing",
        description="Fetch NY Fed reference rates (SOFR/EFFR/TGCR/BGCR) and FRED daily rates; rebuild snapshot.",
        day_of_week="mon-fri",
        hour=8,
        minute=30,
        is_offline_heavy=False,
        runs_wild_bootstrap=False,
        rebuilds_snapshot=True,
    ),
    "afternoon_srf_rrp": ScheduledJobSpec(
        job_id="afternoon_srf_rrp",
        description="Fetch NY Fed SRF/ON RRP operations and Treasury DTS/auctions; rebuild snapshot & check kill-switches.",
        day_of_week="mon-fri",
        hour=14,
        minute=15,
        is_offline_heavy=False,
        runs_wild_bootstrap=False,
        rebuilds_snapshot=True,
    ),
    "post_close_market_criticality": ScheduledJobSpec(
        job_id="post_close_market_criticality",
        description="Fetch daily equity/BTC closes, OFR FSI & Fed EBP; run incremental BSADF (cached CV only), LPPLS, HMM & snapshot export.",
        day_of_week="mon-fri",
        hour=17,
        minute=15,
        is_offline_heavy=False,
        runs_wild_bootstrap=False,
        rebuilds_snapshot=True,
    ),
    "thursday_h41_liquidity": ScheduledJobSpec(
        job_id="thursday_h41_liquidity",
        description="Post-H.4.1 release fetch (WALCL/WDTGAL/WRESBAL/RRPONTSYD) with strict Wednesday alignment; rebuild snapshot.",
        day_of_week="thu",
        hour=17,
        minute=0,
        is_offline_heavy=False,
        runs_wild_bootstrap=False,
        rebuilds_snapshot=True,
    ),
    "friday_cftc_positioning": ScheduledJobSpec(
        job_id="friday_cftc_positioning",
        description="Post-15:30 ET CFTC TFF positioning fetch (futures & combined); update crowding percentiles & snapshot.",
        day_of_week="fri",
        hour=16,
        minute=0,
        is_offline_heavy=False,
        runs_wild_bootstrap=False,
        rebuilds_snapshot=True,
    ),
    "sunday_offline_bootstrap": ScheduledJobSpec(
        job_id="sunday_offline_bootstrap",
        description="Weekly offline Wild Bootstrap calibration updating bsadf_critical_values (4 assets + deanchor track).",
        day_of_week="sun",
        hour=2,
        minute=0,
        is_offline_heavy=True,
        runs_wild_bootstrap=True,
        rebuilds_snapshot=False,
    ),
}


def _make_trigger(spec: ScheduledJobSpec) -> CronTrigger:
    return CronTrigger(
        day_of_week=spec.day_of_week,
        hour=spec.hour,
        minute=spec.minute,
        timezone=ET_TZ,
    )


def list_registered_jobs(
    *,
    reference_time: datetime | None = None,
) -> list[ScheduledJobSpec]:
    """Return all registered US Eastern jobs populated with their next ET/UTC fire times."""
    ref_utc = ensure_utc_timestamp(reference_time) if reference_time is not None else datetime.now(UTC)
    ref_et = ref_utc.astimezone(ET_TZ)
    out: list[ScheduledJobSpec] = []
    for spec in JOB_REGISTRY.values():
        trigger = _make_trigger(spec)
        nxt = trigger.get_next_fire_time(None, ref_et)
        out.append(
            spec.model_copy(
                update={
                    "next_run_et": nxt.astimezone(ET_TZ).isoformat() if nxt is not None else None,
                    "next_run_utc": nxt.astimezone(UTC).isoformat() if nxt is not None else None,
                }
            )
        )
    return out


def _resolve_ingestor(
    key: str,
    overrides: Mapping[str, Any] | None,
    factory: Callable[[], Any],
) -> tuple[Any, bool]:
    if overrides is not None and key in overrides:
        return overrides[key], False
    return factory(), True


def _run_morning_rates_plumbing(
    db: MacroFlowDB,
    cfg: Settings,
    as_of_utc: datetime,
    overrides: Mapping[str, Any] | None,
    *,
    snapshot_export_path: Path | None,
) -> tuple[int, str | None, dict[str, Any], list[str]]:
    rows = 0
    warnings: list[str] = []
    details: dict[str, Any] = {}
    end_dt = as_of_utc.date()
    start_dt = end_dt - timedelta(days=30)

    nyfed, owns_nyfed = _resolve_ingestor("nyfed", overrides, lambda: NyFedMarketsIngestor(cfg))
    try:
        for rate in ("sofr", "effr", "tgcr", "bgcr"):
            try:
                recs = nyfed.fetch_reference_rate(rate, last_n=30)
                cnt = db.upsert_raw_series(recs)
                rows += cnt
                details[f"nyfed_{rate}"] = cnt
            except IngestionError as exc:
                warnings.append(f"nyfed_{rate}: {exc}")
    finally:
        if owns_nyfed:
            nyfed.close()

    if cfg.fred_api_key or (overrides is not None and "fred" in overrides):
        fred, owns_fred = _resolve_ingestor("fred", overrides, lambda: FredAlfredIngestor(cfg))
        try:
            for code in _FRED_DAILY_RATES_CODES:
                try:
                    recs = fred.fetch_series(code, observation_start=start_dt, observation_end=end_dt)
                    cnt = db.upsert_raw_series(recs)
                    rows += cnt
                    details[f"fred_{code.lower()}"] = cnt
                except IngestionError as exc:
                    warnings.append(f"fred_{code}: {exc}")
        finally:
            if owns_fred:
                fred.close()
    else:
        warnings.append("FRED_API_KEY not configured; skipped FRED daily rates")

    snap = build_facts_payload(db, as_of_utc, persist=True, export_json_path=snapshot_export_path)
    return rows, snap.snapshot_id, details, warnings


def _run_afternoon_srf_rrp(
    db: MacroFlowDB,
    cfg: Settings,
    as_of_utc: datetime,
    overrides: Mapping[str, Any] | None,
    *,
    snapshot_export_path: Path | None,
) -> tuple[int, str | None, dict[str, Any], list[str]]:
    rows = 0
    warnings: list[str] = []
    details: dict[str, Any] = {}
    end_dt = as_of_utc.date()
    start_dt = end_dt - timedelta(days=45)

    nyfed, owns_nyfed = _resolve_ingestor("nyfed", overrides, lambda: NyFedMarketsIngestor(cfg))
    try:
        try:
            recs = nyfed.fetch_repo_operations_range(start_dt, end_dt)
            cnt = db.upsert_raw_series(recs)
            rows += cnt
            details["nyfed_repo_ops"] = cnt
        except IngestionError as exc:
            warnings.append(f"nyfed_repo_ops: {exc}")
    finally:
        if owns_nyfed:
            nyfed.close()

    treasury, owns_trs = _resolve_ingestor(
        "treasury", overrides, lambda: TreasuryFiscalIngestor(cfg, max_pages=30)
    )
    try:
        try:
            dts = treasury.fetch_dts_tga(start_date=start_dt, end_date=end_dt)
            cnt = db.upsert_raw_series(dts)
            rows += cnt
            details["treasury_dts"] = cnt
        except IngestionError as exc:
            warnings.append(f"treasury_dts: {exc}")
        try:
            auctions = treasury.fetch_auctions(start_date=start_dt, end_date=end_dt)
            cnt = db.upsert_raw_series(auctions)
            rows += cnt
            details["treasury_auctions"] = cnt
        except IngestionError as exc:
            warnings.append(f"treasury_auctions: {exc}")
    finally:
        if owns_trs:
            treasury.close()

    snap = build_facts_payload(db, as_of_utc, persist=True, export_json_path=snapshot_export_path)
    details["kill_switches_triggered"] = bool(
        snap.risk_controls.any_kill_switch_triggered if snap.risk_controls is not None else False
    )
    return rows, snap.snapshot_id, details, warnings


def _run_post_close_market_criticality(
    db: MacroFlowDB,
    cfg: Settings,
    as_of_utc: datetime,
    overrides: Mapping[str, Any] | None,
    *,
    snapshot_export_path: Path | None,
) -> tuple[int, str | None, dict[str, Any], list[str]]:
    rows = 0
    warnings: list[str] = []
    details: dict[str, Any] = {}
    end_dt = as_of_utc.date()
    start_dt = end_dt - timedelta(days=30)

    mkt, owns_mkt = _resolve_ingestor("market", overrides, lambda: MarketPricesAdapter(cfg))
    try:
        for sym in ("QQQ", "GLD", "SPY", "TLT"):
            try:
                recs = mkt.fetch_equity_daily(sym, start_dt, end_dt)
                cnt = db.upsert_raw_series(recs)
                rows += cnt
                details[f"mkt_{sym.lower()}"] = cnt
            except IngestionError as exc:
                warnings.append(f"mkt_{sym}: {exc}")
        try:
            btc = mkt.fetch_btc_daily(start_dt, end_dt, now_utc=as_of_utc)
            cnt = db.upsert_raw_series(btc)
            rows += cnt
            details["mkt_btc"] = cnt
        except IngestionError as exc:
            warnings.append(f"mkt_btc: {exc}")
    finally:
        if owns_mkt:
            mkt.close()

    ofr, owns_ofr = _resolve_ingestor("ofr", overrides, lambda: OfrFedEbpIngestor(cfg))
    try:
        for name, fn in (
            ("ofr_fsi", ofr.fetch_ofr_fsi),
            ("fed_ebp", ofr.fetch_fed_ebp),
        ):
            try:
                recs = [r for r in fn() if r.observation_date >= start_dt]
                cnt = db.upsert_raw_series(recs)
                rows += cnt
                details[name] = cnt
            except IngestionError as exc:
                warnings.append(f"{name}: {exc}")
    finally:
        if owns_ofr:
            ofr.close()

    # Daily snapshot strictly reads cached bsadf_critical_values (ZERO online bootstrap)
    export_path = snapshot_export_path or (cfg.db_path.parent / "snapshots" / "facts_payload.json")
    snap = build_facts_payload(db, as_of_utc, persist=True, export_json_path=export_path)
    details["snapshot_export_path"] = str(export_path)
    details["regime_source"] = snap.regime.source
    details["regime_state"] = snap.regime.regime_state
    return rows, snap.snapshot_id, details, warnings


def _run_thursday_h41_liquidity(
    db: MacroFlowDB,
    cfg: Settings,
    as_of_utc: datetime,
    overrides: Mapping[str, Any] | None,
    *,
    snapshot_export_path: Path | None,
) -> tuple[int, str | None, dict[str, Any], list[str]]:
    rows = 0
    warnings: list[str] = []
    details: dict[str, Any] = {}
    end_dt = as_of_utc.date()
    start_dt = end_dt - timedelta(days=90)

    if cfg.fred_api_key or (overrides is not None and "fred" in overrides):
        fred, owns_fred = _resolve_ingestor("fred", overrides, lambda: FredAlfredIngestor(cfg))
        try:
            for code in _FRED_H41_CODES:
                try:
                    recs = fred.fetch_series(
                        code,
                        observation_start=start_dt,
                        observation_end=end_dt,
                        for_net_liquidity=(code != "WRESBAL"),
                    )
                    cnt = db.upsert_raw_series(recs)
                    rows += cnt
                    details[f"fred_{code.lower()}"] = cnt
                except IngestionError as exc:
                    warnings.append(f"fred_{code}: {exc}")
        finally:
            if owns_fred:
                fred.close()
    else:
        warnings.append("FRED_API_KEY not configured; skipped H.4.1 fetch")

    aligned = db.query_wednesday_net_liquidity_alignment(as_of_utc)
    details["wednesday_aligned_points"] = len(aligned)
    snap = build_facts_payload(db, as_of_utc, persist=True, export_json_path=snapshot_export_path)
    return rows, snap.snapshot_id, details, warnings


def _run_friday_cftc_positioning(
    db: MacroFlowDB,
    cfg: Settings,
    as_of_utc: datetime,
    overrides: Mapping[str, Any] | None,
    *,
    snapshot_export_path: Path | None,
) -> tuple[int, str | None, dict[str, Any], list[str]]:
    rows = 0
    warnings: list[str] = []
    details: dict[str, Any] = {}
    end_dt = as_of_utc.date()
    start_dt = end_dt - timedelta(days=60)

    cftc, owns_cftc = _resolve_ingestor("cftc", overrides, lambda: CftcSodaIngestor(cfg, max_pages=20))
    try:
        for dataset_key in ("tff_futures", "tff_combined"):
            try:
                recs = cftc.fetch_dataset(
                    dataset_key,
                    start_date=start_dt,
                    end_date=end_dt,
                    contract_codes=_CFTC_TRACKED_CODES,
                )
                cnt = db.upsert_raw_series(recs)
                rows += cnt
                details[f"cftc_{dataset_key}"] = cnt
            except IngestionError as exc:
                warnings.append(f"cftc_{dataset_key}: {exc}")
    finally:
        if owns_cftc:
            cftc.close()

    snap = build_facts_payload(db, as_of_utc, persist=True, export_json_path=snapshot_export_path)
    return rows, snap.snapshot_id, details, warnings


def _run_sunday_offline_bootstrap(
    db: MacroFlowDB,
    cfg: Settings,
    as_of_utc: datetime,
    overrides: Mapping[str, Any] | None,
    *,
    snapshot_export_path: Path | None = None,
) -> tuple[int, str | None, dict[str, Any], list[str]]:
    del snapshot_export_path
    cal_fn = (
        overrides["bootstrap_fn"]
        if overrides is not None and "bootstrap_fn" in overrides
        else run_weekly_bootstrap_calibration
    )
    cal_results = cal_fn(db, as_of_date=as_of_utc.date())
    ok_count = sum(1 for item in cal_results.values() if isinstance(item, dict) and item.get("status") == "OK")
    parquet_exported: str | None = None
    if cfg.parquet_dir:
        out_path = cfg.parquet_dir / "bsadf_critical_values.parquet"
        db.export_table_to_parquet("bsadf_critical_values", out_path)
        parquet_exported = str(out_path)
    return ok_count, None, {"calibration": cal_results, "parquet_export": parquet_exported}, []


_JOB_HANDLERS: dict[str, Callable[..., tuple[int, str | None, dict[str, Any], list[str]]]] = {
    "morning_rates_plumbing": _run_morning_rates_plumbing,
    "afternoon_srf_rrp": _run_afternoon_srf_rrp,
    "post_close_market_criticality": _run_post_close_market_criticality,
    "thursday_h41_liquidity": _run_thursday_h41_liquidity,
    "friday_cftc_positioning": _run_friday_cftc_positioning,
    "sunday_offline_bootstrap": _run_sunday_offline_bootstrap,
}


def run_job_once(
    job_id: str,
    *,
    db_path: Path | None = None,
    dry_run: bool = False,
    as_of_timestamp: datetime | None = None,
    ingestor_overrides: Mapping[str, Any] | None = None,
    settings: Settings | None = None,
    snapshot_export_path: Path | None = None,
    feishu_client: httpx.Client | None = None,
) -> JobExecutionResult:
    """Execute one scheduled job synchronously with thread-safe DuckDB locking."""
    if job_id not in JOB_REGISTRY:
        raise ValueError(f"Unknown job_id {job_id!r}; expected one of {sorted(JOB_REGISTRY)}")

    spec = JOB_REGISTRY[job_id]
    started = datetime.now(UTC)
    as_of_utc = ensure_utc_timestamp(as_of_timestamp) if as_of_timestamp is not None else started
    cfg = settings or Settings()
    effective_db_path = Path(db_path) if db_path is not None else cfg.db_path
    cfg = cfg.model_copy(update={"db_path": effective_db_path})

    if dry_run:
        trigger = _make_trigger(spec)
        nxt = trigger.get_next_fire_time(None, as_of_utc.astimezone(ET_TZ))
        finished = datetime.now(UTC)
        return JobExecutionResult(
            job_id=job_id,
            status="DRY_RUN",
            dry_run=True,
            started_at_utc=started,
            finished_at_utc=finished,
            elapsed_s=round((finished - started).total_seconds(), 4),
            runs_wild_bootstrap=spec.runs_wild_bootstrap,
            details={
                "db_path": str(effective_db_path),
                "as_of_utc": as_of_utc.isoformat(),
                "timezone": spec.timezone,
                "is_offline_heavy": spec.is_offline_heavy,
                "rebuilds_snapshot": spec.rebuilds_snapshot,
                "next_run_et": nxt.astimezone(ET_TZ).isoformat() if nxt is not None else None,
            },
        )

    handler = _JOB_HANDLERS[job_id]
    eligible_job = job_id == _FEISHU_NOTIFY_JOB_ID
    notify_enabled = (
        cfg.feishu_webhook_url is not None and cfg.feishu_signing_secret is not None
    )
    capture_previous = eligible_job and notify_enabled and as_of_timestamp is None
    previous_dto: NotificationFactsDTO | None = None
    current_dto: NotificationFactsDTO | None = None
    notification_skip_reason: str | None = None
    t0 = time.perf_counter()
    try:
        with _DB_WRITE_LOCK:
            with MacroFlowDB(effective_db_path) as db:
                db.init_schema()
                if capture_previous:
                    try:
                        previous_dto = capture_previous_public_state(
                            db, before_as_of=as_of_utc
                        )
                    except Exception as exc:
                        previous_dto = None
                        _LOGGER.warning(
                            "feishu_previous_state_unavailable error_type=%s",
                            type(exc).__name__,
                        )
                rows, snap_id, details, warnings = handler(
                    db,
                    cfg,
                    as_of_utc,
                    ingestor_overrides,
                    snapshot_export_path=snapshot_export_path,
                )
                if capture_previous and snap_id is not None:
                    try:
                        record = db.get_facts_snapshot_by_id(snap_id)
                        if record is None:
                            notification_skip_reason = "snapshot_missing"
                        else:
                            current_dto = project_snapshot_record(record)
                    except Exception as exc:
                        notification_skip_reason = "projection_error"
                        _LOGGER.warning(
                            "feishu_notification_projection_failed error_type=%s",
                            type(exc).__name__,
                        )
        status: Literal["OK", "PARTIAL_WARNING"] = "PARTIAL_WARNING" if warnings else "OK"
        if eligible_job:
            if notification_skip_reason is not None:
                delivery = FeishuDeliveryResult(
                    status="SKIPPED", reason_code=notification_skip_reason
                )
                log_delivery(delivery, snapshot_id=snap_id)
            elif not notify_enabled:
                delivery = FeishuDeliveryResult(
                    status="DISABLED", reason_code="not_configured"
                )
                log_delivery(delivery, snapshot_id=snap_id)
            elif as_of_timestamp is not None:
                delivery = FeishuDeliveryResult(
                    status="SKIPPED", reason_code="explicit_as_of"
                )
                log_delivery(delivery, snapshot_id=snap_id)
            elif current_dto is None:
                delivery = FeishuDeliveryResult(
                    status="SKIPPED", reason_code="no_snapshot"
                )
                log_delivery(delivery, snapshot_id=snap_id)
            else:
                try:
                    delivery = send_feishu_notification(
                        current_dto,
                        settings=cfg,
                        previous=previous_dto,
                        compute_status=status,
                        client=feishu_client,
                    )
                except Exception as exc:
                    delivery = FeishuDeliveryResult(
                        status="UNKNOWN", reason_code="unexpected_error"
                    )
                    _LOGGER.warning(
                        "feishu_notification_error error_type=%s", type(exc).__name__
                    )
                    log_delivery(delivery, snapshot_id=snap_id)
            details["feishu_notification"] = delivery.model_dump()
        finished = datetime.now(UTC)
        return JobExecutionResult(
            job_id=job_id,
            status=status,
            dry_run=False,
            started_at_utc=started,
            finished_at_utc=finished,
            elapsed_s=round(time.perf_counter() - t0, 4),
            rows_upserted=rows,
            snapshot_id=snap_id,
            runs_wild_bootstrap=spec.runs_wild_bootstrap,
            details=details,
            warnings=warnings,
        )
    except Exception as exc:
        finished = datetime.now(UTC)
        return JobExecutionResult(
            job_id=job_id,
            status="FAILED",
            dry_run=False,
            started_at_utc=started,
            finished_at_utc=finished,
            elapsed_s=round(time.perf_counter() - t0, 4),
            runs_wild_bootstrap=spec.runs_wild_bootstrap,
            error=f"{type(exc).__name__}: {exc}",
        )


def build_scheduler(
    db_path: Path | None = None,
    *,
    background: bool = False,
    settings: Settings | None = None,
) -> BaseScheduler:
    """Build an APScheduler 3.x scheduler configured strictly in ``America/New_York``."""
    scheduler_cls = BackgroundScheduler if background else BlockingScheduler
    scheduler = scheduler_cls(
        timezone=ET_TZ,
        job_defaults={
            "coalesce": True,
            "max_instances": 1,
            "misfire_grace_time": DEFAULT_MISFIRE_GRACE_TIME_S,
        },
    )
    for spec in JOB_REGISTRY.values():
        scheduler.add_job(
            run_job_once,
            trigger=_make_trigger(spec),
            id=spec.job_id,
            name=spec.description,
            kwargs={"job_id": spec.job_id, "db_path": db_path, "settings": settings},
            replace_existing=True,
        )
    return scheduler


def main() -> None:
    parser = argparse.ArgumentParser(description="MacroFlow Copilot US Eastern Scheduler CLI")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="List registered US Eastern jobs")
    group.add_argument("--run", type=str, metavar="JOB_ID", help="Run a single registered job")
    group.add_argument("--daemon", action="store_true", help="Start blocking APScheduler daemon")
    parser.add_argument("--dry-run", action="store_true", help="Dry-run without network or DB writes")
    parser.add_argument("--db-path", type=Path, default=None, help="Override DuckDB path")
    parser.add_argument(
        "--as-of-date",
        type=date.fromisoformat,
        default=None,
        help="Optional ISO date for --run",
    )
    args = parser.parse_args()

    if args.list:
        jobs = [j.model_dump(mode="json") for j in list_registered_jobs()]
        print(json.dumps(jobs, indent=2, ensure_ascii=False))
        return

    if args.run:
        as_of_ts = (
            datetime(args.as_of_date.year, args.as_of_date.month, args.as_of_date.day, 23, 59, 59, tzinfo=UTC)
            if args.as_of_date is not None
            else None
        )
        res = run_job_once(
            args.run,
            db_path=args.db_path,
            dry_run=args.dry_run,
            as_of_timestamp=as_of_ts,
        )
        print(json.dumps(res.model_dump(mode="json"), indent=2, ensure_ascii=False))
        return

    scheduler = build_scheduler(db_path=args.db_path, background=False)
    scheduler.start()


if __name__ == "__main__":
    main()
