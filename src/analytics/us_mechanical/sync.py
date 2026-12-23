"""Explicit US sync. Local only unless a public HTTP source is selected."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
from pydantic import BaseModel

from src.config.series_registry import US_DAILY
from src.storage.db import MacroFlowDB, publication_guard
from src.storage.models import RawSeriesRecord, ensure_utc_timestamp
from src.storage.us_mechanical_models import NY, Symbol

from .aggregator import snapshot
from .schemas import UsMechanicalSnapshot
from .sources import collect


class SyncResult(BaseModel):
    inserted: int
    skipped: int
    dry_run: bool
    snapshot: UsMechanicalSnapshot
    degraded_components: list[str]


def _now() -> datetime:
    return datetime.now(UTC)


def _derived(db: MacroFlowDB, s: UsMechanicalSnapshot, stamp: datetime) -> list[RawSeriesRecord]:
    values = {}
    if s.vix_term_ratio is not None:
        values["US:VIX_TERM_RATIO"] = s.vix_term_ratio
    if s.gex:
        values[f"US:{s.symbol}_GEX_GROSS"] = s.gex.gross_gex_usd_per_1pct
        values[f"US:{s.symbol}_GEX_FLIP"] = s.gex.gamma_flip_level
    elif "GEX:NO_ELIGIBLE_CONTRACTS" in s.degraded_components:
        # An observed empty universe invalidates a previously eligible chain.
        values[f"US:{s.symbol}_GEX_GROSS"] = None
        values[f"US:{s.symbol}_GEX_FLIP"] = None
    result = []
    for sid, value in values.items():
        previous = db.query_pit(sid, stamp, s.observation_date, s.observation_date)
        if previous:
            last = previous[0]
            version = last.metadata.get("input_cutoff")
            if (
                ensure_utc_timestamp(datetime.fromisoformat(version))
                if version
                else last.release_timestamp
            ) > s.as_of_timestamp:
                # A replay may read old facts but cannot publish over a newer input version.
                continue
        elif not s.gex and "_GEX_" in sid:
            continue
        meta = {
            "canonical_unit": US_DAILY[sid],
            "model_version": s.model_version,
            "input_cutoff": s.as_of_timestamp.isoformat(),
        }
        if not s.gex and "_GEX_" in sid:
            meta["status"] = "NO_ELIGIBLE_CONTRACTS"
        if s.gex and "_GEX_" in sid:
            meta.update(chain_hash=s.gex.chain_hash, rate=s.gex.rate)
            if sid.endswith("_FLIP"):
                meta["dealer_sign_assumption"] = s.gex.dealer_sign_assumption
        result.append(
            RawSeriesRecord(
                series_id=sid,
                source="MARKET",
                observation_date=s.observation_date,
                release_timestamp=stamp,
                value=value,
                metadata=meta,
            )
        )
    return result


def sync(
    db: MacroFlowDB,
    symbol: Symbol,
    cutoff: datetime | None = None,
    *,
    client: httpx.Client | None = None,
    root: Path | None = None,
    start: date | None = None,
    end: date | None = None,
    dry_run: bool = False,
    aum: float = 1e9,
    clock: Callable[[], datetime] = _now,
) -> SyncResult:
    if symbol not in ("SPX", "SPY") or not db.has_us_mechanical():
        raise ValueError("INVALID_TARGET")
    limit = min(ensure_utc_timestamp(cutoff), clock()) if cutoff else clock()
    last = min(end or limit.astimezone(NY).date(), limit.astimezone(NY).date())
    first = start or last - timedelta(days=400)
    if first > last:
        raise ValueError("INVALID_DATE_RANGE")
    data = collect(symbol, client, root, first, last, clock)
    t = min(limit, clock()) if cutoff else clock()
    rows = [
        r
        for r in data.rows
        if r.release_timestamp <= t
        and r.observation_date <= last
        and (r.source == "CFTC" or r.observation_date >= first)
    ]
    chains = [r for r in data.chains if first <= r.day <= last and r.release_timestamp <= t]
    skipped = len(data.rows) + len(data.chains) - len(rows) - len(chains)
    with publication_guard:
        db.check_publication_quarantine()
        db.conn.execute("BEGIN")
        try:
            if any("official_release" in r.metadata for r in rows):
                prior = {
                    (v.series_id, v.observation_date)
                    for records in db.query_us_cot_pit(t).values()
                    for v in records
                }
                batch = []
                for r in rows:
                    if "official_release" in r.metadata:
                        seen = datetime.fromisoformat(r.metadata["retrieved_at"])
                        if seen > t:
                            skipped += 1
                            continue
                        if (r.series_id, r.observation_date) in prior:
                            r = r.model_copy(
                                update={"release_timestamp": max(seen, r.release_timestamp)}
                            )
                    batch.append(r)
                rows = batch
            added = db.upsert_us_daily_series(rows) + db.upsert_us_option_chain_snapshots(chains)
            result = snapshot(db, symbol, t, aum=aum)
            derived = (
                _derived(db, result, max(t, clock()))
                if first <= result.observation_date <= last
                else []
            )
            added += db.upsert_us_daily_series(derived)
            skipped += len(rows) + len(chains) + len(derived) - added
            db.conn.execute("ROLLBACK" if dry_run else "COMMIT")
        except Exception:
            db.conn.execute("ROLLBACK")
            raise
    return SyncResult(
        inserted=0 if dry_run else added,
        skipped=skipped,
        dry_run=dry_run,
        snapshot=result,
        degraded_components=sorted(set(result.degraded_components + data.failures)),
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", required=True, type=Path)
    parser.add_argument("--symbol", choices=("SPX", "SPY"), default="SPX")
    parser.add_argument("--source", choices=("local", "http"), default="local")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--as-of", type=datetime.fromisoformat)
    parser.add_argument("--aum-usd", type=float, default=1e9)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--migrate", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.offline and args.source == "http":
        parser.error("Conflicting input modes")
    if args.dry_run and args.migrate:
        parser.error("Migration is unavailable in preview mode")
    if args.as_of and not args.as_of.tzinfo:
        parser.error("An offset is required")
    if args.source == "local" and not args.input_dir and not args.migrate:
        parser.error("Supply a local input directory")
    with MacroFlowDB(args.db_path, existing_only=not args.migrate) as db:
        if args.migrate:
            if not db.list_tables():
                db.init_schema()
            db.migrate_us_mechanical()
            if args.source == "local" and not args.input_dir:
                return
        with httpx.Client(timeout=10) if args.source == "http" else nullcontext() as client:
            report = sync(
                db,
                args.symbol,
                args.as_of,
                client=client,
                root=args.input_dir,
                start=args.start,
                end=args.end,
                dry_run=args.dry_run,
                aum=args.aum_usd,
            )
            print(report.model_dump_json())


if __name__ == "__main__":
    main()
