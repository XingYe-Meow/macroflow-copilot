"""Strictly read-only MCP Server (mcp 2.x MCPServer) for MacroFlow Copilot.

Windows stdio hygiene: logging and warnings are redirected strictly to stderr
BEFORE importing duckdb, mcp, hmmlearn, or any analytics module so stdout
remains 100% clean for JSON-RPC frames.
"""

from __future__ import annotations

import logging
import sys
import warnings


def _configure_stdio_hygiene() -> None:
    """Redirect all logging handlers and Python warnings strictly to stderr."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=logging.WARNING,
            stream=sys.stderr,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    else:
        for handler in list(root.handlers):
            if isinstance(handler, logging.StreamHandler) and handler.stream is sys.stdout:
                handler.setStream(sys.stderr)

    def _showwarning_stderr(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: object | None = None,
        line: str | None = None,
    ) -> None:
        target = sys.stderr if (file is None or file is sys.stdout) else file
        formatted = warnings.formatwarning(message, category, filename, lineno, line)
        target.write(formatted)  # type: ignore[union-attr]

    warnings.showwarning = _showwarning_stderr


_configure_stdio_hygiene()

import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from collections.abc import Iterator, Sequence  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from datetime import UTC, date, datetime  # noqa: E402
from functools import wraps  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import duckdb  # noqa: E402
from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
from mcp.types import ToolAnnotations  # noqa: E402

from src.analytics.bubble_criticality import (  # noqa: E402
    evaluate_asset_criticality_daily,
    evaluate_macro_deanchor_track,
)
from src.analytics.fx_offshore import compute_cross_currency_basis  # noqa: E402
from src.analytics.models import (  # noqa: E402
    CrossValidationTagLiteral,
    DataFreshnessWarning,
    FactsPayload,
)
from src.analytics.positioning_flows import (  # noqa: E402
    compute_risk_parity_leverage,
    compute_vol_control_leverage,
)
from src.analytics.risk_engine import (  # noqa: E402
    calculate_volatility_scaled_size,
    evaluate_all_active_theses,
    evaluate_cross_validation_action,
)
from src.config.settings import Settings  # noqa: E402
from src.mcp_server.audit_logger import (  # noqa: E402
    AuditScope,
    McpAuditLogger,
    McpResponseEnvelope,
    current_scope,
    generate_trace_id,
)
from src.mcp_server.tools_crypto_mechanical import MAP, SNAP, execute_crypto, register_crypto_tools  # noqa: E402
from src.mcp_server.tools_efficiency import (  # noqa: E402
    default_allowed_csv_roots,
    execute_audit_trading_journal_by_efficiency,
    execute_get_market_efficiency_regime,
    register_efficiency_tools,
)
from src.mcp_server.tools_us_mechanical import (  # noqa: E402
    US_CAL,
    US_FIELDS,
    US_SNAP,
    execute_us,
    register_us_tools,
    validate_us,
)
from src.storage.db import MacroFlowDB  # noqa: E402
from src.storage.models import ThesisDirectionLiteral, ensure_utc_timestamp  # noqa: E402

READ_ONLY_TOOL_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)

RESOURCE_URIS: tuple[str, ...] = (
    "macro://snapshot/latest",
    "macro://plumbing/daily",
    "macro://positioning/weekly",
    "macro://criticality/daily",
    "macro://risk/kill-switches",
)

TOOL_NAMES: tuple[str, ...] = (
    "simulate_deleveraging_shock",
    "calculate_position_size",
    "run_cross_currency_basis",
    "run_criticality_scan",
    "query_point_in_time",
    "get_market_efficiency_regime",
    "audit_trading_journal_by_efficiency",
    SNAP,
    MAP,
    US_SNAP,
    US_CAL,
)

_PURE_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_CRITICALITY_TARGET_MAP: dict[str, tuple[str, str, bool]] = {
    "QQQ": ("MKT:QQQ", "QQQ", False),
    "MKT:QQQ": ("MKT:QQQ", "QQQ", False),
    "GOLD": ("MKT:GLD", "GOLD", False),
    "GLD": ("MKT:GLD", "GOLD", False),
    "MKT:GLD": ("MKT:GLD", "GOLD", False),
    "US10Y": ("FRED:DGS10", "US10Y", False),
    "DGS10": ("FRED:DGS10", "US10Y", False),
    "FRED:DGS10": ("FRED:DGS10", "US10Y", False),
    "BTC": ("MKT:BTC", "BTC", False),
    "MKT:BTC": ("MKT:BTC", "BTC", False),
    "QQQ_VS_REAL10Y": ("DEANCHOR:QQQ_VS_REAL10Y", "QQQ_VS_REAL10Y", True),
    "DEANCHOR:QQQ_VS_REAL10Y": ("DEANCHOR:QQQ_VS_REAL10Y", "QQQ_VS_REAL10Y", True),
}

_FALLBACK_EQ_VOL = 0.12
_FALLBACK_BOND_VOL = 0.055
_FALLBACK_CORR = -0.35


def parse_as_of_date_or_timestamp(value: str) -> datetime:
    """Parse ``YYYY-MM-DD`` or timezone-aware ISO-8601 string into UTC datetime.

    Pure date strings (``YYYY-MM-DD``) are normalized to ``23:59:59Z`` UTC so
    same-day market close releases are never accidentally excluded.
    """
    raw = value.strip()
    if not raw:
        raise ValueError("as_of_date must not be empty")
    if _PURE_DATE_RE.match(raw):
        parsed_date = date.fromisoformat(raw)
        return datetime(
            parsed_date.year, parsed_date.month, parsed_date.day, 23, 59, 59, tzinfo=UTC
        )
    iso_candidate = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        parsed_dt = datetime.fromisoformat(iso_candidate)
    except ValueError as exc:
        raise ValueError(
            f"Invalid as_of_date {value!r}; expected YYYY-MM-DD or ISO-8601 UTC timestamp"
        ) from exc
    return ensure_utc_timestamp(parsed_dt)


def resolve_criticality_target(series_or_asset: str) -> tuple[str, str, bool]:
    """Resolve friendly asset alias or canonical series ID to ``(series_id, asset_key, is_deanchor)``."""
    key = series_or_asset.strip().upper()
    resolved = _CRITICALITY_TARGET_MAP.get(key)
    if resolved is None:
        supported = sorted(_CRITICALITY_TARGET_MAP.keys())
        raise ValueError(
            f"Unsupported criticality target {series_or_asset!r}. Supported: {supported}"
        )
    return resolved


def _parse_optional_iso_date(value: str | None, field_name: str) -> date | None:
    if value is None:
        return None
    raw = value.strip()
    if not raw:
        return None
    if not _PURE_DATE_RE.match(raw):
        raise ValueError(f"{field_name} must be YYYY-MM-DD, got {value!r}")
    return date.fromisoformat(raw)


def _envelope_to_json(envelope: McpResponseEnvelope) -> str:
    return json.dumps(envelope.model_dump(mode="json"), ensure_ascii=False, indent=2)


def _audited(method):
    @wraps(method)
    def direct(self, *args, **kwargs):
        if current_scope.get():
            return method(self, *args, **kwargs)
        scope = AuditScope(generate_trace_id())
        token = current_scope.set(scope)
        try:
            return method(self, *args, **kwargs)
        except Exception as exc:
            if method.__name__ in (SNAP, MAP, US_SNAP, US_CAL):
                self._reject_mechanical(method.__name__, scope, exc)
            self._record_rejection(method.__name__, scope)
            raise
        finally:
            current_scope.reset(token)

    return direct


class _AuditedServer(MCPServer):
    service: MacroFlowReadOnlyService

    async def call_tool(self, name: str, arguments: dict[str, Any], context: Any = None) -> Any:
        scope = AuditScope(generate_trace_id())
        token = current_scope.set(scope)
        try:
            if (
                name == SNAP
                and arguments.get("as_of_ts") is not None
                and not isinstance(arguments["as_of_ts"], str)
            ):
                raise ValueError("INVALID_ARGUMENTS")
            if name in US_FIELDS:
                validate_us(name, arguments)
            fields = {
                SNAP: {"as_of_ts"},
                MAP: set(),
                "get_market_efficiency_regime": {
                    "symbol",
                    "timeframe",
                    "as_of_date",
                    "lookback_bars",
                },
                "audit_trading_journal_by_efficiency": {
                    "symbol",
                    "timeframe",
                    "csv_path",
                    "currency",
                    "fees",
                    "single_symbol",
                },
            }
            if name in fields and (
                arguments.keys() - fields[name]
                or type(arguments.get("lookback_bars", 1)) is not int
                or type(arguments.get("single_symbol", False)) is not bool
            ):
                raise ValueError("INVALID_ARGUMENTS")
            result = await super().call_tool(name, arguments, context)
            if not scope.written:
                raise RuntimeError("AUDIT_UNAVAILABLE")
            return result
        except Exception as exc:
            if name in (SNAP, MAP, US_SNAP, US_CAL):
                self.service._reject_mechanical(name, scope, exc)
            try:
                self.service._record_rejection(name, scope)
            except Exception:
                raise ToolError(f"AUDIT_UNAVAILABLE {scope.trace}") from None
            code = "REQUEST_REJECTED" if scope.written else "AUDIT_UNAVAILABLE"
            raise ToolError(f"{code} {scope.trace}") from None
        finally:
            current_scope.reset(token)


class MacroFlowReadOnlyService:
    """Strictly read-only query and simulation service backing the MCP server."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        db: MacroFlowDB | None = None,
        audit_logger: McpAuditLogger | None = None,
        lock_retry_attempts: int = 5,
        lock_retry_base_s: float = 0.05,
        allowed_csv_roots: Sequence[Path] | None = None,
    ) -> None:
        settings = Settings()
        self.db_path = Path(db_path) if db_path is not None else settings.db_path
        self._injected_db = db
        self.audit_logger = audit_logger or McpAuditLogger()
        self._lock_retry_attempts = lock_retry_attempts
        self._lock_retry_base_s = lock_retry_base_s
        self.allowed_csv_roots: tuple[Path, ...] = (
            tuple(Path(p) for p in allowed_csv_roots)
            if allowed_csv_roots is not None
            else default_allowed_csv_roots()
        )

    def _reject_mechanical(self, name: str, scope: AuditScope, exc: Exception) -> None:
        code = "REQUEST_REJECTED"
        # MCP wraps deliberate ToolError values with its own tool-name prefix.
        for err in (exc, exc.__cause__):
            if isinstance(err, ToolError) and str(err) in {
                "US_NOT_MIGRATED" if name in US_FIELDS else "CRYPTO_NOT_MIGRATED",
                "REQUEST_REJECTED",
            }:
                code = str(err)
                break
        try:
            self._record_rejection(name, scope, code)
        except Exception:
            raise ToolError(f"AUDIT_UNAVAILABLE {scope.trace}") from None
        if not scope.written:
            raise ToolError(f"AUDIT_UNAVAILABLE {scope.trace}") from None
        raise ToolError(f"{code} {scope.trace}") from None

    def _record_rejection(
        self, name: str, scope: AuditScope, code: str = "REQUEST_REJECTED"
    ) -> None:
        if scope.attempted:
            return
        endpoints = TOOL_NAMES
        with self._open_request_db() as db:
            self.audit_logger.record_and_wrap(
                db,
                endpoint_type="TOOL",
                endpoint_name=name if name in endpoints else "unknown_tool",
                request_args={"status": "ERROR", "error_code": code},
                data={"error": code},
                as_of_timestamp=datetime.now(UTC),
            )

    @contextmanager
    def _open_request_db(self) -> Iterator[MacroFlowDB]:
        """Provide one short-lived DuckDB connection shared by read + audit log write."""
        if self._injected_db is not None:
            if "mcp_audit_logs" not in self._injected_db.list_tables():
                raise RuntimeError("AUDIT_UNAVAILABLE")
            yield self._injected_db
            return

        db: MacroFlowDB | None = None
        last_exc: Exception | None = None
        for attempt in range(self._lock_retry_attempts):
            try:
                db = MacroFlowDB(self.db_path, existing_only=True)
                break
            except duckdb.IOException as exc:
                last_exc = exc
                if attempt + 1 >= self._lock_retry_attempts:
                    raise
                time.sleep(self._lock_retry_base_s * (2**attempt))
        if db is None:
            raise RuntimeError(f"Failed to open DuckDB at {self.db_path}: {last_exc}")
        try:
            if "mcp_audit_logs" not in db.list_tables():
                raise RuntimeError("AUDIT_UNAVAILABLE")
            yield db
        finally:
            db.close()

    @staticmethod
    def _load_latest_snapshot(db: MacroFlowDB) -> FactsPayload | None:
        rec = db.get_latest_facts_snapshot()
        if rec is None:
            return None
        return FactsPayload.model_validate(rec.payload)

    @staticmethod
    def _no_snapshot_warning(endpoint_name: str) -> DataFreshnessWarning:
        return DataFreshnessWarning(
            code="NO_PERSISTED_SNAPSHOT",
            series_id=None,
            severity="DEGRADED",
            message=(
                f"No persisted facts_snapshots row found when serving {endpoint_name}; "
                "no implicit snapshot build or write was triggered."
            ),
        )

    # ------------------------------------------------------------------
    # 5 Strictly Read-Only Resources
    # ------------------------------------------------------------------

    def get_latest_snapshot(self) -> McpResponseEnvelope:
        endpoint = "macro://snapshot/latest"
        with self._open_request_db() as db:
            payload = self._load_latest_snapshot(db)
            if payload is None:
                return self.audit_logger.record_and_wrap(
                    db,
                    endpoint_type="RESOURCE",
                    endpoint_name=endpoint,
                    request_args={},
                    data={"available": False, "snapshot": None},
                    as_of_timestamp=datetime.now(UTC),
                    snapshot_id=None,
                    data_freshness_warnings=[self._no_snapshot_warning(endpoint)],
                )
            return self.audit_logger.record_and_wrap(
                db,
                endpoint_type="RESOURCE",
                endpoint_name=endpoint,
                request_args={},
                data=payload.model_dump(mode="json"),
                as_of_timestamp=payload.as_of_timestamp,
                snapshot_id=payload.snapshot_id,
                data_freshness_warnings=payload.data_freshness_warnings,
            )

    def get_plumbing_daily(self) -> McpResponseEnvelope:
        endpoint = "macro://plumbing/daily"
        with self._open_request_db() as db:
            payload = self._load_latest_snapshot(db)
            if payload is None:
                return self.audit_logger.record_and_wrap(
                    db,
                    endpoint_type="RESOURCE",
                    endpoint_name=endpoint,
                    request_args={},
                    data={"available": False, "liquidity_plumbing": None},
                    as_of_timestamp=datetime.now(UTC),
                    snapshot_id=None,
                    data_freshness_warnings=[self._no_snapshot_warning(endpoint)],
                )
            data = {
                "available": True,
                "plumbing_status": payload.plumbing_status,
                "liquidity_plumbing": payload.liquidity_plumbing.model_dump(mode="json"),
            }
            return self.audit_logger.record_and_wrap(
                db,
                endpoint_type="RESOURCE",
                endpoint_name=endpoint,
                request_args={},
                data=data,
                as_of_timestamp=payload.as_of_timestamp,
                snapshot_id=payload.snapshot_id,
                data_freshness_warnings=payload.liquidity_plumbing.warnings,
            )

    def get_positioning_weekly(self) -> McpResponseEnvelope:
        endpoint = "macro://positioning/weekly"
        with self._open_request_db() as db:
            payload = self._load_latest_snapshot(db)
            if payload is None:
                return self.audit_logger.record_and_wrap(
                    db,
                    endpoint_type="RESOURCE",
                    endpoint_name=endpoint,
                    request_args={},
                    data={"available": False, "positioning_flows": None},
                    as_of_timestamp=datetime.now(UTC),
                    snapshot_id=None,
                    data_freshness_warnings=[self._no_snapshot_warning(endpoint)],
                )
            data = {
                "available": True,
                "positioning_flows": payload.positioning_flows.model_dump(mode="json"),
                "repo_context": {
                    "repo_dispersion_regime": payload.liquidity_plumbing.repo_dispersion_regime,
                    "gcf_tgcr_spread_bps": payload.liquidity_plumbing.gcf_tgcr_spread_bps,
                    "ofr_fsi_latest": payload.liquidity_plumbing.ofr_fsi_latest,
                    "ofr_fsi_funding_latest": payload.liquidity_plumbing.ofr_fsi_funding_latest,
                },
            }
            return self.audit_logger.record_and_wrap(
                db,
                endpoint_type="RESOURCE",
                endpoint_name=endpoint,
                request_args={},
                data=data,
                as_of_timestamp=payload.as_of_timestamp,
                snapshot_id=payload.snapshot_id,
                data_freshness_warnings=payload.positioning_flows.warnings,
            )

    def get_criticality_daily(self) -> McpResponseEnvelope:
        endpoint = "macro://criticality/daily"
        with self._open_request_db() as db:
            payload = self._load_latest_snapshot(db)
            if payload is None:
                return self.audit_logger.record_and_wrap(
                    db,
                    endpoint_type="RESOURCE",
                    endpoint_name=endpoint,
                    request_args={},
                    data={"available": False, "criticality": None},
                    as_of_timestamp=datetime.now(UTC),
                    snapshot_id=None,
                    data_freshness_warnings=[self._no_snapshot_warning(endpoint)],
                )
            cv_decisions = (
                {
                    k: v.model_dump(mode="json")
                    for k, v in payload.risk_controls.cross_validation_decisions.items()
                }
                if payload.risk_controls is not None
                else {}
            )
            data = {
                "available": True,
                "criticality": payload.criticality.model_dump(mode="json"),
                "cross_validation_tags": dict(payload.cross_validation_tags),
                "cross_validation_decisions": cv_decisions,
            }
            return self.audit_logger.record_and_wrap(
                db,
                endpoint_type="RESOURCE",
                endpoint_name=endpoint,
                request_args={},
                data=data,
                as_of_timestamp=payload.as_of_timestamp,
                snapshot_id=payload.snapshot_id,
                data_freshness_warnings=payload.criticality.warnings,
            )

    def get_risk_kill_switches(self) -> McpResponseEnvelope:
        endpoint = "macro://risk/kill-switches"
        with self._open_request_db() as db:
            payload = self._load_latest_snapshot(db)
            if payload is None:
                return self.audit_logger.record_and_wrap(
                    db,
                    endpoint_type="RESOURCE",
                    endpoint_name=endpoint,
                    request_args={},
                    data={
                        "available": False,
                        "mutate_status_locked": False,
                        "active_thesis_evaluations": [],
                        "any_kill_switch_triggered": False,
                    },
                    as_of_timestamp=datetime.now(UTC),
                    snapshot_id=None,
                    data_freshness_warnings=[self._no_snapshot_warning(endpoint)],
                )
            # Hard-locked strictly read-only evaluation: mutate_status=False.
            evaluations = evaluate_all_active_theses(
                db,
                payload.as_of_timestamp,
                plumbing=payload.liquidity_plumbing,
                rates=payload.rates_credit,
                positioning=payload.positioning_flows,
                criticality=payload.criticality,
                mutate_status=False,
            )
            if any(ev.status_mutated for ev in evaluations):
                raise RuntimeError("Read-only invariant violated: thesis status mutated!")
            cv_decisions = (
                {
                    k: v.model_dump(mode="json")
                    for k, v in payload.risk_controls.cross_validation_decisions.items()
                }
                if payload.risk_controls is not None
                else {}
            )
            data = {
                "available": True,
                "mutate_status_locked": False,
                "any_kill_switch_triggered": any(ev.triggered_any for ev in evaluations),
                "active_thesis_evaluations": [ev.model_dump(mode="json") for ev in evaluations],
                "cross_validation_decisions": cv_decisions,
            }
            warnings_out = (
                payload.risk_controls.warnings if payload.risk_controls is not None else []
            )
            return self.audit_logger.record_and_wrap(
                db,
                endpoint_type="RESOURCE",
                endpoint_name=endpoint,
                request_args={},
                data=data,
                as_of_timestamp=payload.as_of_timestamp,
                snapshot_id=payload.snapshot_id,
                data_freshness_warnings=warnings_out,
            )

    # ------------------------------------------------------------------
    # 5 Strictly Read-Only Analytical / Simulation Tools
    # ------------------------------------------------------------------

    def simulate_deleveraging_shock(
        self,
        rho_new: float,
        vol_multiplier: float = 1.0,
        rp_pool_bn: float = 400.0,
        vc_pool_bn: float = 300.0,
        target_vol: float = 0.10,
        equity_vol: float | None = None,
        bond_vol: float | None = None,
        rho_old: float | None = None,
    ) -> McpResponseEnvelope:
        endpoint = "simulate_deleveraging_shock"
        if not (-1.0 < rho_new <= 1.0) or not math.isfinite(rho_new):
            raise ValueError(f"rho_new must lie in (-1, 1], got {rho_new}")
        if vol_multiplier <= 0.0 or not math.isfinite(vol_multiplier):
            raise ValueError(f"vol_multiplier must be positive and finite, got {vol_multiplier}")
        if rp_pool_bn < 0.0 or not math.isfinite(rp_pool_bn):
            raise ValueError(f"rp_pool_bn must be non-negative and finite, got {rp_pool_bn}")
        if vc_pool_bn < 0.0 or not math.isfinite(vc_pool_bn):
            raise ValueError(f"vc_pool_bn must be non-negative and finite, got {vc_pool_bn}")
        if target_vol <= 0.0 or not math.isfinite(target_vol):
            raise ValueError(f"target_vol must be positive and finite, got {target_vol}")

        req_args = {
            "rho_new": rho_new,
            "vol_multiplier": vol_multiplier,
            "rp_pool_bn": rp_pool_bn,
            "vc_pool_bn": vc_pool_bn,
            "target_vol": target_vol,
            "equity_vol": equity_vol,
            "bond_vol": bond_vol,
            "rho_old": rho_old,
        }
        with self._open_request_db() as db:
            payload = self._load_latest_snapshot(db)
            warnings_out: list[DataFreshnessWarning] = []
            snap_id = payload.snapshot_id if payload is not None else None
            as_of_ts = payload.as_of_timestamp if payload is not None else datetime.now(UTC)

            pf = payload.positioning_flows if payload is not None else None
            used_fallback = False

            eq_v = (
                equity_vol if equity_vol is not None else (pf.spy_realized_vol_60d if pf else None)
            )
            if eq_v is None or eq_v <= 0.0:
                eq_v = _FALLBACK_EQ_VOL
                used_fallback = True
            bd_v = bond_vol if bond_vol is not None else (pf.tlt_realized_vol_60d if pf else None)
            if bd_v is None or bd_v <= 0.0:
                bd_v = _FALLBACK_BOND_VOL
                used_fallback = True
            r_old = rho_old if rho_old is not None else (pf.spy_tlt_corr_60d if pf else None)
            if r_old is None or not (-1.0 < r_old <= 1.0):
                r_old = _FALLBACK_CORR
                used_fallback = True

            if used_fallback:
                warnings_out.append(
                    DataFreshnessWarning(
                        code="FALLBACK_BASELINE_VOL_CORR",
                        series_id=None,
                        severity="WARNING",
                        message=(
                            "One or more baseline vol/corr inputs missing from latest snapshot; "
                            "using deterministic golden fallback (eq_vol=0.12, bond_vol=0.055, rho_old=-0.35)."
                        ),
                    )
                )

            before = compute_risk_parity_leverage(target_vol, eq_v, bd_v, r_old)
            after = compute_risk_parity_leverage(
                target_vol, eq_v * vol_multiplier, bd_v * vol_multiplier, rho_new
            )
            leverage_change_pct = (after.gross_leverage / before.gross_leverage - 1.0) * 100.0
            forced_deleveraging_pct = max(0.0, -leverage_change_pct)

            vc_before = compute_vol_control_leverage(eq_v, target_vol=target_vol)
            vc_after = compute_vol_control_leverage(eq_v * vol_multiplier, target_vol=target_vol)

            rp_supply_bn = round(
                rp_pool_bn * max(0.0, before.gross_leverage - after.gross_leverage), 4
            )
            vc_supply_bn = round(vc_pool_bn * max(0.0, vc_before - vc_after), 4)
            total_supply_bn = round(rp_supply_bn + vc_supply_bn, 4)

            data = {
                "baseline_inputs": {
                    "target_vol": target_vol,
                    "equity_vol": eq_v,
                    "bond_vol": bd_v,
                    "rho_old": r_old,
                    "rho_new": rho_new,
                    "vol_multiplier": vol_multiplier,
                },
                "risk_parity": {
                    "before": before.model_dump(mode="json"),
                    "after": after.model_dump(mode="json"),
                    "forced_deleveraging_pct": round(forced_deleveraging_pct, 4),
                    "leverage_change_pct": round(leverage_change_pct, 4),
                },
                "vol_control": {
                    "leverage_before": round(vc_before, 6),
                    "leverage_after": round(vc_after, 6),
                    "forced_deleveraging_pct": round(
                        max(0.0, (1.0 - vc_after / vc_before) * 100.0), 4
                    ),
                },
                "estimated_systematic_supply_bn": {
                    "rp_pool_bn": rp_pool_bn,
                    "vc_pool_bn": vc_pool_bn,
                    "rp_estimated_supply_bn": rp_supply_bn,
                    "vc_estimated_supply_bn": vc_supply_bn,
                    "total_estimated_supply_bn": total_supply_bn,
                },
            }
            return self.audit_logger.record_and_wrap(
                db,
                endpoint_type="TOOL",
                endpoint_name=endpoint,
                request_args=req_args,
                data=data,
                as_of_timestamp=as_of_ts,
                snapshot_id=snap_id,
                data_freshness_warnings=warnings_out,
            )

    def calculate_position_size(
        self,
        equity: float,
        max_risk_pct: float,
        horizon_vol: float,
        k_sigma: float = 1.0,
        direction: ThesisDirectionLiteral = "LONG",
        cross_validation_tag: CrossValidationTagLiteral | None = None,
        asset_key: str | None = None,
    ) -> McpResponseEnvelope:
        endpoint = "calculate_position_size"
        req_args = {
            "equity": equity,
            "max_risk_pct": max_risk_pct,
            "horizon_vol": horizon_vol,
            "k_sigma": k_sigma,
            "direction": direction,
            "cross_validation_tag": cross_validation_tag,
            "asset_key": asset_key,
        }
        with self._open_request_db() as db:
            payload = self._load_latest_snapshot(db)
            warnings_out: list[DataFreshnessWarning] = []
            snap_id = payload.snapshot_id if payload is not None else None
            as_of_ts = payload.as_of_timestamp if payload is not None else datetime.now(UTC)

            resolved_tag = cross_validation_tag
            if resolved_tag is None and asset_key is not None:
                _, norm_key, _ = resolve_criticality_target(asset_key)
                if payload is not None:
                    resolved_tag = payload.cross_validation_tags.get(norm_key)
                if resolved_tag is None:
                    warnings_out.append(
                        DataFreshnessWarning(
                            code="CROSS_VALIDATION_TAG_UNAVAILABLE",
                            series_id=norm_key,
                            severity="INFO",
                            message=f"No cross_validation_tag found in latest snapshot for {norm_key}.",
                        )
                    )

            sizing = calculate_volatility_scaled_size(
                equity,
                max_risk_pct,
                horizon_vol,
                k_sigma=k_sigma,
                direction=direction,
                cross_validation_tag=resolved_tag,
            )
            return self.audit_logger.record_and_wrap(
                db,
                endpoint_type="TOOL",
                endpoint_name=endpoint,
                request_args=req_args,
                data=sizing.model_dump(mode="json"),
                as_of_timestamp=as_of_ts,
                snapshot_id=snap_id,
                data_freshness_warnings=warnings_out,
            )

    def run_cross_currency_basis(
        self,
        sofr_price: float,
        estr_price: float,
        fx_near: float,
        fx_far: float,
        days: int = 91,
    ) -> McpResponseEnvelope:
        endpoint = "run_cross_currency_basis"
        req_args = {
            "sofr_price": sofr_price,
            "estr_price": estr_price,
            "fx_near": fx_near,
            "fx_far": fx_far,
            "days": days,
        }
        result = compute_cross_currency_basis(
            sofr_price=sofr_price,
            estr_price=estr_price,
            fx_near=fx_near,
            fx_far=fx_far,
            days=days,
        )
        with self._open_request_db() as db:
            payload = self._load_latest_snapshot(db)
            snap_id = payload.snapshot_id if payload is not None else None
            as_of_ts = payload.as_of_timestamp if payload is not None else datetime.now(UTC)
            return self.audit_logger.record_and_wrap(
                db,
                endpoint_type="TOOL",
                endpoint_name=endpoint,
                request_args=req_args,
                data=result.model_dump(mode="json"),
                as_of_timestamp=as_of_ts,
                snapshot_id=snap_id,
                data_freshness_warnings=[],
            )

    def run_criticality_scan(
        self,
        series_id: str,
        as_of_date: str,
    ) -> McpResponseEnvelope:
        endpoint = "run_criticality_scan"
        as_of_utc = parse_as_of_date_or_timestamp(as_of_date)
        canonical_series_id, asset_key, is_deanchor = resolve_criticality_target(series_id)
        req_args = {
            "series_id": series_id,
            "canonical_series_id": canonical_series_id,
            "asset_key": asset_key,
            "as_of_date": as_of_date,
        }
        with self._open_request_db() as db:
            # Strictly read-only: persist=False; uses cached bsadf_critical_values only.
            # NEVER triggers online Wild Bootstrap or live GSADF signaling.
            if is_deanchor:
                details = evaluate_macro_deanchor_track(db, as_of_utc, persist=False)
                detail = next(
                    (
                        d
                        for d in details
                        if d.series_id == canonical_series_id or d.asset_key == asset_key
                    ),
                    details[0] if details else None,
                )
                if detail is None:
                    raise RuntimeError(
                        f"No macro deanchor detail produced for {canonical_series_id}"
                    )
            else:
                detail = evaluate_asset_criticality_daily(db, asset_key, as_of_utc, persist=False)

            warnings_out: list[DataFreshnessWarning] = list(detail.warnings)
            payload = self._load_latest_snapshot(db)
            snap_id = payload.snapshot_id if payload is not None else None

            cv_decision_dict: dict[str, Any] | None = None
            if not is_deanchor:
                if payload is not None:
                    plumbing_status = payload.plumbing_status
                    pos_corr_crowded = (
                        payload.positioning_flows.spy_tlt_corr_60d is not None
                        and payload.positioning_flows.spy_tlt_corr_60d > 0.25
                    )
                    basis_stable = (
                        bool(payload.fx_offshore.triple_selloff.basis_stable)
                        if payload.fx_offshore.triple_selloff.basis_stable is not None
                        else True
                    )
                    deanchor_det = payload.criticality.macro_deanchor.get("QQQ_VS_REAL10Y")
                    deanchor_explosive = deanchor_det is not None and deanchor_det.bsadf_regime in {
                        "EXPLOSIVE_95",
                        "EXPLOSIVE_99",
                    }
                else:
                    plumbing_status = "AMBER"
                    pos_corr_crowded = False
                    basis_stable = True
                    deanchor_explosive = False
                    warnings_out.append(self._no_snapshot_warning(endpoint))

                cv_decision = evaluate_cross_validation_action(
                    detail=detail,
                    plumbing_status=plumbing_status,
                    positive_corr_crowded=pos_corr_crowded,
                    basis_stable=basis_stable,
                    deanchor_explosive=deanchor_explosive,
                )
                cv_decision_dict = cv_decision.model_dump(mode="json")

            data = {
                "canonical_series_id": canonical_series_id,
                "asset_key": asset_key,
                "track_type": detail.track_type,
                "online_bootstrap_executed": False,
                "gsadf_live_triggered": False,
                "persisted": False,
                "signal": detail.model_dump(mode="json"),
                "cross_validation_decision": cv_decision_dict,
            }
            return self.audit_logger.record_and_wrap(
                db,
                endpoint_type="TOOL",
                endpoint_name=endpoint,
                request_args=req_args,
                data=data,
                as_of_timestamp=as_of_utc,
                snapshot_id=snap_id,
                data_freshness_warnings=warnings_out,
            )

    def query_point_in_time(
        self,
        series_id: str,
        as_of_date: str,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 200,
    ) -> McpResponseEnvelope:
        endpoint = "query_point_in_time"
        clean_sid = series_id.strip()
        if not clean_sid:
            raise ValueError("series_id must not be empty")
        if not (1 <= limit <= 2000):
            raise ValueError(f"limit must be in [1, 2000], got {limit}")

        as_of_utc = parse_as_of_date_or_timestamp(as_of_date)
        start_dt = _parse_optional_iso_date(start_date, "start_date")
        end_dt = _parse_optional_iso_date(end_date, "end_date")
        req_args = {
            "series_id": clean_sid,
            "as_of_date": as_of_date,
            "start_date": start_date,
            "end_date": end_date,
            "limit": limit,
        }

        warnings_out: list[DataFreshnessWarning] = []
        if clean_sid.upper() == "FRED:WTREGEN":
            warnings_out.append(
                DataFreshnessWarning(
                    code="FORBIDDEN_NET_LIQ_SERIES",
                    series_id=clean_sid,
                    severity="WARNING",
                    message=(
                        "FRED:WTREGEN is weekly-average TGA; NEVER mix it with Wednesday "
                        "point-in-time FRED:WALCL for net liquidity. Use FRED:WDTGAL instead."
                    ),
                )
            )

        with self._open_request_db() as db:
            rows = db.query_pit(clean_sid, as_of_utc, start_date=start_dt, end_date=end_dt)
            if not rows:
                warnings_out.append(
                    DataFreshnessWarning(
                        code="NO_VISIBLE_OBSERVATIONS",
                        series_id=clean_sid,
                        severity="INFO",
                        message=f"No observations for {clean_sid} with release_timestamp <= {as_of_utc.isoformat()}.",
                    )
                )
            sliced = rows[-limit:]
            observations = [
                {
                    "series_id": r.series_id,
                    "source": r.source,
                    "observation_date": r.observation_date.isoformat(),
                    "release_timestamp": r.release_timestamp.isoformat(),
                    "value": r.value,
                    "metadata": r.metadata,
                }
                for r in sliced
            ]
            latest_obs = observations[-1] if observations else None
            payload = self._load_latest_snapshot(db)
            snap_id = payload.snapshot_id if payload is not None else None
            data = {
                "series_id": clean_sid,
                "as_of_timestamp": as_of_utc.isoformat(),
                "total_visible_count": len(rows),
                "returned_count": len(observations),
                "latest_observation": latest_obs,
                "observations": observations,
            }
            return self.audit_logger.record_and_wrap(
                db,
                endpoint_type="TOOL",
                endpoint_name=endpoint,
                request_args=req_args,
                data=data,
                as_of_timestamp=as_of_utc,
                snapshot_id=snap_id,
                data_freshness_warnings=warnings_out,
            )

    @_audited
    def get_btc_mechanical_snapshot(self, as_of_ts: str | None = None) -> McpResponseEnvelope:
        return execute_crypto(self, SNAP, as_of_ts)

    @_audited
    def get_btc_liquidation_fragility_map(self) -> McpResponseEnvelope:
        return execute_crypto(self, MAP)

    @_audited
    def get_us_mechanical_snapshot(
        self, symbol: str = "SPX", as_of_date: str | None = None
    ) -> McpResponseEnvelope:
        return execute_us(self, US_SNAP, symbol=symbol, as_of_date=as_of_date)

    @_audited
    def get_vol_control_rolloff_calendar(
        self, symbol: str = "SPX", horizon_days: int = 10
    ) -> McpResponseEnvelope:
        return execute_us(self, US_CAL, symbol=symbol, horizon_days=horizon_days)

    @_audited
    def get_market_efficiency_regime(
        self,
        symbol: str,
        timeframe: str = "4H",
        as_of_date: str | None = None,
        lookback_bars: int = 20,
    ) -> McpResponseEnvelope:
        as_of_utc = parse_as_of_date_or_timestamp(as_of_date) if as_of_date is not None else None
        return execute_get_market_efficiency_regime(
            self,
            symbol=symbol,
            timeframe=timeframe,
            as_of_date=as_of_date,
            as_of_utc=as_of_utc,
            lookback_bars=lookback_bars,
        )

    @_audited
    def audit_trading_journal_by_efficiency(
        self,
        csv_path: str,
        symbol: str,
        timeframe: str = "4H",
        currency: str | None = None,
        fees: str | None = None,
        single_symbol: bool = False,
    ) -> McpResponseEnvelope:
        return execute_audit_trading_journal_by_efficiency(
            self,
            csv_path=csv_path,
            currency=currency,
            fees=fees,
            single_symbol=single_symbol,
            symbol=symbol,
            timeframe=timeframe,
        )


def create_mcp_server(
    db_path: str | Path | None = None,
    *,
    db: MacroFlowDB | None = None,
    name: str = "macroflow-copilot",
    allowed_csv_roots: Sequence[Path] | None = None,
) -> tuple[MCPServer, MacroFlowReadOnlyService]:
    """Build the strictly read-only MCPServer with exact 5 Resources and 11 Tools."""
    service = MacroFlowReadOnlyService(
        db_path=db_path,
        db=db,
        allowed_csv_roots=allowed_csv_roots,
    )
    mcp = _AuditedServer(
        name=name,
        instructions=(
            "Strictly read-only macro and institutional flow monitoring server. "
            "No order execution, no account mutations, no online Wild Bootstrap, "
            "and zero technical analysis. Every call is audited with a trace_id."
        ),
    )

    mcp.service = service
    # ---- 5 Read-Only Resources ----

    @mcp.resource(
        "macro://snapshot/latest",
        name="latest_snapshot",
        description="Latest immutable facts_payload snapshot (all macro dimensions, HMM regime, criticality).",
        mime_type="application/json",
    )
    def res_latest_snapshot() -> str:
        return _envelope_to_json(service.get_latest_snapshot())

    @mcp.resource(
        "macro://plumbing/daily",
        name="plumbing_daily",
        description="Daily money market plumbing: Wednesday net liquidity, ON RRP buffer, SOFR/IORB, SRF 20d peak.",
        mime_type="application/json",
    )
    def res_plumbing_daily() -> str:
        return _envelope_to_json(service.get_plumbing_daily())

    @mcp.resource(
        "macro://positioning/weekly",
        name="positioning_weekly",
        description="Weekly positioning flows: CFTC TFF 3Y percentiles, risk-parity/vol-control, month-end rebalance.",
        mime_type="application/json",
    )
    def res_positioning_weekly() -> str:
        return _envelope_to_json(service.get_positioning_weekly())

    @mcp.resource(
        "macro://criticality/daily",
        name="criticality_daily",
        description="Dual-track BSADF (cached Wild Bootstrap CVs) and multi-window DS LPPLS confidence indicators.",
        mime_type="application/json",
    )
    def res_criticality_daily() -> str:
        return _envelope_to_json(service.get_criticality_daily())

    @mcp.resource(
        "macro://risk/kill-switches",
        name="risk_kill_switches",
        description="Strictly read-only four-layer falsification kill-switch evaluation (mutate_status locked False).",
        mime_type="application/json",
    )
    def res_risk_kill_switches() -> str:
        return _envelope_to_json(service.get_risk_kill_switches())

    # ---- 5 Read-Only Analytical / Simulation Tools ----

    @mcp.tool(
        name="simulate_deleveraging_shock",
        description="Read-only simulation of systematic risk-parity and vol-control deleveraging under correlation/vol shock.",
        annotations=READ_ONLY_TOOL_ANNOTATIONS,
    )
    def tool_simulate_deleveraging_shock(
        rho_new: float,
        vol_multiplier: float = 1.0,
        rp_pool_bn: float = 400.0,
        vc_pool_bn: float = 300.0,
        target_vol: float = 0.10,
        equity_vol: float | None = None,
        bond_vol: float | None = None,
        rho_old: float | None = None,
    ) -> dict[str, Any]:
        return service.simulate_deleveraging_shock(
            rho_new=rho_new,
            vol_multiplier=vol_multiplier,
            rp_pool_bn=rp_pool_bn,
            vc_pool_bn=vc_pool_bn,
            target_vol=target_vol,
            equity_vol=equity_vol,
            bond_vol=bond_vol,
            rho_old=rho_old,
        ).model_dump(mode="json")

    @mcp.tool(
        name="calculate_position_size",
        description="Read-only volatility-scaled notional cap linked to criticality cross-validation constraints.",
        annotations=READ_ONLY_TOOL_ANNOTATIONS,
    )
    def tool_calculate_position_size(
        equity: float,
        max_risk_pct: float,
        horizon_vol: float,
        k_sigma: float = 1.0,
        direction: ThesisDirectionLiteral = "LONG",
        cross_validation_tag: CrossValidationTagLiteral | None = None,
        asset_key: str | None = None,
    ) -> dict[str, Any]:
        return service.calculate_position_size(
            equity=equity,
            max_risk_pct=max_risk_pct,
            horizon_vol=horizon_vol,
            k_sigma=k_sigma,
            direction=direction,
            cross_validation_tag=cross_validation_tag,
            asset_key=asset_key,
        ).model_dump(mode="json")

    @mcp.tool(
        name="run_cross_currency_basis",
        description="Read-only CME/ClarusFT synthetic EUR/USD cross-currency basis calculation.",
        annotations=READ_ONLY_TOOL_ANNOTATIONS,
    )
    def tool_run_cross_currency_basis(
        sofr_price: float,
        estr_price: float,
        fx_near: float,
        fx_far: float,
        days: int = 91,
    ) -> dict[str, Any]:
        return service.run_cross_currency_basis(
            sofr_price=sofr_price,
            estr_price=estr_price,
            fx_near=fx_near,
            fx_far=fx_far,
            days=days,
        ).model_dump(mode="json")

    @mcp.tool(
        name="run_criticality_scan",
        description=(
            "Read-only bi-temporal BSADF + DS LPPLS scan (accepts QQQ/GOLD/US10Y/BTC or full series IDs; "
            "YYYY-MM-DD normalized to 23:59:59Z). Never runs online Wild Bootstrap or persists writes."
        ),
        annotations=READ_ONLY_TOOL_ANNOTATIONS,
    )
    def tool_run_criticality_scan(
        series_id: str,
        as_of_date: str,
    ) -> dict[str, Any]:
        return service.run_criticality_scan(
            series_id=series_id,
            as_of_date=as_of_date,
        ).model_dump(mode="json")

    @mcp.tool(
        name="query_point_in_time",
        description=(
            "Read-only bi-temporal point-in-time query returning values with release_timestamp <= as_of_date "
            "(YYYY-MM-DD normalized to 23:59:59Z)."
        ),
        annotations=READ_ONLY_TOOL_ANNOTATIONS,
    )
    def tool_query_point_in_time(
        series_id: str,
        as_of_date: str,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        return service.query_point_in_time(
            series_id=series_id,
            as_of_date=as_of_date,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
        ).model_dump(mode="json")

    # ---- 2 Read-Only RFC-001 Efficiency Suite Tools ----
    register_efficiency_tools(mcp, service, READ_ONLY_TOOL_ANNOTATIONS)

    register_crypto_tools(mcp, service, READ_ONLY_TOOL_ANNOTATIONS)
    register_us_tools(mcp, service, READ_ONLY_TOOL_ANNOTATIONS)
    return mcp, service


def main() -> None:
    """Entry point for running the read-only MacroFlow MCP Server over stdio."""
    _configure_stdio_hygiene()
    mcp, _ = create_mcp_server()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
