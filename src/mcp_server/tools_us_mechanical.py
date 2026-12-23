"""Read-only US exposures. No data acquisition or migration on request."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from src.analytics.models import DataFreshnessWarning
from src.analytics.us_mechanical.aggregator import snapshot
from src.storage.db import publication_guard

from .audit_logger import McpResponseEnvelope

if TYPE_CHECKING:
    from .server import MacroFlowReadOnlyService

US_SNAP = "get_us_mechanical_snapshot"
US_CAL = "get_vol_control_rolloff_calendar"
US_FIELDS = {US_SNAP: {"symbol", "as_of_date"}, US_CAL: {"symbol", "horizon_days"}}


def validate_us(name: str, args: dict[str, Any]) -> None:
    h = args.get("horizon_days", 10)
    s = args.get("symbol", "SPX")
    t = args.get("as_of_date")
    if (
        args.keys() - US_FIELDS[name]
        or not isinstance(s, str)
        or s.strip().upper() not in ("SPX", "SPY")
        or type(h) is not int
        or not 1 <= h <= 10
        or (t is not None and not isinstance(t, str))
    ):
        raise ValueError("INVALID_ARGUMENTS")


def execute_us(service: MacroFlowReadOnlyService, name: str, **args: Any) -> McpResponseEnvelope:
    from .server import parse_as_of_date_or_timestamp

    validate_us(name, args)
    symbol = args["symbol"].strip().upper()
    now = datetime.now(UTC)
    raw = args.get("as_of_date")
    cutoff = min(now, parse_as_of_date_or_timestamp(raw)) if raw is not None else now
    request = {"symbol": symbol, "cutoff": cutoff.isoformat()}
    if name == US_CAL:
        request["horizon_days"] = args["horizon_days"]
    with service._open_request_db() as db:
        with publication_guard:
            db.check_publication_quarantine()
            db.conn.execute("BEGIN TRANSACTION READ ONLY")
            try:
                if not db.has_us_mechanical():
                    raise ToolError("US_NOT_MIGRATED")
                result = snapshot(
                    db,
                    symbol,
                    cutoff,
                    horizon=args.get("horizon_days", 10),
                    calendar_only=name == US_CAL,
                )
                db.conn.execute("COMMIT")
            except Exception:
                db.conn.execute("ROLLBACK")
                raise
        data = result.model_dump(mode="json")
        if name == US_CAL:
            data = {
                k: data[k]
                for k in (
                    "symbol",
                    "as_of_timestamp",
                    "observation_date",
                    "vol_control",
                    "vix",
                    "model_version",
                )
            }
            data.update(
                available=result.vol_control is not None,
                horizon_days=args["horizon_days"],
                closed_sessions=result.data_coverage.closed_sessions,
                degraded_components=[
                    x for x in result.degraded_components if x.startswith(("VOL:", "US:VIX:"))
                ],
            )
        warnings = [
            DataFreshnessWarning(code="US_DEGRADED", severity="DEGRADED", message=c)
            for c in data["degraded_components"]
        ]
        return service.audit_logger.record_and_wrap(
            db,
            endpoint_type="TOOL",
            endpoint_name=name,
            request_args=request,
            data=data,
            as_of_timestamp=cutoff,
            data_freshness_warnings=warnings,
        )


def register_us_tools(
    mcp: MCPServer, service: MacroFlowReadOnlyService, annotations: ToolAnnotations
) -> None:
    @mcp.tool(name=US_SNAP, annotations=annotations)
    def get_us_mechanical_snapshot(
        symbol: str = "SPX", as_of_date: str | None = None
    ) -> dict[str, Any]:
        """US gross option sensitivity, conditional dealer scenarios and institutional exposure estimates at a date or offset timestamp."""
        return service.get_us_mechanical_snapshot(symbol, as_of_date).model_dump(mode="json")

    @mcp.tool(name=US_CAL, annotations=annotations)
    def get_vol_control_rolloff_calendar(
        symbol: str = "SPX", horizon_days: int = 10
    ) -> dict[str, Any]:
        """Projected volatility budgets for 1 to 10 XNYS sessions under explicit scenarios."""
        return service.get_vol_control_rolloff_calendar(symbol, horizon_days).model_dump(
            mode="json"
        )
