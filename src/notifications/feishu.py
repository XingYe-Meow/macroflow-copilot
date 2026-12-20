"""Feishu custom-bot notification boundary: whitelist projection, card, single bounded send."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import re
import time
from datetime import UTC, datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, Field, ValidationError

from src.analytics.models import (
    CrossValidationTagLiteral,
    FactsPayload,
    RegimeSourceLiteral,
    WarningSeverityLiteral,
)
from src.config.series_registry import TIER1_BACKBONE_SERIES, TIER2_OVERLAY_SERIES
from src.config.settings import Settings
from src.storage.db import MacroFlowDB
from src.storage.models import (
    FactsSnapshotRecord,
    PlumbingStatusLiteral,
    RegimeStateLiteral,
    ensure_utc_timestamp,
)

FEISHU_CARD_MAX_BYTES = 20 * 1024
FEISHU_RESPONSE_MAX_BYTES = 16 * 1024
FEISHU_FRESHNESS_WINDOW_S = 3600

CARD_TITLE = "MacroFlow 收盘事实摘要"
CARD_DISCLAIMER = "只读研究信息，不是交易执行或人工批准。"
NO_BASELINE_TEXT = "无历史基准（不做对比）"
NO_CHANGE_TEXT = "无已确认状态变化"
UNKNOWN_WARNING_LABEL = "未分类数据时效告警"
MINIMAL_CARD_TEXT = "摘要内容超出单条消息长度上限，已省略详情。"

_PREVIOUS_SCAN_LIMIT = 30
_MAX_WARNING_LINES = 8
_WARNING_LINE_LIMITS = (8, 4, 2, 1, 0)
_MISSING_VALUE = "缺失"
_KNOWN_ASSETS = ("BTC", "GOLD", "QQQ", "US10Y")
_SNAPSHOT_ID_RE = re.compile(r"^snap_\d{8}T\d{6}Z_[0-9a-f]{8}$")
_HOOK_TOKEN_RE = re.compile(r"(/open-apis/bot/v2/hook/)[A-Za-z0-9_-]+")
_ET_TZ = ZoneInfo("America/New_York")
_LOGGER = logging.getLogger("src.notifications.feishu")


def _scrub_hook_token(value: Any) -> Any:
    text = str(value)
    if "/open-apis/bot/v2/hook/" not in text:
        return value
    redacted = _HOOK_TOKEN_RE.sub(r"\1<redacted>", text)
    return redacted if redacted != text else value


class _FeishuHookRedactionFilter(logging.Filter):
    """Strip Feishu webhook tokens from HTTP client log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _scrub_hook_token(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(_scrub_hook_token(arg) for arg in record.args)
        elif isinstance(record.args, dict):
            record.args = {key: _scrub_hook_token(val) for key, val in record.args.items()}
        return True


def _install_httpx_log_redaction() -> None:
    for name in ("httpx", "httpcore"):
        target = logging.getLogger(name)
        if not any(isinstance(f, _FeishuHookRedactionFilter) for f in target.filters):
            target.addFilter(_FeishuHookRedactionFilter())


_install_httpx_log_redaction()

_KNOWN_SERIES_LABELS: frozenset[str] = (
    TIER1_BACKBONE_SERIES
    | TIER2_OVERLAY_SERIES
    | frozenset({"HMM_REGIME", "FUTURES:MOCK", "DEANCHOR:QQQ_VS_REAL10Y"})
)

_PLUMBING_LABELS: dict[str, str] = {
    "GREEN": "GREEN（正常）",
    "AMBER": "AMBER（关注）",
    "RED": "RED（警戒）",
}
_REGIME_LABELS: dict[str, str] = {
    "CALM": "CALM（平静）",
    "FRICTION": "FRICTION（摩擦）",
    "DELEVERAGING": "DELEVERAGING（去杠杆）",
}
_TAG_LABELS: dict[str, str] = {
    "ORDERLY_REPRICING": "ORDERLY_REPRICING（有序重定价）",
    "LIQUIDITY_DRIVEN_MELTUP": "LIQUIDITY_DRIVEN_MELTUP（流动性驱动融涨）",
    "HIGH_FRAGILITY_PHASE_TRANSITION": "HIGH_FRAGILITY_PHASE_TRANSITION（高脆弱相变）",
    "FORCED_LIQUIDATION_EXHAUSTION": "FORCED_LIQUIDATION_EXHAUSTION（被动去杠杆衰竭）",
}
_HEADER_COLORS: dict[str, str] = {"GREEN": "green", "AMBER": "orange", "RED": "red"}
_WARNING_CODE_LABELS: dict[str, str] = {
    "ASIA_SESSION_INTRADAY_UNAVAILABLE": "亚洲时段盘中数据不可用",
    "AUCTION_TERM_UNAVAILABLE": "国债拍卖期限数据不可用",
    "BSADF_COMPUTE_DEGRADED": "BSADF 计算降级",
    "CFTC_SERIES_UNAVAILABLE": "CFTC 持仓数据不可用",
    "CFTC_WINDOW_PARTIAL": "CFTC 窗口不完整",
    "CROSS_VALIDATION_TAG_UNAVAILABLE": "交叉验证标签不可用",
    "DEANCHOR_INSUFFICIENT_HISTORY": "脱锚轨历史不足",
    "FALLBACK_BASELINE_VOL_CORR": "波动率相关性使用回退基准",
    "FORBIDDEN_NET_LIQ_SERIES": "净流动性序列不合规",
    "FUTURES_MOCK_PROVIDER_ACTIVE": "期货报价使用模拟源",
    "GCF_FALLBACK_TO_OFR_DVP": "GCF 回退至 OFR 回购利率",
    "HMM_FEATURE_MISSING_DROPPED": "HMM 特征缺失已剔除",
    "HMM_INSUFFICIENT_HISTORY": "HMM 历史不足",
    "HMM_MARKET_INTERSECTION_SHORT": "HMM 市场交集窗口偏短",
    "INSUFFICIENT_HISTORY_FOR_CRITICALITY": "临界态历史不足",
    "INSUFFICIENT_HISTORY_FOR_LPPLS_POS": "LPPLS 正泡沫历史不足",
    "INSUFFICIENT_HISTORY_FOR_LPPLS_NEG": "LPPLS 负泡沫历史不足",
    "LPPLS_WINDOW_TRUNCATED_POS": "LPPLS 正泡沫窗口截断",
    "LPPLS_WINDOW_TRUNCATED_NEG": "LPPLS 负泡沫窗口截断",
    "MISSING_BSADF_CV_CACHE": "BSADF 临界值缓存缺失",
    "NET_LIQUIDITY_UNAVAILABLE": "净流动性数据不可用",
    "NO_PERSISTED_SNAPSHOT": "无已落盘快照",
    "NO_VISIBLE_OBSERVATIONS": "无可见观测",
    "RDE_UNAVAILABLE": "RDE 数据不可用",
    "REAL_10Y_DATE_MISMATCH": "实际 10Y 日期不匹配",
    "SPY_TLT_CORR_WINDOW_PARTIAL": "SPY/TLT 相关性窗口不完整",
    "SPY_TLT_STATS_UNAVAILABLE": "SPY/TLT 统计不可用",
    "SRF_UNAVAILABLE": "SRF 数据不可用",
    "SRF_WINDOW_PARTIAL": "SRF 窗口不完整",
}


class NotificationProjectionError(RuntimeError):
    """Raised when a facts payload cannot be projected into the public DTO."""


class NotificationWarningDTO(BaseModel):
    """Whitelisted data-freshness warning with mapped labels only."""

    severity: WarningSeverityLiteral
    code_label: str
    series_label: str | None = None


class NotificationRegimeDTO(BaseModel):
    """Whitelisted regime state plus pending-transition annotation."""

    regime_state: RegimeStateLiteral
    source: RegimeSourceLiteral
    pending_regime: RegimeStateLiteral | None = None
    pending_streak_days: int = Field(default=0, ge=0)


class NotificationFactsDTO(BaseModel):
    """Strict outbound projection of a facts snapshot (no private fields)."""

    snapshot_id: str
    as_of_utc: datetime
    plumbing_status: PlumbingStatusLiteral
    regime: NotificationRegimeDTO
    cross_validation_tags: dict[str, CrossValidationTagLiteral]
    warnings: list[NotificationWarningDTO]


class PublicStateChange(BaseModel):
    """Single confirmed public-state change against the baseline snapshot."""

    field: Literal["plumbing_status", "regime_state", "cross_validation_tags"]
    asset: str | None = None
    previous_value: str
    current_value: str


class FeishuDeliveryResult(BaseModel):
    """Structured delivery outcome for one bounded send attempt."""

    status: Literal["DISABLED", "SKIPPED", "ACCEPTED", "REJECTED", "UNKNOWN"]
    reason_code: str
    safe_provider_code: int | None = None
    elapsed_s: float = 0.0


def project_facts_payload(payload: FactsPayload) -> NotificationFactsDTO:
    """Project a full facts payload onto the public notification whitelist."""
    snapshot_id = payload.snapshot_id
    if not isinstance(snapshot_id, str) or not _SNAPSHOT_ID_RE.fullmatch(snapshot_id):
        raise NotificationProjectionError("snapshot_id 格式非法")
    as_of_utc = ensure_utc_timestamp(payload.as_of_timestamp)
    tags: dict[str, CrossValidationTagLiteral] = {}
    for asset in _KNOWN_ASSETS:
        tag = payload.cross_validation_tags.get(asset)
        if tag is not None:
            tags[asset] = tag
    regime = payload.regime
    warnings = [
        NotificationWarningDTO(
            severity=w.severity,
            code_label=_WARNING_CODE_LABELS.get(w.code, UNKNOWN_WARNING_LABEL),
            series_label=(
                w.series_id if w.series_id is not None and w.series_id in _KNOWN_SERIES_LABELS else None
            ),
        )
        for w in payload.data_freshness_warnings
    ]
    return NotificationFactsDTO(
        snapshot_id=snapshot_id,
        as_of_utc=as_of_utc,
        plumbing_status=payload.plumbing_status,
        regime=NotificationRegimeDTO(
            regime_state=regime.regime_state,
            source=regime.source,
            pending_regime=regime.pending_regime,
            pending_streak_days=max(int(regime.pending_streak_days), 0),
        ),
        cross_validation_tags=tags,
        warnings=warnings,
    )


def project_snapshot_record(record: FactsSnapshotRecord) -> NotificationFactsDTO:
    """Validate a stored snapshot payload and project it onto the public DTO."""
    try:
        payload = FactsPayload.model_validate(record.payload)
    except ValidationError:
        raise NotificationProjectionError("快照载荷校验失败") from None
    return project_facts_payload(payload)


def capture_previous_public_state(
    db: MacroFlowDB,
    *,
    before_as_of: datetime,
) -> NotificationFactsDTO | None:
    """Return the latest strictly earlier-as_of snapshot projected, or None."""
    cutoff = ensure_utc_timestamp(before_as_of)
    for meta in db.list_facts_snapshots(limit=_PREVIOUS_SCAN_LIMIT):
        min_meta = ensure_utc_timestamp(meta["as_of_timestamp"])
        if min_meta >= cutoff:
            continue
        record = db.get_facts_snapshot_by_id(meta["snapshot_id"])
        if record is None:
            return None
        return project_snapshot_record(record)
    return None


def compare_public_state(
    previous: NotificationFactsDTO | None,
    current: NotificationFactsDTO,
) -> list[PublicStateChange] | None:
    """Compare only confirmed public fields; None means no baseline."""
    if previous is None:
        return None
    changes: list[PublicStateChange] = []
    if previous.plumbing_status != current.plumbing_status:
        changes.append(
            PublicStateChange(
                field="plumbing_status",
                previous_value=previous.plumbing_status,
                current_value=current.plumbing_status,
            )
        )
    if previous.regime.regime_state != current.regime.regime_state:
        changes.append(
            PublicStateChange(
                field="regime_state",
                previous_value=previous.regime.regime_state,
                current_value=current.regime.regime_state,
            )
        )
    assets = sorted(set(previous.cross_validation_tags) | set(current.cross_validation_tags))
    for asset in assets:
        prev_tag = previous.cross_validation_tags.get(asset, _MISSING_VALUE)
        cur_tag = current.cross_validation_tags.get(asset, _MISSING_VALUE)
        if prev_tag != cur_tag:
            changes.append(
                PublicStateChange(
                    field="cross_validation_tags",
                    asset=asset,
                    previous_value=prev_tag,
                    current_value=cur_tag,
                )
            )
    return changes


def build_feishu_signature(timestamp: str, secret: str) -> str:
    """Official custom-bot signature: base64(HMAC-SHA256(key=f"{ts}\\n{secret}", msg=""))."""
    key = f"{timestamp}\n{secret}".encode()
    digest = hmac.new(key, b"", hashlib.sha256).digest()
    return base64.b64encode(digest).decode("ascii")


def _utc_text(dt: datetime) -> str:
    return f"{dt:%Y-%m-%d %H:%M} UTC"


def _et_text(dt: datetime) -> str:
    et = dt.astimezone(_ET_TZ)
    return f"{et:%Y-%m-%d %H:%M %Z}"


def _compute_status_text(compute_status: str) -> str:
    if compute_status == "OK":
        return "OK（正常完成）"
    return f"{compute_status}（部分数据源告警，见下方数据时效）"


def render_feishu_card(
    dto: NotificationFactsDTO,
    *,
    changes: list[PublicStateChange] | None,
    baseline_as_of: datetime | None,
    compute_status: str = "OK",
    warning_line_limit: int = _MAX_WARNING_LINES,
    minimal: bool = False,
) -> dict[str, Any]:
    """Render one interactive summary card from the projected DTO only."""
    utc_text = _utc_text(dto.as_of_utc)
    et_text = _et_text(dto.as_of_utc)
    elements: list[dict[str, Any]] = [
        {"tag": "div", "text": {"tag": "plain_text", "content": CARD_DISCLAIMER}},
    ]
    if minimal:
        elements.append(
            {
                "tag": "div",
                "text": {
                    "tag": "lark_md",
                    "content": "\n".join(
                        [
                            f"**快照**：{dto.snapshot_id}",
                            f"**事实时间**：{utc_text} / {et_text}",
                            MINIMAL_CARD_TEXT,
                        ]
                    ),
                },
            }
        )
    else:
        pending = dto.regime.pending_regime
        pending_text = (
            "无"
            if pending is None
            else f"{_REGIME_LABELS[pending]}（连续 {dto.regime.pending_streak_days} 天，未确认）"
        )
        facts_lines = [
            f"**快照**：{dto.snapshot_id}",
            f"**事实时间**：{utc_text} / {et_text}",
            f"**计算状态**：{_compute_status_text(compute_status)}",
            f"**管道状态（plumbing_status）**：{_PLUMBING_LABELS[dto.plumbing_status]}",
            f"**体制（regime_state）**：{_REGIME_LABELS[dto.regime.regime_state]}（来源：{dto.regime.source}）",
            f"**待确认体制**：{pending_text}",
            "**交叉验证标签**：",
        ]
        if dto.cross_validation_tags:
            facts_lines.extend(
                f"- {asset}：{_TAG_LABELS[tag]}"
                for asset, tag in dto.cross_validation_tags.items()
            )
        else:
            facts_lines.append("- 无")

        if changes is None or baseline_as_of is None:
            change_lines = [f"**较上一快照的变化**：{NO_BASELINE_TEXT}"]
        else:
            change_lines = [
                f"**较上一快照的变化**（基准 {_utc_text(baseline_as_of)} / {_et_text(baseline_as_of)}）："
            ]
            if not changes:
                change_lines.append(NO_CHANGE_TEXT)
            else:
                for change in changes:
                    subject = (
                        f"{change.field}[{change.asset}]" if change.asset else change.field
                    )
                    change_lines.append(
                        f"- {subject}：{change.previous_value} → {change.current_value}"
                    )

        total_warnings = len(dto.warnings)
        if total_warnings == 0:
            warning_lines = ["**数据时效告警**：无"]
        else:
            warning_lines = [f"**数据时效告警**（共 {total_warnings} 条）："]
            shown = dto.warnings[: max(warning_line_limit, 0)]
            for warning in shown:
                suffix = f"（{warning.series_label}）" if warning.series_label else ""
                warning_lines.append(f"- [{warning.severity}] {warning.code_label}{suffix}")
            omitted = total_warnings - len(shown)
            if omitted > 0:
                warning_lines.append(f"- 另有 {omitted} 条已省略")

        for content in ("\n".join(facts_lines), "\n".join(change_lines), "\n".join(warning_lines)):
            elements.append(
                {"tag": "div", "text": {"tag": "lark_md", "content": content}}
            )

    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": CARD_TITLE},
            "template": _HEADER_COLORS[dto.plumbing_status],
        },
        "elements": elements,
    }


def _serialize_envelope(
    *,
    timestamp: str,
    sign: str,
    card: dict[str, Any],
) -> bytes:
    envelope = {
        "timestamp": timestamp,
        "sign": sign,
        "msg_type": "interactive",
        "card": card,
    }
    return json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _build_bounded_body(
    dto: NotificationFactsDTO,
    *,
    changes: list[PublicStateChange] | None,
    baseline_as_of: datetime | None,
    compute_status: str,
    timestamp: str,
    sign: str,
) -> bytes:
    body = b""
    for limit in _WARNING_LINE_LIMITS:
        card = render_feishu_card(
            dto,
            changes=changes,
            baseline_as_of=baseline_as_of,
            compute_status=compute_status,
            warning_line_limit=limit,
        )
        body = _serialize_envelope(timestamp=timestamp, sign=sign, card=card)
        if len(body) <= FEISHU_CARD_MAX_BYTES:
            return body
    card = render_feishu_card(
        dto,
        changes=None,
        baseline_as_of=None,
        compute_status=compute_status,
        warning_line_limit=0,
        minimal=True,
    )
    return _serialize_envelope(timestamp=timestamp, sign=sign, card=card)


def _classify_response(status_code: int, raw_body: bytes) -> FeishuDeliveryResult:
    if not 200 <= status_code < 300:
        return FeishuDeliveryResult(
            status="REJECTED",
            reason_code="http_error",
            safe_provider_code=status_code,
        )
    try:
        parsed = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return FeishuDeliveryResult(status="UNKNOWN", reason_code="inconclusive_response")
    if not isinstance(parsed, dict):
        return FeishuDeliveryResult(status="UNKNOWN", reason_code="inconclusive_response")
    code = parsed.get("code")
    if type(code) is not int:
        return FeishuDeliveryResult(status="UNKNOWN", reason_code="inconclusive_response")
    if code == 0:
        return FeishuDeliveryResult(
            status="ACCEPTED",
            reason_code="provider_accepted",
            safe_provider_code=0,
        )
    return FeishuDeliveryResult(
        status="REJECTED",
        reason_code="business_rejected",
        safe_provider_code=code,
    )


def log_delivery(result: FeishuDeliveryResult, *, snapshot_id: str | None) -> None:
    """Log safe delivery metadata only (never secrets, tokens, or payload text)."""
    _LOGGER.info(
        "feishu_notification status=%s reason=%s provider_code=%s elapsed_s=%.4f snapshot_id=%s",
        result.status,
        result.reason_code,
        result.safe_provider_code,
        result.elapsed_s,
        snapshot_id or "-",
    )


def send_feishu_notification(
    dto: NotificationFactsDTO,
    *,
    settings: Settings,
    previous: NotificationFactsDTO | None = None,
    compute_status: str = "OK",
    now: datetime | None = None,
    client: httpx.Client | None = None,
) -> FeishuDeliveryResult:
    """Perform one bounded Feishu custom-bot send with zero automatic retries."""
    webhook = settings.feishu_webhook_url
    secret = settings.feishu_signing_secret
    if webhook is None or secret is None:
        result = FeishuDeliveryResult(status="DISABLED", reason_code="not_configured")
        log_delivery(result, snapshot_id=dto.snapshot_id)
        return result

    send_now = ensure_utc_timestamp(now) if now is not None else datetime.now(UTC)
    if (send_now - dto.as_of_utc).total_seconds() > FEISHU_FRESHNESS_WINDOW_S:
        result = FeishuDeliveryResult(status="SKIPPED", reason_code="stale_snapshot")
        log_delivery(result, snapshot_id=dto.snapshot_id)
        return result

    changes = compare_public_state(previous, dto)
    baseline_as_of = previous.as_of_utc if previous is not None else None
    timestamp = str(int(send_now.timestamp()))
    sign = build_feishu_signature(timestamp, secret.get_secret_value())
    body = _build_bounded_body(
        dto,
        changes=changes,
        baseline_as_of=baseline_as_of,
        compute_status=compute_status,
        timestamp=timestamp,
        sign=sign,
    )

    owns_client = client is None
    http_client = (
        httpx.Client(
            timeout=httpx.Timeout(settings.feishu_timeout_seconds),
            follow_redirects=False,
        )
        if owns_client
        else client
    )
    t0 = time.perf_counter()
    try:
        with http_client.stream(
            "POST",
            webhook.get_secret_value(),
            content=body,
            headers={"Content-Type": "application/json; charset=utf-8"},
            follow_redirects=False,
        ) as response:
            status_code = response.status_code
            if not 200 <= status_code < 300:
                result = _classify_response(status_code, b"")
            else:
                chunks: list[bytes] = []
                total = 0
                too_large = False
                for chunk in response.iter_bytes():
                    total += len(chunk)
                    if total > FEISHU_RESPONSE_MAX_BYTES:
                        too_large = True
                        break
                    chunks.append(chunk)
                if too_large:
                    result = FeishuDeliveryResult(
                        status="UNKNOWN", reason_code="response_too_large"
                    )
                else:
                    result = _classify_response(status_code, b"".join(chunks))
    except httpx.TimeoutException:
        result = FeishuDeliveryResult(status="UNKNOWN", reason_code="timeout")
    except httpx.HTTPError:
        result = FeishuDeliveryResult(status="UNKNOWN", reason_code="transport_error")
    except httpx.InvalidURL:
        result = FeishuDeliveryResult(status="UNKNOWN", reason_code="transport_error")
    finally:
        if owns_client:
            http_client.close()

    result = result.model_copy(
        update={"elapsed_s": round(time.perf_counter() - t0, 4)}
    )
    log_delivery(result, snapshot_id=dto.snapshot_id)
    return result
