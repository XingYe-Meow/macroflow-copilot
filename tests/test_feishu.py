"""Offline unit tests for the Feishu notification boundary (zero real network)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from src.analytics.models import (
    CriticalitySummaryReport,
    CrossValidationDecision,
    CurveQuadrantResult,
    DataFreshnessWarning,
    FactsPayload,
    FxOffshoreReport,
    LiquidityPlumbingReport,
    PositioningFlowsReport,
    RatesCreditReport,
    RegimeAssessment,
    RiskControlsReport,
    ThesisKillSwitchEvaluation,
    TripleSelloffDiagnostic,
)
from src.config.settings import Settings
from src.notifications.feishu import (
    FEISHU_CARD_MAX_BYTES,
    FEISHU_RESPONSE_MAX_BYTES,
    NotificationProjectionError,
    build_feishu_signature,
    capture_previous_public_state,
    compare_public_state,
    project_facts_payload,
    render_feishu_card,
    send_feishu_notification,
)
from src.storage.db import MacroFlowDB
from src.storage.models import FactsSnapshotRecord

SYNTHETIC_HOOK = (
    "https://open.feishu.cn/open-apis/bot/v2/hook/00000000-0000-0000-0000-000000000000"
)
SYNTHETIC_SECRET = "{{SECRET_zx81kd7v}}"
SNAPSHOT_ID = "snap_20261218T221500Z_0a1b2c3d"
AS_OF = datetime(2026, 12, 18, 22, 15, 0, tzinfo=UTC)
NOW = datetime(2026, 12, 18, 22, 40, 0, tzinfo=UTC)
CANARIES = (
    "CANARY_METADATA_4d0e",
    "CANARY_ACTION_SUMMARY_1a2b",
    "CANARY_THESIS_ID_2c3d",
    "CANARY_INSTRUMENT_3e4f",
    "CANARY_WARNING_MESSAGE_5f6a",
    "CANARY_UNKNOWN_CODE_7b8c",
)


@pytest.fixture(autouse=True)
def _clean_feishu_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("FEISHU_WEBHOOK_URL", "FEISHU_SIGNING_SECRET", "FEISHU_TIMEOUT_SECONDS"):
        monkeypatch.delenv(key, raising=False)


def make_settings(
    *,
    webhook: str | None = SYNTHETIC_HOOK,
    secret: str | None = SYNTHETIC_SECRET,
    timeout: float = 3.0,
) -> Settings:
    return Settings(
        _env_file=None,
        FEISHU_WEBHOOK_URL=webhook,
        FEISHU_SIGNING_SECRET=secret,
        FEISHU_TIMEOUT_SECONDS=timeout,
        FRED_API_KEY=None,
        CFTC_APP_TOKEN=None,
        DATABENTO_API_KEY=None,
    )


def make_warning(
    *,
    code: str = "MISSING_BSADF_CV_CACHE",
    severity: str = "DEGRADED",
    series_id: str | None = "MKT:QQQ",
    message: str = "CANARY_WARNING_MESSAGE_5f6a",
) -> DataFreshnessWarning:
    return DataFreshnessWarning(code=code, severity=severity, series_id=series_id, message=message)


def make_payload(
    *,
    snapshot_id: str = SNAPSHOT_ID,
    as_of: datetime = AS_OF,
    plumbing_status: str = "GREEN",
    regime_state: str = "CALM",
    source: str = "HMM_3STATE_GAUSSIAN",
    pending_regime: str | None = None,
    pending_streak_days: int = 0,
    probs: dict[str, float] | None = None,
    tags: dict[str, str] | None = None,
    warnings: list[DataFreshnessWarning] | None = None,
) -> FactsPayload:
    regime = RegimeAssessment(
        regime_state=regime_state,
        raw_regime_state=regime_state,
        regime_probs=probs or {"CALM": 0.7, "FRICTION": 0.2, "DELEVERAGING": 0.1},
        source=source,
        pending_regime=pending_regime,
        pending_streak_days=pending_streak_days,
    )
    risk_controls = RiskControlsReport(
        cross_validation_decisions={
            "QQQ": CrossValidationDecision(
                asset_key="QQQ",
                tag="ORDERLY_REPRICING",
                action_summary="CANARY_ACTION_SUMMARY_1a2b",
            )
        },
        active_thesis_evaluations=[
            ThesisKillSwitchEvaluation(
                thesis_id="CANARY_THESIS_ID_2c3d",
                instrument="CANARY_INSTRUMENT_3e4f",
                direction="LONG",
                current_status="ACTIVE",
                triggered_any=False,
                recommended_status="ACTIVE",
            )
        ],
        any_kill_switch_triggered=True,
    )
    return FactsPayload(
        snapshot_id=snapshot_id,
        as_of_timestamp=as_of,
        plumbing_status=plumbing_status,
        regime=regime,
        cross_validation_tags=tags
        or {
            "QQQ": "ORDERLY_REPRICING",
            "GOLD": "LIQUIDITY_DRIVEN_MELTUP",
            "US10Y": "ORDERLY_REPRICING",
            "BTC": "ORDERLY_REPRICING",
        },
        risk_controls=risk_controls,
        liquidity_plumbing=LiquidityPlumbingReport(
            as_of_timestamp=as_of, plumbing_status=plumbing_status
        ),
        rates_credit=RatesCreditReport(
            as_of_timestamp=as_of,
            quadrant_5d=CurveQuadrantResult(horizon_days=5),
            quadrant_20d=CurveQuadrantResult(horizon_days=20),
        ),
        fx_offshore=FxOffshoreReport(
            as_of_timestamp=as_of, triple_selloff=TripleSelloffDiagnostic()
        ),
        positioning_flows=PositioningFlowsReport(as_of_timestamp=as_of),
        criticality=CriticalitySummaryReport(as_of_timestamp=as_of),
        data_freshness_warnings=warnings or [],
        metadata={"canary": "CANARY_METADATA_4d0e"},
    )


def make_record(payload: FactsPayload) -> FactsSnapshotRecord:
    return FactsSnapshotRecord(
        snapshot_id=payload.snapshot_id,
        as_of_timestamp=payload.as_of_timestamp,
        regime_state=payload.regime.regime_state,
        regime_probs=payload.regime.regime_probs,
        plumbing_status=payload.plumbing_status,
        payload=payload.model_dump(mode="json"),
    )


class RecordingTransport:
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


def card_text(card: dict[str, Any]) -> str:
    return json.dumps(card, ensure_ascii=False)


# --- S1: Settings configuration boundary (C01, C02) ---


def test_settings_default_disabled_and_empty_strings_normalize() -> None:
    default = Settings(_env_file=None)
    assert default.feishu_webhook_url is None
    assert default.feishu_signing_secret is None
    assert default.feishu_timeout_seconds == 3.0

    blank = make_settings(webhook="", secret="")
    assert blank.feishu_webhook_url is None
    assert blank.feishu_signing_secret is None

    configured = make_settings()
    assert configured.feishu_webhook_url is not None
    assert configured.feishu_signing_secret is not None
    assert SYNTHETIC_SECRET not in repr(configured)
    assert SYNTHETIC_SECRET not in str(configured.model_dump())
    assert "00000000-0000-0000-0000-000000000000" not in repr(configured)


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://open.feishu.cn/open-apis/bot/v2/hook/canary-hook-token",
        "https://evil.example.com/open-apis/bot/v2/hook/canary-hook-token",
        "https://open.feishu.cn.evil.example.com/open-apis/bot/v2/hook/canary-hook-token",
        "https://user@open.feishu.cn/open-apis/bot/v2/hook/canary-hook-token",
        "https://open.feishu.cn:443/open-apis/bot/v2/hook/canary-hook-token",
        "https://open.feishu.cn/open-apis/bot/v2/hook/canary-hook-token?x=1",
        "https://open.feishu.cn/open-apis/bot/v2/hook/canary-hook-token#frag",
        "https://open.feishu.cn/open-apis/bot/v2/hook/",
        "https://open.feishu.cn/open-apis/bot/v2/hook/canary-hook-token/extra",
        "https://open.feishu.cn/webhook/canary-hook-token",
        "not-a-url-canary-hook-token",
        "https://open.feishu.cn/open-apis/bot/v2/hook/canary-hook-token\n",
        "https://open.feishu.cn/open-apis/bot/v2/hook/canary-hook-token\r\n",
        "https://open.feishu.cn/open-apis/bot/v2/hook/canary-hook-token\t",
        " https://open.feishu.cn/open-apis/bot/v2/hook/canary-hook-token",
        "https://open.feishu.cn:CANARY_PORT_9f8e/open-apis/bot/v2/hook/canary-hook-token",
        "https://open.feishu.cn:99999/open-apis/bot/v2/hook/canary-hook-token",
        "https://@open.feishu.cn/open-apis/bot/v2/hook/canary-hook-token",
        "https://:@open.feishu.cn/open-apis/bot/v2/hook/canary-hook-token",
    ],
)
def test_settings_rejects_invalid_webhook_urls_without_echo(bad_url: str) -> None:
    with pytest.raises(ValidationError) as exc:
        make_settings(webhook=bad_url)
    text = str(exc.value)
    assert "canary-hook-token" not in text
    assert "CANARY" not in text.upper()
    assert "FEISHU_WEBHOOK_URL 格式无效" in text


def test_settings_rejects_half_config_and_timeout_bounds_without_secret_echo() -> None:
    with pytest.raises(ValidationError) as exc:
        make_settings(webhook=SYNTHETIC_HOOK, secret=None)
    assert SYNTHETIC_SECRET not in str(exc.value)

    with pytest.raises(ValidationError) as exc2:
        make_settings(webhook=None, secret=SYNTHETIC_SECRET)
    assert SYNTHETIC_SECRET not in str(exc2.value)

    for bad_timeout in (0.0, -1.0, 5.01):
        with pytest.raises(ValidationError):
            make_settings(timeout=bad_timeout)
    assert make_settings(timeout=5.0).feishu_timeout_seconds == 5.0


# --- S2: whitelist projection, card, signature, HTTP boundary ---


def test_projection_whitelist_blocks_private_canaries_and_unknown_codes() -> None:
    payload = make_payload(
        warnings=[
            make_warning(),
            make_warning(
                code="CANARY_UNKNOWN_CODE_7b8c",
                severity="WARNING",
                series_id="CANARY_SERIES_9z1",
            ),
        ]
    )
    dto = project_facts_payload(payload)
    assert set(dto.model_dump().keys()) == {
        "snapshot_id",
        "as_of_utc",
        "plumbing_status",
        "regime",
        "cross_validation_tags",
        "warnings",
    }
    assert list(dto.cross_validation_tags.keys()) == ["BTC", "GOLD", "QQQ", "US10Y"]
    card = render_feishu_card(
        dto, changes=None, baseline_as_of=None, compute_status="OK"
    )
    text = card_text(card)
    dump = dto.model_dump_json()
    for canary in CANARIES:
        assert canary not in dump
        assert canary not in text
    assert "CANARY_SERIES_9z1" not in text
    assert "CANARY_UNKNOWN_CODE_7b8c" not in text
    assert dto.warnings[1].code_label == "未分类数据时效告警"
    assert dto.warnings[0].series_label == "MKT:QQQ"


def test_projection_fact_accuracy_and_timezone_display() -> None:
    dto = project_facts_payload(make_payload())
    card = render_feishu_card(dto, changes=None, baseline_as_of=None, compute_status="OK")
    text = card_text(card)
    assert SNAPSHOT_ID in text
    assert f"**快照**：{SNAPSHOT_ID}" in text
    assert "2026-12-18 22:15 UTC" in text
    assert "2026-12-18 17:15 EST" in text
    assert "GREEN（正常）" in text
    assert "CALM（平静）" in text
    assert "HMM_3STATE_GAUSSIAN" in text
    assert "只读研究信息，不是交易执行或人工批准" in text

    summer = datetime(2026, 7, 15, 20, 15, tzinfo=UTC)
    summer_dto = project_facts_payload(
        make_payload(
            as_of=summer,
            plumbing_status="RED",
            regime_state="DELEVERAGING",
            source="FALLBACK_PLUMBING_PROXY",
            pending_regime="FRICTION",
            pending_streak_days=2,
            tags={"QQQ": "HIGH_FRAGILITY_PHASE_TRANSITION"},
        )
    )
    summer_text = card_text(
        render_feishu_card(summer_dto, changes=None, baseline_as_of=None, compute_status="OK")
    )
    assert "2026-07-15 16:15 EDT" in summer_text
    assert "RED（警戒）" in summer_text
    assert "DELEVERAGING（去杠杆）" in summer_text
    assert "FALLBACK_PLUMBING_PROXY" in summer_text
    assert "FRICTION（摩擦）" in summer_text
    assert "连续 2 天" in summer_text
    assert "HIGH_FRAGILITY_PHASE_TRANSITION" in summer_text
    assert summer_text != text

    shifted = card_text(
        render_feishu_card(
            project_facts_payload(make_payload(as_of=AS_OF + timedelta(hours=3))),
            changes=None,
            baseline_as_of=None,
            compute_status="OK",
        )
    )
    assert shifted != text


def test_signature_fixed_vector_and_wrong_formula_control() -> None:
    timestamp = "1734567890"
    secret = "test-signing-secret-vector"
    expected = "+/MciPhk8NuakIGlXVgMAaV/z1yHJFO4EQiD1E7Qjxs="  # openssl-verified vector

    independent = base64.b64encode(
        hmac.new(f"{timestamp}\n{secret}".encode(), b"", hashlib.sha256).digest()
    ).decode("ascii")
    assert independent == expected
    assert build_feishu_signature(timestamp, secret) == expected

    wrong_formula = base64.b64encode(
        hmac.new(secret.encode("utf-8"), timestamp.encode("utf-8"), hashlib.sha256).digest()
    ).decode("ascii")
    assert wrong_formula != expected
    assert build_feishu_signature(timestamp, secret) != wrong_formula
    assert build_feishu_signature("1734567891", secret) != expected
    assert build_feishu_signature(timestamp, secret + "x") != expected


@pytest.mark.parametrize(
    ("status_code", "body", "expected_status", "expected_provider"),
    [
        (200, {"code": 0}, "ACCEPTED", 0),
        (200, {"code": 0, "msg": "success", "data": {}}, "ACCEPTED", 0),
        (200, {"code": 19001, "msg": "bad"}, "REJECTED", 19001),
        (200, {"code": "0"}, "UNKNOWN", None),
        (200, {"code": False}, "UNKNOWN", None),
        (200, {"code": 0.0}, "UNKNOWN", None),
        (200, {"code": None}, "UNKNOWN", None),
        (200, {"StatusCode": 0, "StatusMessage": "success"}, "UNKNOWN", None),
        (200, {"msg": "missing code"}, "UNKNOWN", None),
        (200, [], "UNKNOWN", None),
        (200, "not-json", "UNKNOWN", None),
        (400, {"code": 0, "msg": "bad request"}, "REJECTED", 400),
        (500, "oops", "REJECTED", 500),
        (302, "", "REJECTED", 302),
    ],
)
def test_response_strict_acceptance_matrix(
    status_code: int,
    body: Any,
    expected_status: str,
    expected_provider: int | None,
) -> None:
    def responder(request: httpx.Request) -> httpx.Response:
        if isinstance(body, str):
            return httpx.Response(
                status_code, content=body.encode("utf-8"), headers={"Location": "https://evil.example/next"}
            )
        return httpx.Response(status_code, json=body, headers={"Location": "https://evil.example/next"})

    transport = RecordingTransport(responder)
    client = transport.client()
    try:
        result = send_feishu_notification(
            project_facts_payload(make_payload()),
            settings=make_settings(),
            now=NOW,
            client=client,
        )
    finally:
        client.close()
    assert result.status == expected_status
    assert result.safe_provider_code == expected_provider
    assert len(transport.requests) == 1
    assert str(transport.requests[0].url) == SYNTHETIC_HOOK
    assert transport.requests[0].method == "POST"


def test_redirect_not_followed_even_when_injected_client_follows() -> None:
    requests: list[httpx.Request] = []

    def responder(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                302, headers={"Location": "https://evil.example/next"}
            )
        return httpx.Response(200, json={"code": 0, "msg": "success"})

    client = httpx.Client(
        transport=httpx.MockTransport(responder),
        trust_env=False,
        follow_redirects=True,
    )
    try:
        result = send_feishu_notification(
            project_facts_payload(make_payload()),
            settings=make_settings(),
            now=NOW,
            client=client,
        )
    finally:
        client.close()
    assert result.status == "REJECTED"
    assert result.reason_code == "http_error"
    assert result.safe_provider_code == 302
    assert len(requests) == 1
    assert str(requests[0].url) == SYNTHETIC_HOOK
    assert requests[0].method == "POST"


def test_timeout_and_transport_errors_unknown_zero_retry_and_safe_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    for exc in (httpx.ReadTimeout("read-timeout"), httpx.ConnectError("connect-boom")):
        def responder(request: httpx.Request, exc: Exception = exc) -> httpx.Response:
            raise exc

        transport = RecordingTransport(responder)
        client = transport.client()
        caplog.set_level(logging.INFO)
        try:
            result = send_feishu_notification(
                project_facts_payload(make_payload()),
                settings=make_settings(),
                now=NOW,
                client=client,
            )
        finally:
            client.close()
        assert result.status == "UNKNOWN"
        assert len(transport.requests) == 1
        dumped = result.model_dump_json()
        assert SYNTHETIC_SECRET not in dumped
        assert "00000000-0000-0000-0000-000000000000" not in dumped
        assert "feishu_notification status=UNKNOWN" in caplog.text
        assert SYNTHETIC_SECRET not in caplog.text
        assert "00000000-0000-0000-0000-000000000000" not in caplog.text
        caplog.clear()


def test_sender_maps_invalid_url_to_transport_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = Settings.model_construct(
        feishu_webhook_url=SecretStr(SYNTHETIC_HOOK + "\n"),
        feishu_signing_secret=SecretStr(SYNTHETIC_SECRET),
    )
    transport = RecordingTransport()
    client = transport.client()
    caplog.set_level(logging.INFO)
    try:
        result = send_feishu_notification(
            project_facts_payload(make_payload()),
            settings=settings,
            now=NOW,
            client=client,
        )
    finally:
        client.close()
    assert result.status == "UNKNOWN"
    assert result.reason_code == "transport_error"
    assert len(transport.requests) == 0
    assert "feishu_notification status=UNKNOWN" in caplog.text
    assert SYNTHETIC_SECRET not in caplog.text
    assert "00000000-0000-0000-0000-000000000000" not in caplog.text


def test_disabled_zero_network_and_configured_one_request() -> None:
    transport = RecordingTransport()
    client = transport.client()
    try:
        disabled = send_feishu_notification(
            project_facts_payload(make_payload()),
            settings=make_settings(webhook=None, secret=None),
            now=NOW,
            client=client,
        )
        assert disabled.status == "DISABLED"
        assert len(transport.requests) == 0

        accepted = send_feishu_notification(
            project_facts_payload(make_payload()),
            settings=make_settings(),
            now=NOW,
            client=client,
        )
        assert accepted.status == "ACCEPTED"
        assert len(transport.requests) == 1
    finally:
        client.close()


def test_request_bounded_with_omission_counts_and_send_time_signature() -> None:
    warnings = [make_warning() for _ in range(500)]
    transport = RecordingTransport()
    client = transport.client()
    try:
        result = send_feishu_notification(
            project_facts_payload(make_payload(warnings=warnings)),
            settings=make_settings(),
            now=NOW,
            client=client,
        )
    finally:
        client.close()
    assert result.status == "ACCEPTED"
    body = transport.requests[0].content
    assert len(body) <= FEISHU_CARD_MAX_BYTES
    text = body.decode("utf-8")
    assert SNAPSHOT_ID in text
    assert "2026-12-18 22:15 UTC" in text
    assert "已省略" in text
    assert "共 500 条" in text

    envelope = json.loads(text)
    timestamp = envelope["timestamp"]
    assert timestamp == str(int(NOW.timestamp()))
    assert timestamp != str(int(AS_OF.timestamp()))
    assert envelope["sign"] == build_feishu_signature(timestamp, SYNTHETIC_SECRET)
    assert envelope["msg_type"] == "interactive"


def test_oversized_response_body_marks_unknown() -> None:
    big = b'{"code":0,"msg":"' + b"x" * (FEISHU_RESPONSE_MAX_BYTES + 100) + b'"}'
    transport = RecordingTransport(lambda request: httpx.Response(200, content=big))
    client = transport.client()
    try:
        result = send_feishu_notification(
            project_facts_payload(make_payload()),
            settings=make_settings(),
            now=NOW,
            client=client,
        )
    finally:
        client.close()
    assert result.status == "UNKNOWN"
    assert result.reason_code == "response_too_large"
    assert len(transport.requests) == 1


def test_stale_snapshot_skipped_zero_network() -> None:
    transport = RecordingTransport()
    client = transport.client()
    try:
        result = send_feishu_notification(
            project_facts_payload(make_payload(as_of=AS_OF)),
            settings=make_settings(),
            now=AS_OF + timedelta(minutes=61),
            client=client,
        )
    finally:
        client.close()
    assert result.status == "SKIPPED"
    assert result.reason_code == "stale_snapshot"
    assert len(transport.requests) == 0


def test_partial_warning_shown_explicitly_not_as_healthy() -> None:
    dto = project_facts_payload(make_payload(warnings=[make_warning()]))
    degraded = card_text(
        render_feishu_card(dto, changes=None, baseline_as_of=None, compute_status="PARTIAL_WARNING")
    )
    healthy = card_text(
        render_feishu_card(dto, changes=None, baseline_as_of=None, compute_status="OK")
    )
    assert "PARTIAL_WARNING" in degraded
    assert "PARTIAL_WARNING" not in healthy
    assert "数据正常" not in degraded
    assert "MISSING_BSADF_CV_CACHE" not in degraded
    assert "BSADF 临界值缓存缺失" in degraded
    no_warn = card_text(
        render_feishu_card(
            project_facts_payload(make_payload()), changes=None, baseline_as_of=None
        )
    )
    assert "数据时效告警**：无" in no_warn


# --- S2: risk-change comparison on projected public state (C16–C20) ---


def test_change_detection_uses_only_three_confirmed_fields() -> None:
    previous = project_facts_payload(make_payload())
    next_id = "snap_20261219T221500Z_ffffffff"
    same_public_state = project_facts_payload(
        make_payload(
            snapshot_id=next_id,
            as_of=AS_OF + timedelta(days=1),
            pending_regime="FRICTION",
            pending_streak_days=3,
            probs={"CALM": 0.1, "FRICTION": 0.8, "DELEVERAGING": 0.1},
            source="FALLBACK_PLUMBING_PROXY",
            warnings=[make_warning()],
        )
    )
    assert compare_public_state(previous, same_public_state) == []
    assert compare_public_state(None, same_public_state) is None

    plumbing_changed = project_facts_payload(make_payload(plumbing_status="AMBER"))
    changes = compare_public_state(previous, plumbing_changed)
    assert changes is not None and len(changes) == 1
    assert changes[0].field == "plumbing_status"
    assert (changes[0].previous_value, changes[0].current_value) == ("GREEN", "AMBER")

    regime_changed = project_facts_payload(make_payload(regime_state="FRICTION"))
    changes = compare_public_state(previous, regime_changed)
    assert changes is not None and len(changes) == 1
    assert changes[0].field == "regime_state"
    assert (changes[0].previous_value, changes[0].current_value) == ("CALM", "FRICTION")

    tags = {"QQQ": "ORDERLY_REPRICING", "GOLD": "LIQUIDITY_DRIVEN_MELTUP", "US10Y": "ORDERLY_REPRICING", "BTC": "ORDERLY_REPRICING"}
    tags_changed = dict(tags, QQQ="HIGH_FRAGILITY_PHASE_TRANSITION")
    tag_changed = project_facts_payload(make_payload(tags=tags_changed))
    changes = compare_public_state(previous, tag_changed)
    assert changes is not None and len(changes) == 1
    assert changes[0].field == "cross_validation_tags"
    assert changes[0].asset == "QQQ"
    assert changes[0].previous_value == "ORDERLY_REPRICING"
    assert changes[0].current_value == "HIGH_FRAGILITY_PHASE_TRANSITION"


def test_change_section_renders_baseline_no_change_and_no_baseline_states() -> None:
    previous = project_facts_payload(make_payload())
    changed = project_facts_payload(make_payload(plumbing_status="AMBER"))
    card = render_feishu_card(
        changed, changes=compare_public_state(previous, changed), baseline_as_of=previous.as_of_utc
    )
    text = card_text(card)
    assert "较上一快照的变化" in text
    assert "GREEN → AMBER" in text
    assert "2026-12-18 22:15 UTC" in text
    assert "2026-12-18 17:15 EST" in text

    unchanged = render_feishu_card(
        previous, changes=[], baseline_as_of=previous.as_of_utc
    )
    assert "无已确认状态变化" in card_text(unchanged)

    no_baseline = render_feishu_card(previous, changes=None, baseline_as_of=None)
    no_baseline_text = card_text(no_baseline)
    assert "无历史基准" in no_baseline_text
    assert "无已确认状态变化" not in no_baseline_text


def test_capture_previous_public_state_strictly_earlier_as_of() -> None:
    db = MacroFlowDB(":memory:")
    db.init_schema()
    try:
        assert capture_previous_public_state(db, before_as_of=AS_OF) is None
        earlier = make_payload(
            snapshot_id="snap_20261217T221500Z_11111111",
            as_of=AS_OF - timedelta(days=1),
            plumbing_status="GREEN",
        )
        current_row = make_payload(
            snapshot_id=SNAPSHOT_ID, as_of=AS_OF, plumbing_status="RED"
        )
        future = make_payload(
            snapshot_id="snap_20261219T221500Z_22222222",
            as_of=AS_OF + timedelta(days=1),
            plumbing_status="RED",
        )
        for payload in (earlier, current_row, future):
            db.upsert_facts_snapshot(make_record(payload))
        captured = capture_previous_public_state(db, before_as_of=AS_OF)
        assert captured is not None
        assert captured.snapshot_id == "snap_20261217T221500Z_11111111"
        assert captured.plumbing_status == "GREEN"

        rerun = capture_previous_public_state(db, before_as_of=AS_OF + timedelta(days=2))
        assert rerun is not None
        assert rerun.snapshot_id == "snap_20261219T221500Z_22222222"
    finally:
        db.close()


def test_same_day_intermediate_snapshot_is_absorbed_into_baseline() -> None:
    db = MacroFlowDB(":memory:")
    db.init_schema()
    try:
        day1_post_close = make_payload(
            snapshot_id="snap_20261217T221500Z_aaaaaaaa",
            as_of=AS_OF - timedelta(days=1),
            plumbing_status="GREEN",
        )
        afternoon = make_payload(
            snapshot_id="snap_20261218T191500Z_bbbbbbbb",
            as_of=AS_OF - timedelta(hours=3),
            plumbing_status="AMBER",
        )
        db.upsert_facts_snapshot(make_record(day1_post_close))
        db.upsert_facts_snapshot(make_record(afternoon))

        baseline = capture_previous_public_state(db, before_as_of=AS_OF)
        assert baseline is not None
        assert baseline.snapshot_id == "snap_20261218T191500Z_bbbbbbbb"
        same_state = project_facts_payload(
            make_payload(snapshot_id=SNAPSHOT_ID, as_of=AS_OF, plumbing_status="AMBER")
        )
        assert compare_public_state(baseline, same_state) == []

        moved_again = project_facts_payload(
            make_payload(snapshot_id=SNAPSHOT_ID, as_of=AS_OF, plumbing_status="RED")
        )
        changes = compare_public_state(baseline, moved_again)
        assert changes is not None and [(c.previous_value, c.current_value) for c in changes] == [
            ("AMBER", "RED")
        ]
    finally:
        db.close()


def test_invalid_snapshot_id_rejected_without_echoing_input() -> None:
    payload = make_payload(snapshot_id="CANARY_BAD_SNAPSHOT_ID")
    with pytest.raises(NotificationProjectionError) as exc:
        project_facts_payload(payload)
    assert "CANARY_BAD_SNAPSHOT_ID" not in str(exc.value)
