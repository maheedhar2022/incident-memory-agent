"""Regression tests for Batch 2 HIGH hardening (#4-#9) and #11 unclosed-tag perf."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError
from pydantic import ValidationError

from app.agent import (
    _TRUNCATE_MARKER,
    _truncate_head_tail,
    diagnose_alert,
    draft_postmortem,
)
from app.config import Settings, get_settings
from app.ledger import OutcomeLedger
from app.llm import GroqLLM, LLMError
from app.main import app, limiter
from app.memory import HindsightMemory
from app.redact import sanitize_untrusted
from app.schemas import (
    DiagnoseRequest,
    FeedbackRequest,
    LLMDiagnosisOutput,
    PostmortemRequest,
    PostmortemResponse,
    RecalledMemory,
)


def _mock_llm_with_json(payload: dict) -> GroqLLM:
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
    )
    return GroqLLM(settings=Settings(_env_file=None, llm_api_key="gsk_test"), client=mock_openai)


def _dummy_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def _dummy_response(status_code: int) -> httpx.Response:
    return httpx.Response(status_code=status_code, request=_dummy_request())


# ---------------------------------------------------------------------------
# 1. Input caps & head/tail truncation (#4)
# ---------------------------------------------------------------------------


def test_diagnose_request_alert_length_cap() -> None:
    req = DiagnoseRequest(alert="a" * 8000)
    assert len(req.alert) == 8000
    with pytest.raises(ValidationError):
        DiagnoseRequest(alert="a" * 8001)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"alert": "a" * 8001},
        {"notes": "n" * 2001},
        {"real_cause": "c" * 2001},
    ],
)
def test_feedback_request_length_caps(bad_kwargs: dict[str, str]) -> None:
    base = {
        "alert": "checkout-api 500s",
        "service": "checkout-api",
        "action": "Checked logs",
        "worked": True,
    }
    with pytest.raises(ValidationError):
        FeedbackRequest(**{**base, **bad_kwargs})


def test_postmortem_request_caps() -> None:
    with pytest.raises(ValidationError):
        PostmortemRequest(alert="a" * 8001, actions=["ok"])

    with pytest.raises(ValidationError):
        PostmortemRequest(alert="ok", actions=["step"] * 21)

    ok_pm = PostmortemRequest(alert="ok", actions=["x" * 300])
    assert len(ok_pm.actions[0]) == 300

    with pytest.raises(ValidationError):
        PostmortemRequest(alert="ok", actions=["x" * 301])


def test_truncate_head_tail_preserves_short_and_keeps_both_ends_when_long() -> None:
    short = "short alert text"
    assert _truncate_head_tail(short, limit=1500) == short

    head = "HEAD_MARKER_ALPHA"
    tail = "TAIL_MARKER_OMEGA"
    long_text = f"{head} " + ("x" * 4000) + f" {tail}"
    truncated = _truncate_head_tail(long_text, limit=1500)
    assert len(truncated) <= 1500
    assert head in truncated
    assert tail in truncated
    assert _TRUNCATE_MARKER in truncated


def test_diagnose_and_postmortem_send_head_and_tail_of_long_alert() -> None:
    head = "HEAD_SENTINEL_123"
    tail = "TAIL_SENTINEL_987"
    long_alert = f"{head} " + ("m" * 4964) + f" {tail}"
    assert len(long_alert) == 5000

    mock_memory = MagicMock(spec=HindsightMemory)
    mock_memory.recall_incidents.return_value = []

    diag_llm = _mock_llm_with_json(
        {
            "likely_cause": "No relevant past incident.",
            "steps": [{"step": "Check logs", "risk": "read-only"}],
            "avoid": [],
            "evidence": [],
            "confidence": "low",
        }
    )
    diagnose_alert(alert=long_alert, use_memory=False, memory=mock_memory, llm=diag_llm)
    diag_prompt = diag_llm.client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert head in diag_prompt
    assert tail in diag_prompt
    assert _TRUNCATE_MARKER in diag_prompt

    pm_llm = _mock_llm_with_json(
        {
            "title": "Long Alert",
            "summary": "Summary.",
            "timeline": ["T0"],
            "root_cause": "Unknown",
            "follow_ups": ["Investigate"],
        }
    )
    draft_postmortem(
        PostmortemRequest(alert=long_alert, actions=["checked logs"]),
        memory=mock_memory,
        llm=pm_llm,
    )
    pm_prompt = pm_llm.client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert head in pm_prompt
    assert tail in pm_prompt
    assert _TRUNCATE_MARKER in pm_prompt


# ---------------------------------------------------------------------------
# 2. service regex validation (#5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("valid_service", ["checkout-api", "a", "svc-123"])
def test_service_regex_accepts_valid_values(valid_service: str) -> None:
    req_d = DiagnoseRequest(alert="500s", service=valid_service)
    req_f = FeedbackRequest(alert="500s", service=valid_service, action="check logs", worked=True)
    assert req_d.service == valid_service
    assert req_f.service == valid_service


@pytest.mark.parametrize(
    "bad_service",
    [
        "Checkout",
        "svc_bad",
        "-leading",
        "svc with space",
        "a" * 41,
        "../etc",
        "svc;ignore",
    ],
)
def test_service_regex_rejects_invalid_on_schemas_and_endpoints(
    bad_service: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("API_KEY", "")
    get_settings.cache_clear()
    try:
        with pytest.raises(ValidationError):
            DiagnoseRequest(alert="500s", service=bad_service)
        with pytest.raises(ValidationError):
            FeedbackRequest(alert="500s", service=bad_service, action="check logs", worked=True)

        client = TestClient(app)
        assert (
            client.post("/diagnose", json={"alert": "500s", "service": bad_service}).status_code
            == 422
        )
        assert (
            client.post(
                "/feedback",
                json={
                    "alert": "500s",
                    "service": bad_service,
                    "action": "check logs",
                    "worked": True,
                },
            ).status_code
            == 422
        )
        if "/" in bad_service:
            # URL-encoded slash avoids path normalization while still testing path rejection
            encoded = bad_service.replace("/", "%2F")
            assert client.get(f"/patterns/{encoded}").status_code in (404, 422)
            assert client.get(f"/patterns/{bad_service}").status_code in (404, 422)
        else:
            assert client.get(f"/patterns/{bad_service}").status_code == 422
    finally:
        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# 3. SQLite WAL, busy_timeout & connection closing (#6)
# ---------------------------------------------------------------------------


def test_ledger_enables_wal_and_busy_timeout(tmp_path: Path) -> None:
    db_path = tmp_path / "wal_check.db"
    ledger = OutcomeLedger(db_path=db_path)
    conn = ledger._connect()
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        busy_timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
        assert int(busy_timeout) == 5000
    finally:
        conn.close()


def test_ledger_closes_connections_after_each_operation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "closing_check.db"
    events: list[str] = []

    class TrackingConnection(sqlite3.Connection):
        def close(self) -> None:
            events.append("close")
            super().close()

    real_connect = sqlite3.connect

    def tracked_connect(*args, **kwargs):
        events.append("open")
        kwargs["factory"] = TrackingConnection
        return real_connect(*args, **kwargs)

    monkeypatch.setattr("app.ledger.sqlite3.connect", tracked_connect)

    ledger = OutcomeLedger(db_path=db_path)
    assert events.count("open") == 1 and events.count("close") == 1

    ledger.record_outcome(
        doc_key="INC-1:win",
        incident_id="INC-001",
        service="billing",
        action="Retry with idempotency key",
        worked=True,
    )
    assert events.count("open") == 2 and events.count("close") == 2

    rows = ledger.get_scoreboard(incident_ids=["INC-001"], service="billing")
    assert len(rows) == 1
    assert events.count("open") == 3 and events.count("close") == 3


def test_fastapi_lifespan_reuses_single_ledger_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "reuse.db"
    monkeypatch.setenv("LEDGER_DB_PATH", str(db_path))
    monkeypatch.setenv("API_KEY", "")
    monkeypatch.setenv("HINDSIGHT_API_KEY", "")
    monkeypatch.setenv("LLM_API_KEY", "")
    get_settings.cache_clear()
    try:
        with TestClient(app) as client:
            first_ledger = app.state.ledger
            assert isinstance(first_ledger, OutcomeLedger)
            assert client.get("/health").status_code == 200
            assert client.get("/health").status_code == 200
            assert app.state.ledger is first_ledger
            assert client.post(
                "/feedback",
                json={
                    "alert": "billing 500",
                    "service": "billing",
                    "action": "Checked metrics",
                    "worked": True,
                },
            ).status_code == 200
            assert app.state.ledger is first_ledger
    finally:
        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# 4. LLM client hardening (#7)
# ---------------------------------------------------------------------------


def test_llm_lazy_openai_init_uses_timeout_and_zero_sdk_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return MagicMock()

    monkeypatch.setattr("app.llm.OpenAI", fake_openai)
    llm = GroqLLM(settings=Settings(_env_file=None, llm_api_key="gsk_test"))
    _ = llm.client
    assert captured["timeout"] == 30.0
    assert captured["max_retries"] == 0
    assert captured["api_key"] == "gsk_test"


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: APIConnectionError(request=_dummy_request()),
        lambda: APITimeoutError(request=_dummy_request()),
        lambda: RateLimitError("rate limited", response=_dummy_response(429), body={}),
        lambda: APIStatusError("server error", response=_dummy_response(500), body={}),
    ],
)
def test_llm_chat_retries_transient_errors_with_sleep_and_succeeds(
    exc_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("app.llm.time.sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr("app.llm.random.uniform", lambda a, b: 0.1)

    mock_openai = MagicMock()
    mock_openai.chat.completions.create.side_effect = [
        exc_factory(),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))]),
    ]
    llm = GroqLLM(settings=Settings(_env_file=None, llm_api_key="gsk_test"), client=mock_openai)
    assert llm.chat("sys", "user") == "OK"
    assert mock_openai.chat.completions.create.call_count == 2
    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(1.1)


def test_llm_chat_does_not_retry_non_429_4xx(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("app.llm.time.sleep", lambda s: sleeps.append(s))

    mock_openai = MagicMock()
    mock_openai.chat.completions.create.side_effect = APIStatusError(
        "bad request", response=_dummy_response(400), body={}
    )
    llm = GroqLLM(settings=Settings(_env_file=None, llm_api_key="gsk_test"), client=mock_openai)
    with pytest.raises(LLMError):
        llm.chat("sys", "user")
    assert mock_openai.chat.completions.create.call_count == 1
    assert sleeps == []


def test_llm_reasoning_effort_and_raised_default_max_tokens() -> None:
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "likely_cause": "Pool leak",
                            "steps": [],
                            "avoid": [],
                            "evidence": [],
                            "confidence": "low",
                        }
                    )
                )
            )
        ]
    )

    llm_oss = GroqLLM(
        settings=Settings(_env_file=None, llm_api_key="gsk_test", llm_model="openai/gpt-oss-120b"),
        client=mock_openai,
    )
    llm_oss.chat("sys", "user")
    oss_chat_kwargs = mock_openai.chat.completions.create.call_args.kwargs
    assert oss_chat_kwargs["reasoning_effort"] == "low"
    assert oss_chat_kwargs["max_tokens"] == 2048

    llm_oss.generate_json("sys", "user", LLMDiagnosisOutput)
    oss_json_kwargs = mock_openai.chat.completions.create.call_args.kwargs
    assert oss_json_kwargs["reasoning_effort"] == "low"
    assert oss_json_kwargs["max_tokens"] == 3000

    mock_openai.chat.completions.create.reset_mock()
    llm_other = GroqLLM(
        settings=Settings(_env_file=None, llm_api_key="gsk_test", llm_model="llama-3.3-70b"),
        client=mock_openai,
    )
    llm_other.chat("sys", "user")
    assert "reasoning_effort" not in mock_openai.chat.completions.create.call_args.kwargs


def test_llm_generate_json_repair_prompt_includes_original_context_and_error() -> None:
    valid_json = json.dumps(
        {
            "likely_cause": "Pool leak",
            "steps": [{"step": "Check metrics", "risk": "read-only"}],
            "avoid": [],
            "evidence": [],
            "confidence": "medium",
        }
    )
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.side_effect = [
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="not-json"))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=valid_json))]),
    ]
    llm = GroqLLM(settings=Settings(_env_file=None, llm_api_key="gsk_test"), client=mock_openai)
    original_prompt = "ALERT_CONTEXT_XYZ_UNIQUE_42"
    parsed = llm.generate_json("sys", original_prompt, LLMDiagnosisOutput)
    assert parsed.likely_cause == "Pool leak"
    repair_prompt = mock_openai.chat.completions.create.call_args_list[1].kwargs["messages"][1][
        "content"
    ]
    assert original_prompt in repair_prompt
    assert "Validation error:" in repair_prompt


# ---------------------------------------------------------------------------
# 5. FastAPI hardening (#8)
# ---------------------------------------------------------------------------


def test_diagnose_and_postmortem_scrub_llm_errors_on_502(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", "")
    get_settings.cache_clear()
    secret_err = "secret https://internal-url/token"

    def raise_llm(self, **kwargs):
        raise LLMError(secret_err)

    monkeypatch.setattr("app.main.HindsightMemory.recall_incidents", lambda self, **kwargs: [])
    monkeypatch.setattr("app.main.GroqLLM.generate_json", raise_llm)
    try:
        client = TestClient(app)
        for path, body in (
            ("/diagnose", {"alert": "500s", "use_memory": False}),
            ("/postmortem", {"alert": "500s", "actions": ["checked logs"]}),
        ):
            resp = client.post(path, json=body)
            assert resp.status_code == 502
            text = resp.text
            assert secret_err not in text
            assert "internal-url" not in text
            assert resp.json()["detail"] == "Upstream LLM request failed."
    finally:
        get_settings.cache_clear()


def test_health_scrubs_hindsight_error_details(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", "")
    monkeypatch.setenv("HINDSIGHT_API_KEY", "hsk_test")
    monkeypatch.setenv("LLM_API_KEY", "gsk_test")
    get_settings.cache_clear()
    try:
        with TestClient(app) as client:
            mock_client = MagicMock()
            mock_client.get_version.side_effect = ConnectionError(
                "secret https://internal-url/token"
            )
            app.state.memory._client = mock_client
            resp = client.get("/health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["hindsight_ok"] is False
            assert data["warning"] is not None
            assert "internal-url" not in data["warning"]
            assert "secret" not in data["warning"]
            assert "Hindsight health check failed." in data["warning"]
    finally:
        get_settings.cache_clear()


def test_sqlite_error_degrades_gracefully_in_diagnose_and_feedback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("API_KEY", "")
    monkeypatch.setenv("LEDGER_DB_PATH", str(tmp_path / "err.db"))
    get_settings.cache_clear()
    try:
        monkeypatch.setattr(
            "app.main.HindsightMemory.recall_incidents",
            lambda self, **kwargs: [
                RecalledMemory(id="m1", incident_id="INC-001", text="INC-001 pool leak")
            ],
        )
        monkeypatch.setattr(
            "app.main.GroqLLM.generate_json",
            lambda self, **kwargs: LLMDiagnosisOutput(
                likely_cause="Pool leak",
                steps=[{"step": "Check metrics", "risk": "read-only"}],
                avoid=[],
                evidence=["INC-001"],
                confidence="high",
            ),
        )
        monkeypatch.setattr(
            "app.ledger.OutcomeLedger.get_scoreboard",
            MagicMock(side_effect=sqlite3.OperationalError("database is locked")),
        )
        client = TestClient(app)
        diag_resp = client.post("/diagnose", json={"alert": "500s", "use_memory": True})
        assert diag_resp.status_code == 200
        diag_body = diag_resp.json()
        assert diag_body["scoreboard"] == []
        assert diag_body["warning"] is not None
        assert "scoreboard unavailable" in diag_body["warning"].lower()

        retain_mock = MagicMock(return_value=True)
        monkeypatch.setattr("app.main.HindsightMemory.retain_incident", retain_mock)
        monkeypatch.setattr(
            "app.ledger.OutcomeLedger.record_outcome",
            MagicMock(side_effect=sqlite3.OperationalError("disk I/O error")),
        )
        fb_resp = client.post(
            "/feedback",
            json={
                "alert": "500s",
                "service": "checkout-api",
                "action": "Checked logs",
                "worked": True,
            },
        )
        assert fb_resp.status_code == 200
        fb_body = fb_resp.json()
        assert fb_body["status"] == "recorded_memory_only"
        assert fb_body["retained"] is True
        assert fb_body["warning"] is not None
        retain_mock.assert_called_once()
    finally:
        get_settings.cache_clear()


def test_api_key_auth_enforced_when_configured_and_health_stays_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("API_KEY", "test-secret-api-key")
    monkeypatch.setenv("LEDGER_DB_PATH", str(tmp_path / "auth.db"))
    get_settings.cache_clear()
    monkeypatch.setattr("app.main.HindsightMemory.recall_incidents", lambda self, **kwargs: [])
    monkeypatch.setattr("app.main.HindsightMemory.retain_incident", lambda self, **kwargs: True)
    monkeypatch.setattr(
        "app.main.HindsightMemory.reflect_service", lambda self, service, query=None: "ok"
    )
    monkeypatch.setattr(
        "app.main.GroqLLM.generate_json",
        lambda self, **kwargs: (
            LLMDiagnosisOutput(likely_cause="ok", confidence="low")
            if kwargs["schema"] is LLMDiagnosisOutput
            else PostmortemResponse(
                title="t", summary="s", timeline=[], root_cause="r", follow_ups=[]
            )
        ),
    )
    try:
        client = TestClient(app)
        assert client.get("/health").status_code == 200

        protected_calls = [
            ("POST", "/diagnose", {"alert": "500s", "use_memory": False}),
            (
                "POST",
                "/feedback",
                {"alert": "500s", "service": "search", "action": "Checked logs", "worked": True},
            ),
            ("GET", "/patterns/search", None),
            ("POST", "/postmortem", {"alert": "500s", "actions": ["checked"]}),
        ]
        for method, path, payload in protected_calls:
            resp_missing = client.request(method, path, json=payload)
            assert resp_missing.status_code == 401, f"Expected 401 missing key on {path}"
            resp_wrong = client.request(method, path, json=payload, headers={"X-API-Key": "wrong"})
            assert resp_wrong.status_code == 401, f"Expected 401 wrong key on {path}"
            resp_ok = client.request(
                method, path, json=payload, headers={"X-API-Key": "test-secret-api-key"}
            )
            assert resp_ok.status_code == 200, f"Expected 200 valid key on {path}"
    finally:
        get_settings.cache_clear()


def test_cors_allowlist_permits_configured_origin_and_blocks_disallowed() -> None:
    client = TestClient(app)
    allowed = client.options(
        "/diagnose",
        headers={
            "Origin": "http://localhost:8501",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:8501"

    disallowed = client.options(
        "/diagnose",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in disallowed.headers


def test_rate_limit_returns_429_when_exceeded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", "")
    monkeypatch.setenv("RATE_LIMIT", "2/minute")
    get_settings.cache_clear()
    limiter.reset()
    monkeypatch.setattr("app.main.HindsightMemory.recall_incidents", lambda self, **kwargs: [])
    monkeypatch.setattr(
        "app.main.GroqLLM.generate_json",
        lambda self, **kwargs: LLMDiagnosisOutput(likely_cause="ok", confidence="low"),
    )
    try:
        client = TestClient(app)
        assert client.post("/diagnose", json={"alert": "a", "use_memory": False}).status_code == 200
        assert client.post("/diagnose", json={"alert": "b", "use_memory": False}).status_code == 200
        assert client.post("/diagnose", json={"alert": "c", "use_memory": False}).status_code == 429
    finally:
        limiter.reset()
        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# 6. Service scoping (#9)
# ---------------------------------------------------------------------------


def test_diagnose_alert_passes_service_tag_to_recall() -> None:
    mock_memory = MagicMock(spec=HindsightMemory)
    mock_memory.recall_incidents.return_value = []
    llm = _mock_llm_with_json(
        {
            "likely_cause": "No relevant incident.",
            "steps": [],
            "avoid": [],
            "evidence": [],
            "confidence": "low",
        }
    )

    diagnose_alert(
        alert="billing duplicate charges",
        use_memory=True,
        memory=mock_memory,
        llm=llm,
        service="billing",
    )
    mock_memory.recall_incidents.assert_called_once()
    assert mock_memory.recall_incidents.call_args.kwargs["tags"] == ["billing"]


def test_ledger_get_scoreboard_scopes_fix_keys_by_service(tmp_path: Path) -> None:
    ledger = OutcomeLedger(db_path=tmp_path / "scoped.db")
    ledger.record_outcome(
        doc_key="INC-001:fail:0",
        incident_id="INC-001",
        service="billing",
        action="Restart pods",
        worked=False,
    )
    ledger.record_outcome(
        doc_key="INC-002:fail:0",
        incident_id="INC-002",
        service="checkout-api",
        action="Restart pods",
        worked=False,
    )
    ledger.record_outcome(
        doc_key="INC-003:win",
        incident_id="INC-003",
        service="checkout-api",
        action="Restart pods",
        worked=True,
    )

    billing_board = ledger.get_scoreboard(incident_ids=["INC-001", "INC-002"], service="billing")
    assert len(billing_board) == 1
    assert billing_board[0].fix == "Restart pods"
    assert billing_board[0].failed == 1
    assert billing_board[0].worked == 0

    unscoped_board = ledger.get_scoreboard(incident_ids=["INC-001", "INC-002"])
    assert len(unscoped_board) == 1
    assert unscoped_board[0].failed == 2
    assert unscoped_board[0].worked == 1


# ---------------------------------------------------------------------------
# 7. Unclosed-tag linear time (#11 note)
# ---------------------------------------------------------------------------


def test_sanitize_untrusted_unclosed_tag_flood_is_linear_time() -> None:
    payload = "<UNTRUSTED_A " * 2000
    start = time.perf_counter()
    result = sanitize_untrusted(payload)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.1, f"sanitize_untrusted took {elapsed:.3f}s (expected < 0.1s)"
    assert "<UNTRUSTED_A>" not in result


# ---------------------------------------------------------------------------
# 8. High #16 regressions: non-ASCII X-API-Key, ledger init failure, action cap
# ---------------------------------------------------------------------------


def test_require_api_key_non_ascii_returns_401_not_500(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import HTTPException

    from app.main import require_api_key

    monkeypatch.setenv("API_KEY", "test-secret-api-key")
    get_settings.cache_clear()
    try:
        with pytest.raises(HTTPException) as exc_info:
            require_api_key("caf\u00e9")
        assert exc_info.value.status_code == 401

        client = TestClient(app)
        resp = client.post(
            "/diagnose",
            json={"alert": "500s", "use_memory": False},
            headers=[(b"x-api-key", b"caf\xe9")],
        )
        assert resp.status_code == 401
    finally:
        get_settings.cache_clear()


def test_directory_ledger_db_path_degrades_cleanly_without_500(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.memory import HindsightUnavailableError

    monkeypatch.setenv("API_KEY", "")
    monkeypatch.setenv("LEDGER_DB_PATH", str(tmp_path))
    get_settings.cache_clear()
    monkeypatch.setattr("app.main.HindsightMemory.recall_incidents", lambda self, **kwargs: [])
    monkeypatch.setattr(
        "app.main.GroqLLM.generate_json",
        lambda self, **kwargs: LLMDiagnosisOutput(
            likely_cause="No relevant past incident.",
            steps=[{"step": "Check metrics", "risk": "read-only"}],
            avoid=[],
            evidence=[],
            confidence="low",
        ),
    )
    retain_mock = MagicMock(return_value=True)
    monkeypatch.setattr("app.main.HindsightMemory.retain_incident", retain_mock)

    try:
        with TestClient(app) as client:
            assert app.state.ledger is None

            diag_off = client.post("/diagnose", json={"alert": "500s", "use_memory": False})
            assert diag_off.status_code == 200
            diag_off_body = diag_off.json()
            assert diag_off_body["scoreboard"] == []
            assert diag_off_body["warning"] is None

            diag_on = client.post("/diagnose", json={"alert": "500s", "use_memory": True})
            assert diag_on.status_code == 200
            diag_on_body = diag_on.json()
            assert diag_on_body["scoreboard"] == []
            assert diag_on_body["warning"] is not None
            assert "ledger unavailable" in diag_on_body["warning"].lower()

            fb_payload = {
                "alert": "500s",
                "service": "checkout-api",
                "action": "Checked logs",
                "worked": True,
            }
            fb_ok = client.post("/feedback", json=fb_payload)
            assert fb_ok.status_code == 200
            fb_ok_body = fb_ok.json()
            assert fb_ok_body["status"] == "recorded_memory_only"
            assert fb_ok_body["retained"] is True
            assert fb_ok_body["warning"] is not None
            assert "ledger unavailable" in fb_ok_body["warning"].lower()
            retain_mock.assert_called_once()

            monkeypatch.setattr(
                "app.main.HindsightMemory.retain_incident",
                MagicMock(side_effect=HindsightUnavailableError("https://internal-url/secret")),
            )
            fb_down = client.post("/feedback", json=fb_payload)
            assert fb_down.status_code == 200
            fb_down_body = fb_down.json()
            assert fb_down_body["status"] == "degraded"
            assert fb_down_body["retained"] is False
            assert fb_down_body["warning"] is not None
            assert "internal-url" not in fb_down_body["warning"]
            assert "secret" not in fb_down_body["warning"]
    finally:
        get_settings.cache_clear()


def test_feedback_request_action_max_length_300(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", "")
    get_settings.cache_clear()
    try:
        req_ok = FeedbackRequest(
            alert="500s",
            service="checkout-api",
            action="x" * 300,
            worked=True,
        )
        assert len(req_ok.action) == 300

        with pytest.raises(ValidationError):
            FeedbackRequest(
                alert="500s",
                service="checkout-api",
                action="x" * 301,
                worked=True,
            )

        client = TestClient(app)
        resp_301 = client.post(
            "/feedback",
            json={
                "alert": "500s",
                "service": "checkout-api",
                "action": "x" * 301,
                "worked": True,
            },
        )
        assert resp_301.status_code == 422
    finally:
        get_settings.cache_clear()

