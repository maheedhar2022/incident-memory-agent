"""Regression tests for resolved operational, API, and UI issues."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

import app.main as app_main
import ui
from app.config import Settings
from app.ledger import OutcomeLedger
from app.llm import GroqLLM
from app.memory import HindsightMemory, HindsightUnavailableError
from scripts import seed as seed_script


def test_feedback_retry_endpoint_replays_unsynced_and_handles_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = OutcomeLedger(db_path=tmp_path / "ledger.db")
    payload_json = json.dumps(
        {
            "document_id": "FB-retry12345",
            "content": "Failed fix: restart pods",
            "context": "engineer-feedback:checkout-api",
            "metadata": {"incident_id": "FB-retry12345", "service": "checkout-api", "worked": "false"},
            "tags": ["checkout-api", "FB-retry12345", "engineer-feedback"],
        }
    )
    ledger.record_outcome(
        doc_key="FB-retry12345",
        incident_id="FB-retry12345",
        service="checkout-api",
        action="Restarted pods",
        worked=False,
        synced=False,
        payload_json=payload_json,
    )

    memory = MagicMock(spec=HindsightMemory)
    memory.retain_incident.return_value = True
    settings = Settings(_env_file=None, api_key=SecretStr(""), rate_limit="1000/minute")

    monkeypatch.setattr(app_main, "get_settings", lambda: settings)
    app_main.app.dependency_overrides[app_main.get_memory] = lambda: memory
    app_main.app.dependency_overrides[app_main.get_ledger] = lambda: ledger
    try:
        client = TestClient(app_main.app)

        # Unsynced row replays and marks synced=1
        resp = client.post("/feedback/retry")
        assert resp.status_code == 200
        assert resp.json() == {"attempted": 1, "synced": 1, "failed": 0, "warning": None}
        assert ledger.get_unsynced_outcomes() == []
        memory.retain_incident.assert_called_once()

        # Enforces API key when configured
        secret_settings = Settings(
            _env_file=None, api_key=SecretStr("retry-secret"), rate_limit="1000/minute"
        )
        monkeypatch.setattr(app_main, "get_settings", lambda: secret_settings)
        assert client.post("/feedback/retry").status_code == 401
        assert client.post("/feedback/retry", headers={"X-API-Key": "retry-secret"}).status_code == 200

        # Reports warning when Hindsight is still unavailable
        monkeypatch.setattr(app_main, "get_settings", lambda: settings)
        ledger.record_outcome(
            doc_key="FB-retry99999",
            incident_id="FB-retry99999",
            service="auth",
            action="Cleared sessions",
            worked=False,
            synced=False,
            payload_json=payload_json,
        )
        memory.retain_incident.side_effect = HindsightUnavailableError("down")
        resp_fail = client.post("/feedback/retry")
        assert resp_fail.status_code == 200
        body_fail = resp_fail.json()
        assert body_fail["attempted"] == 1
        assert body_fail["synced"] == 0
        assert body_fail["failed"] == 1
        assert body_fail["warning"] is not None

        # Degrades gracefully when ledger is missing or raises sqlite3.Error
        app_main.app.dependency_overrides[app_main.get_ledger] = lambda: None
        assert "unavailable" in client.post("/feedback/retry").json()["warning"].lower()

        broken_ledger = MagicMock()
        broken_ledger.get_unsynced_outcomes.side_effect = sqlite3.OperationalError("locked")
        app_main.app.dependency_overrides[app_main.get_ledger] = lambda: broken_ledger
        assert "unavailable" in client.post("/feedback/retry").json()["warning"].lower()
    finally:
        app_main.app.dependency_overrides.clear()


def test_diagnose_and_postmortem_return_503_when_llm_key_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(_env_file=None, llm_api_key=SecretStr(""), api_key=SecretStr(""), rate_limit="1000/minute")
    llm = GroqLLM(settings=settings)
    memory = MagicMock(spec=HindsightMemory)
    memory.settings = settings
    memory.recall_incidents.return_value = []

    monkeypatch.setattr(app_main, "get_settings", lambda: settings)
    app_main.app.dependency_overrides[app_main.get_llm] = lambda: llm
    app_main.app.dependency_overrides[app_main.get_memory] = lambda: memory
    app_main.app.dependency_overrides[app_main.get_ledger] = lambda: None
    try:
        client = TestClient(app_main.app)
        for path, body in (
            ("/diagnose", {"alert": "checkout-api 500s", "use_memory": False}),
            ("/postmortem", {"alert": "checkout-api 500s", "actions": ["checked logs"]}),
        ):
            resp = client.post(path, json=body)
            assert resp.status_code == 503
            assert resp.json()["detail"] == "LLM_API_KEY is not configured."
    finally:
        app_main.app.dependency_overrides.clear()


def test_seed_ledger_only_succeeds_without_hindsight_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "ledger.db"
    settings = Settings(
        _env_file=None,
        hindsight_api_key=SecretStr(""),
        ledger_db_path=str(db_path),
    )
    monkeypatch.setattr(seed_script, "get_settings", lambda: settings)

    code = seed_script.main(["--ledger-only"])
    assert code == 0
    ledger = OutcomeLedger(db_path=db_path)
    stats = ledger.get_overview_stats()
    assert stats["total_outcomes"] > 0
    assert stats["distinct_incidents"] == 30


def test_triage_clears_stale_results_and_prevents_cross_alert_evidence(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    post_calls: list[tuple[str, dict]] = []

    def _fake_get(path: str, base_url: str = ui.API_URL):
        if path == "/health":
            return {"hindsight_ok": True, "bank_id": "test-bank"}, None
        return None, f"unexpected GET {path}"

    def _fake_post(path: str, payload: dict, base_url: str = ui.API_URL):
        post_calls.append((path, payload))
        if path == "/diagnose":
            return {
                "likely_cause": "DB pool exhaustion",
                "steps": [{"step": "Check connections", "risk": "read-only"}],
                "avoid": [],
                "evidence": ["INC-001"],
                "confidence": "high",
                "scoreboard": [],
                "recalled_memories": [],
                "used_memory": True,
                "warning": None,
            }, None
        if path == "/feedback":
            return {
                "status": "recorded",
                "retained": True,
                "document_id": "FB-clean1234",
                "warning": None,
            }, None
        return None, f"unexpected POST {path}"

    monkeypatch.setattr(ui, "api_get", _fake_get)
    monkeypatch.setattr(ui, "api_post", _fake_post)

    def _run_app() -> None:
        import ui as app_ui

        app_ui.main()

    at = AppTest.from_function(_run_app, default_timeout=15)
    at.run()
    assert not at.exception

    # Diagnose Sample 1 -> sets single_result and diagnosed_alert
    next(b for b in at.button if b.label == "Diagnose Alert").click().run()
    assert "single_result" in at.session_state
    assert "INC-001" in "\n".join(c.value for c in at.caption)

    # Edit alert text and submit feedback -> must NOT attach stale INC-001
    next(a for a in at.text_area if a.label == "Alert or log excerpt").set_value("completely different alert")
    next(t for t in at.text_input if t.label == "Action taken").set_value("Checked disk usage")
    next(b for b in at.button if b.label == "Save Outcome to Hindsight & Ledger").click().run()
    fb_calls = [p for path, p in post_calls if path == "/feedback"]
    assert fb_calls[-1]["incident_ids"] == []
    assert "last_feedback" in at.session_state

    # Switching to Sample 2 clears stale diagnosis & feedback and updates fb_service to auth
    next(b for b in at.button if b.label == "Sample 2: auth 401 key rotation").click().run()
    assert "single_result" not in at.session_state
    assert "last_feedback" not in at.session_state
    assert at.session_state["fb_service"] == "auth"


def test_settings_validates_url_and_retries_unsynced_feedback(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    post_calls: list[tuple[str, dict]] = []

    def _fake_get(path: str, base_url: str = ui.API_URL):
        if path == "/health":
            return {"hindsight_ok": True, "llm_configured": True, "bank_id": "test-bank"}, None
        if path == "/overview":
            return {
                "hindsight_ok": True,
                "llm_configured": True,
                "ledger_ok": True,
                "unsynced_count": 2,
                "warning": None,
            }, None
        return None, f"unexpected GET {path}"

    def _fake_post(path: str, payload: dict, base_url: str = ui.API_URL):
        post_calls.append((path, payload))
        if path == "/feedback/retry":
            return {"attempted": 2, "synced": 2, "failed": 0, "warning": None}, None
        return None, f"unexpected POST {path}"

    monkeypatch.setattr(ui, "api_get", _fake_get)
    monkeypatch.setattr(ui, "api_post", _fake_post)

    def _run_app() -> None:
        import ui as app_ui

        app_ui.main()

    at = AppTest.from_function(_run_app, default_timeout=15)
    at.session_state["nav_page"] = "Status & Settings"
    at.run()
    assert not at.exception

    # Invalid URL scheme is rejected
    next(t for t in at.text_input if t.label == "Backend API URL").set_value("ftp://bad-host")
    next(b for b in at.button if b.label == "Apply settings").click().run()
    assert any("http://" in e.value for e in at.error)

    # Retry button calls POST /feedback/retry and flashes success
    next(b for b in at.button if b.label == "Retry 2 unsynced outcomes").click().run()
    assert not at.exception
    assert any(path == "/feedback/retry" for path, _ in post_calls)
    assert any("Synced 2/2" in s.value for s in at.success)
