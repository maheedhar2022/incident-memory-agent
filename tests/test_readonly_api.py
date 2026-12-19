"""Tests for OutcomeLedger read helpers and read-only FastAPI endpoints."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

import app.main as app_main
from app.config import Settings
from app.ledger import OutcomeLedger
from app.memory import HindsightMemory


def _seed_sample_ledger(db_path: Path) -> OutcomeLedger:
    ledger = OutcomeLedger(db_path=db_path)
    # Inserted in chronological order; list_outcomes must return newest id first.
    rows = [
        dict(
            doc_key="INC-001:fail:0",
            incident_id="INC-001",
            service="checkout-api",
            action="Restarted checkout-api pods",
            worked=False,
            notes="Only helped briefly",
            synced=True,
            payload_json='{"secret":"must-not-leak-1"}',
        ),
        dict(
            doc_key="INC-001:win",
            incident_id="INC-001",
            service="checkout-api",
            action="Closed DB sessions in finally block",
            worked=True,
            notes="Resolved 500s",
            synced=True,
            payload_json='{"secret":"must-not-leak-2"}',
        ),
        dict(
            doc_key="INC-002:fail:0",
            incident_id="INC-002",
            service="checkout-api",
            action="Restart checkout-api pods (retry)",
            worked=False,
            notes="Still timed out",
            synced=False,
            payload_json='{"secret":"must-not-leak-3"}',
        ),
        dict(
            doc_key="INC-010:win",
            incident_id="INC-010",
            service="auth",
            action="Synced JWKS cache",
            worked=True,
            notes="JWTs valid again",
            synced=True,
            payload_json='{"secret":"must-not-leak-4"}',
        ),
        dict(
            doc_key="INC-011:win",
            incident_id="INC-011",
            service="auth",
            action="Synced JWKS cache",
            worked=True,
            notes="Worked a second time",
            synced=False,
            payload_json='{"secret":"must-not-leak-5"}',
        ),
        dict(
            doc_key="INC-020:fail:0",
            incident_id="INC-020",
            service="search",
            action="Cleared query cache",
            worked=False,
            notes="Latency stayed high",
            synced=True,
            payload_json='{"secret":"must-not-leak-6"}',
        ),
    ]
    for row in rows:
        ledger.record_outcome(**row)
    return ledger


def _fake_memory(
    *,
    ok: bool = True,
    version: str | None = "1.3.0",
    warning: str | None = None,
) -> MagicMock:
    mem = MagicMock(spec=HindsightMemory)
    mem.settings = Settings(_env_file=None)
    mem.health_check.return_value = (ok, version, warning)
    return mem


def _fake_llm(*, configured: bool = True) -> SimpleNamespace:
    return SimpleNamespace(is_configured=configured, settings=Settings(_env_file=None))


@pytest.fixture
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ledger = _seed_sample_ledger(tmp_path / "ledger.db")
    memory = _fake_memory()
    llm = _fake_llm(configured=True)
    settings = Settings(
        _env_file=None,
        api_key=SecretStr(""),
        ledger_db_path=str(tmp_path / "ledger.db"),
        rate_limit="1000/minute",
    )

    monkeypatch.setattr(app_main, "get_settings", lambda: settings)
    app_main.app.dependency_overrides[app_main.get_memory] = lambda: memory
    app_main.app.dependency_overrides[app_main.get_llm] = lambda: llm
    app_main.app.dependency_overrides[app_main.get_ledger] = lambda: ledger

    client = TestClient(app_main.app)
    try:
        yield SimpleNamespace(
            client=client,
            ledger=ledger,
            memory=memory,
            llm=llm,
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
        )
    finally:
        app_main.app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# OutcomeLedger read helpers
# ---------------------------------------------------------------------------


def test_ledger_list_and_count_outcomes_filters_ordering_and_no_payload(tmp_path: Path) -> None:
    ledger = _seed_sample_ledger(tmp_path / "ledger.db")

    all_rows = ledger.list_outcomes()
    assert len(all_rows) == 6
    assert ledger.count_outcomes() == 6
    # Ordered by id DESC (last inserted first)
    assert [r["doc_key"] for r in all_rows] == [
        "INC-020:fail:0",
        "INC-011:win",
        "INC-010:win",
        "INC-002:fail:0",
        "INC-001:win",
        "INC-001:fail:0",
    ]
    for row in all_rows:
        assert "payload_json" not in row
        assert "must-not-leak" not in json.dumps(row)
        assert isinstance(row["worked"], bool)
        assert isinstance(row["synced"], bool)

    # Filter by service
    checkout_rows = ledger.list_outcomes(service="checkout-api")
    assert len(checkout_rows) == 3
    assert ledger.count_outcomes(service="checkout-api") == 3
    assert all(r["service"] == "checkout-api" for r in checkout_rows)

    # Filter by worked flag
    failed_rows = ledger.list_outcomes(worked=False)
    assert len(failed_rows) == 3
    assert ledger.count_outcomes(worked=False) == 3
    assert all(r["worked"] is False for r in failed_rows)

    # Combined filter
    checkout_failed = ledger.list_outcomes(service="checkout-api", worked=False)
    assert [r["doc_key"] for r in checkout_failed] == ["INC-002:fail:0", "INC-001:fail:0"]
    assert ledger.count_outcomes(service="checkout-api", worked=False) == 2

    # Pagination limit/offset
    page = ledger.list_outcomes(limit=2, offset=1)
    assert [r["doc_key"] for r in page] == ["INC-011:win", "INC-010:win"]


def test_ledger_global_scoreboard_ordering_service_scope_and_approximate(tmp_path: Path) -> None:
    ledger = _seed_sample_ledger(tmp_path / "ledger.db")

    global_board = ledger.get_global_scoreboard(limit=10)
    assert len(global_board) == 4
    assert all(entry.approximate is True for entry in global_board)
    # Two ties at total=2: "Synced JWKS cache" (worked=2) beats "Restart..." (worked=0)
    assert global_board[0].worked == 2 and global_board[0].failed == 0
    assert global_board[0].fix == "Synced JWKS cache"
    assert global_board[1].worked == 0 and global_board[1].failed == 2
    assert "restart" in global_board[1].fix.lower()
    # Remaining ties at total=1: worked=1 beats worked=0
    assert global_board[2].fix == "Closed DB sessions in finally block"
    assert global_board[3].fix == "Cleared query cache"

    # Service scoping
    auth_board = ledger.get_global_scoreboard(service="auth", limit=10)
    assert len(auth_board) == 1
    assert auth_board[0].fix == "Synced JWKS cache"
    assert auth_board[0].worked == 2
    assert auth_board[0].failed == 0
    assert auth_board[0].approximate is True

    # Limit respected
    assert len(ledger.get_global_scoreboard(limit=2)) == 2


def test_ledger_overview_stats_totals_unsynced_distinct_and_service_rates(tmp_path: Path) -> None:
    ledger = _seed_sample_ledger(tmp_path / "ledger.db")

    stats = ledger.get_overview_stats()
    assert stats["total_outcomes"] == 6
    assert stats["worked_count"] == 3
    assert stats["failed_count"] == 3
    assert stats["unsynced_count"] == 2
    assert stats["distinct_incidents"] == 5

    by_service = {item["service"]: item for item in stats["services"]}
    assert by_service["checkout-api"] == {
        "service": "checkout-api",
        "worked": 1,
        "failed": 2,
        "total": 3,
        "success_rate": 33.3,
    }
    assert by_service["auth"] == {
        "service": "auth",
        "worked": 2,
        "failed": 0,
        "total": 2,
        "success_rate": 100.0,
    }
    assert by_service["search"] == {
        "service": "search",
        "worked": 0,
        "failed": 1,
        "total": 1,
        "success_rate": 0.0,
    }

    # Empty ledger edge case
    empty_ledger = OutcomeLedger(db_path=tmp_path / "empty.db")
    empty_stats = empty_ledger.get_overview_stats()
    assert empty_stats == {
        "total_outcomes": 0,
        "worked_count": 0,
        "failed_count": 0,
        "unsynced_count": 0,
        "distinct_incidents": 0,
        "services": [],
    }


# ---------------------------------------------------------------------------
# GET /overview
# ---------------------------------------------------------------------------


def test_overview_endpoint_returns_stats_top_fixes_recent_and_scrubs_warning(api_client) -> None:
    api_client.memory.health_check.return_value = (
        False,
        None,
        "Hindsight unreachable: ConnectionError(internal-secret-host:8443 token=gsk_supersecret)",
    )
    resp = api_client.client.get("/overview")
    assert resp.status_code == 200
    body = resp.json()

    assert body["hindsight_ok"] is False
    assert body["llm_configured"] is True
    assert body["ledger_ok"] is True
    assert body["incidents_count"] >= 1
    assert body["total_outcomes"] == 6
    assert body["worked_count"] == 3
    assert body["failed_count"] == 3
    assert body["unsynced_count"] == 2
    assert body["distinct_incidents"] == 5

    # Scrubbed Hindsight warning must not leak raw exception/host/secret
    assert body["warning"] is not None
    assert "Hindsight health check failed." in body["warning"]
    assert "internal-secret-host" not in body["warning"]
    assert "gsk_supersecret" not in body["warning"]
    assert "ConnectionError" not in body["warning"]

    assert body["top_worked"][0]["fix"] == "Synced JWKS cache"
    assert body["top_worked"][0]["worked"] == 2
    assert "restart" in body["top_failed"][0]["fix"].lower()
    assert body["top_failed"][0]["failed"] == 2

    assert len(body["recent_outcomes"]) == 6
    assert body["recent_outcomes"][0]["doc_key"] == "INC-020:fail:0"
    assert "payload_json" not in json.dumps(body["recent_outcomes"])
    assert "must-not-leak" not in json.dumps(body)


def test_overview_endpoint_degrades_gracefully_when_ledger_missing_or_errors(api_client) -> None:
    # ledger is None
    app_main.app.dependency_overrides[app_main.get_ledger] = lambda: None
    resp_none = api_client.client.get("/overview")
    assert resp_none.status_code == 200
    body_none = resp_none.json()
    assert body_none["ledger_ok"] is False
    assert body_none["total_outcomes"] == 0
    assert body_none["worked_count"] == 0
    assert body_none["failed_count"] == 0
    assert body_none["unsynced_count"] == 0
    assert body_none["distinct_incidents"] == 0
    assert body_none["services"] == []
    assert body_none["top_worked"] == []
    assert body_none["top_failed"] == []
    assert body_none["recent_outcomes"] == []
    assert body_none["warning"] is not None and "unavailable" in body_none["warning"].lower()

    # ledger raises sqlite3.OperationalError
    broken_ledger = MagicMock()
    broken_ledger.get_overview_stats.side_effect = sqlite3.OperationalError("no such table: secret_tbl")
    app_main.app.dependency_overrides[app_main.get_ledger] = lambda: broken_ledger
    resp_err = api_client.client.get("/overview")
    assert resp_err.status_code == 200
    body_err = resp_err.json()
    assert body_err["ledger_ok"] is False
    assert body_err["total_outcomes"] == 0
    assert body_err["warning"] is not None and "unavailable" in body_err["warning"].lower()
    assert "secret_tbl" not in json.dumps(body_err)


# ---------------------------------------------------------------------------
# GET /incidents
# ---------------------------------------------------------------------------


def test_incidents_endpoint_filters_and_redacts_before_search(api_client) -> None:
    # Custom incidents.json containing raw secrets, email, and IP in symptom/cause/log_excerpt
    data_dir = api_client.tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_secret = "sk_live_testsecret987654321"
    raw_email = "alice.oncall@example.org"
    raw_ip = "203.0.113.42"
    incidents_payload = [
        {
            "id": "INC-101",
            "date": "2026-11-01",
            "service": "checkout-api",
            "symptom": f"500 spike reported by {raw_email}",
            "log_excerpt": f"ERROR host={raw_ip} Authorization: Bearer {raw_secret}",
            "cause": f"Leaked token {raw_secret} on DB pool host {raw_ip}",
            "failed_fixes": ["Restarted pods"],
            "successful_fix": "Rotated credential and closed DB sessions",
        },
        {
            "id": "INC-102",
            "date": "2026-11-02",
            "service": "auth",
            "symptom": "401 JWT InvalidSignatureError",
            "log_excerpt": "unknown kid=key-9",
            "cause": "JWKS cache stale",
            "failed_fixes": ["Cleared browser cookies"],
            "successful_fix": "Synced JWKS cache",
        },
    ]
    (data_dir / "incidents.json").write_text(json.dumps(incidents_payload), encoding="utf-8")
    api_client.monkeypatch.setattr(app_main, "PROJECT_ROOT", api_client.tmp_path)

    # Full list is redacted
    all_resp = api_client.client.get("/incidents")
    assert all_resp.status_code == 200
    all_body = all_resp.json()
    assert all_body["total"] == 2
    serialized = json.dumps(all_body)
    assert raw_secret not in serialized
    assert raw_email not in serialized
    assert raw_ip not in serialized

    # Service filter
    svc_resp = api_client.client.get("/incidents", params={"service": "auth"})
    assert svc_resp.status_code == 200
    assert [i["id"] for i in svc_resp.json()["incidents"]] == ["INC-102"]

    # Case-insensitive search matches safe text
    q_resp = api_client.client.get("/incidents", params={"q": "jwks"})
    assert q_resp.status_code == 200
    assert q_resp.json()["total"] == 1
    assert q_resp.json()["incidents"][0]["id"] == "INC-102"

    # Searching q for unredacted secret, email, or IP must return 0 matches
    for sensitive in (raw_secret, raw_email, raw_ip):
        leak_resp = api_client.client.get("/incidents", params={"q": sensitive})
        assert leak_resp.status_code == 200
        assert leak_resp.json()["total"] == 0
        assert leak_resp.json()["incidents"] == []


def test_incidents_endpoint_real_dataset_blocks_redacted_token_search(api_client) -> None:
    # Real data/incidents.json includes 10.24.18.42, oncall@shop.example.com, sk_live_demo987654321
    for sensitive in ("10.24.18.42", "oncall@shop.example.com", "sk_live_demo987654321"):
        resp = api_client.client.get("/incidents", params={"q": sensitive})
        assert resp.status_code == 200
        assert resp.json()["total"] == 0
        assert sensitive not in resp.text


@pytest.mark.parametrize(
    "params",
    [
        {"service": "BAD_SERVICE!"},
        {"q": "x" * 101},
        {"limit": 0},
        {"limit": 101},
    ],
)
def test_incidents_endpoint_validation_errors(api_client, params: dict) -> None:
    resp = api_client.client.get("/incidents", params=params)
    assert resp.status_code == 422


def test_incidents_endpoint_missing_and_corrupt_file_graceful(api_client) -> None:
    # Missing file
    api_client.monkeypatch.setattr(app_main, "PROJECT_ROOT", api_client.tmp_path / "missing_root")
    resp_missing = api_client.client.get("/incidents")
    assert resp_missing.status_code == 200
    assert resp_missing.json()["incidents"] == []
    assert resp_missing.json()["total"] == 0
    assert resp_missing.json()["warning"] is not None

    # Corrupt JSON
    data_dir = api_client.tmp_path / "corrupt_root" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "incidents.json").write_text("{not-valid-json", encoding="utf-8")
    api_client.monkeypatch.setattr(app_main, "PROJECT_ROOT", api_client.tmp_path / "corrupt_root")
    resp_corrupt = api_client.client.get("/incidents")
    assert resp_corrupt.status_code == 200
    assert resp_corrupt.json()["incidents"] == []
    assert resp_corrupt.json()["total"] == 0
    assert resp_corrupt.json()["warning"] is not None


# ---------------------------------------------------------------------------
# GET /outcomes
# ---------------------------------------------------------------------------


def test_outcomes_endpoint_filters_pagination_and_no_payload_json(api_client) -> None:
    resp = api_client.client.get(
        "/outcomes",
        params={"service": "checkout-api", "worked": "false", "limit": 1, "offset": 1},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 2
    assert len(body["outcomes"]) == 1
    assert body["outcomes"][0]["doc_key"] == "INC-001:fail:0"
    assert body["outcomes"][0]["worked"] is False
    assert body["warning"] is None
    assert "payload_json" not in resp.text
    assert "must-not-leak" not in resp.text


@pytest.mark.parametrize(
    "params",
    [
        {"service": "Invalid Service"},
        {"limit": 0},
        {"limit": 201},
        {"offset": -1},
    ],
)
def test_outcomes_endpoint_validation_errors(api_client, params: dict) -> None:
    resp = api_client.client.get("/outcomes", params=params)
    assert resp.status_code == 422


def test_outcomes_endpoint_degrades_gracefully_when_ledger_missing_or_errors(api_client) -> None:
    app_main.app.dependency_overrides[app_main.get_ledger] = lambda: None
    resp_none = api_client.client.get("/outcomes")
    assert resp_none.status_code == 200
    assert resp_none.json()["outcomes"] == []
    assert resp_none.json()["total"] == 0
    assert resp_none.json()["warning"] is not None

    broken_ledger = MagicMock()
    broken_ledger.list_outcomes.side_effect = sqlite3.OperationalError("database is locked secret")
    app_main.app.dependency_overrides[app_main.get_ledger] = lambda: broken_ledger
    resp_err = api_client.client.get("/outcomes")
    assert resp_err.status_code == 200
    assert resp_err.json()["outcomes"] == []
    assert resp_err.json()["total"] == 0
    assert resp_err.json()["warning"] is not None
    assert "secret" not in resp_err.text


# ---------------------------------------------------------------------------
# GET /scoreboard
# ---------------------------------------------------------------------------


def test_scoreboard_endpoint_service_filter_and_bounds(api_client) -> None:
    resp = api_client.client.get("/scoreboard", params={"service": "auth", "limit": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["service"] == "auth"
    assert body["warning"] is None
    assert len(body["entries"]) == 1
    assert body["entries"][0]["fix"] == "Synced JWKS cache"
    assert body["entries"][0]["worked"] == 2
    assert body["entries"][0]["approximate"] is True

    for bad_params in ({"service": "INVALID"}, {"limit": 0}, {"limit": 101}):
        assert api_client.client.get("/scoreboard", params=bad_params).status_code == 422


def test_scoreboard_endpoint_degrades_gracefully_when_ledger_missing_or_errors(api_client) -> None:
    app_main.app.dependency_overrides[app_main.get_ledger] = lambda: None
    resp_none = api_client.client.get("/scoreboard", params={"service": "auth"})
    assert resp_none.status_code == 200
    assert resp_none.json()["entries"] == []
    assert resp_none.json()["service"] == "auth"
    assert resp_none.json()["warning"] is not None

    broken_ledger = MagicMock()
    broken_ledger.get_global_scoreboard.side_effect = sqlite3.OperationalError("disk I/O error")
    app_main.app.dependency_overrides[app_main.get_ledger] = lambda: broken_ledger
    resp_err = api_client.client.get("/scoreboard")
    assert resp_err.status_code == 200
    assert resp_err.json()["entries"] == []
    assert resp_err.json()["warning"] is not None
    assert "disk I/O error" not in resp_err.text


# ---------------------------------------------------------------------------
# Auth check across all 4 read-only endpoints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/overview", "/incidents", "/outcomes", "/scoreboard"])
def test_readonly_endpoints_enforce_api_key_when_configured(
    api_client, path: str
) -> None:
    secret_settings = Settings(
        _env_file=None,
        api_key=SecretStr("top-secret-demo-key"),
        ledger_db_path=str(api_client.tmp_path / "ledger.db"),
        rate_limit="1000/minute",
    )
    api_client.monkeypatch.setattr(app_main, "get_settings", lambda: secret_settings)

    assert api_client.client.get(path).status_code == 401
    assert api_client.client.get(path, headers={"X-API-Key": "wrong-key"}).status_code == 401
    assert api_client.client.get(path, headers={"X-API-Key": "top-secret-demo-key"}).status_code == 200
