"""Regression tests for Batch 3 MEDIUM hardening (items 10-16) and first_err cap."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from app.agent import (
    _POSTMORTEM_SYSTEM_PROMPT,
    _filter_grounded_avoid,
    _resolve_thresholds,
    _select_diverse_memories,
    diagnose_alert,
    draft_postmortem,
    record_feedback,
    retry_unsynced_feedback,
)
from app.config import PROJECT_ROOT, Settings, get_settings
from app.ledger import OutcomeLedger, normalize_fix
from app.llm import GroqLLM
from app.main import app
from app.memory import HindsightMemory, HindsightUnavailableError
from app.schemas import (
    AvoidItem,
    FeedbackRequest,
    LLMDiagnosisOutput,
    PostmortemRequest,
    RecalledMemory,
    ScoreboardEntry,
)


def _mock_llm_with_json(payload: dict) -> GroqLLM:
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
    )
    return GroqLLM(settings=Settings(_env_file=None, llm_api_key="gsk_test"), client=mock_openai)


# ---------------------------------------------------------------------------
# Item 10 — Ground `avoid`
# ---------------------------------------------------------------------------


def test_diagnose_alert_grounds_avoid_in_failed_memory_or_scoreboard() -> None:
    mock_memory = MagicMock(spec=HindsightMemory)
    mock_memory.settings = Settings(_env_file=None)
    mock_memory.recall_incidents.return_value = [
        RecalledMemory(
            id="m1",
            document_id="INC-001",
            incident_id="INC-001",
            text="Failed fix: Restarted the pods briefly helped then errors returned.",
            semantic_score=0.88,
            keyword_score=14.0,
        )
    ]

    mock_ledger = MagicMock()
    mock_ledger.get_scoreboard.return_value = [
        ScoreboardEntry(fix="Flush Redis cache", worked=0, failed=2),
        ScoreboardEntry(fix="Raise DB pool size", worked=3, failed=0),
    ]

    llm = _mock_llm_with_json(
        {
            "likely_cause": "DB pool leak.",
            "steps": [{"step": "Check pg_stat_activity", "risk": "read-only"}],
            "avoid": [
                {"action": "Restart pods", "reason": "Normalized match to failed memory line"},
                {"action": "Flush Redis cache", "reason": "Failed twice in scoreboard"},
                {"action": "Raise DB pool size", "reason": "Worked only — must be dropped"},
                {"action": "Drop production database", "reason": "Hallucinated — must be dropped"},
            ],
            "evidence": ["INC-001"],
            "confidence": "high",
        }
    )

    resp = diagnose_alert(
        alert="checkout-api 500s",
        use_memory=True,
        memory=mock_memory,
        llm=llm,
        ledger=mock_ledger,
    )
    kept_actions = [item.action for item in resp.avoid]
    assert kept_actions == ["Restart pods", "Flush Redis cache"]


# ---------------------------------------------------------------------------
# Item 11 — Dedup key & centralized Settings thresholds
# ---------------------------------------------------------------------------


def test_select_diverse_memories_dedups_per_incident_key_not_text_only() -> None:
    shared_text = "Restarting pods did not fix elevated 500 errors."
    memories = [
        RecalledMemory(
            id="m1",
            incident_id="INC-001",
            text=shared_text,
            semantic_score=0.82,
            keyword_score=10.0,
        ),
        RecalledMemory(
            id="m2",
            incident_id="INC-001",
            text=shared_text,
            semantic_score=0.85,
            keyword_score=12.0,
        ),
        RecalledMemory(
            id="m3",
            incident_id="INC-002",
            text=shared_text,
            semantic_score=0.81,
            keyword_score=9.0,
        ),
    ]
    selected = _select_diverse_memories(memories, limit=10)
    assert len(selected) == 2
    assert {(m.incident_id, m.id) for m in selected} == {
        ("INC-001", "m2"),
        ("INC-002", "m3"),
    }


def test_centralized_threshold_settings_affect_recall_and_agent_ranking() -> None:
    strict_settings = Settings(
        _env_file=None,
        hindsight_api_key="hsk_test",
        min_semantic_score=0.90,
        min_keyword_score=20.0,
    )
    mock_client = MagicMock()
    mock_client.recall.return_value = SimpleNamespace(
        results=[
            SimpleNamespace(
                id="m-mid",
                document_id="INC-001",
                text="passes default but fails strict thresholds",
                context=None,
                tags=["INC-001"],
                scores=SimpleNamespace(semantic=0.80, keyword=12.0),
            ),
            SimpleNamespace(
                id="m-high",
                document_id="INC-002",
                text="passes strict semantic threshold",
                context=None,
                tags=["INC-002"],
                scores=SimpleNamespace(semantic=0.92, keyword=5.0),
            ),
        ]
    )
    mem = HindsightMemory(settings=strict_settings, client=mock_client)
    items = mem.recall_incidents("alert")
    assert [m.incident_id for m in items] == ["INC-002"]

    assert _resolve_thresholds(mem) == (0.90, 20.0)

    # Verify ranking respects min_semantic / min_keyword passed into _select_diverse_memories
    inc_a = [
        RecalledMemory(
            id=f"a-{i}",
            incident_id="INC-A",
            text=f"INC-A line {i}",
            semantic_score=0.85,
            keyword_score=12.0,
        )
        for i in range(8)
    ]
    inc_b = [
        RecalledMemory(
            id=f"b-{i}",
            incident_id="INC-B",
            text=f"INC-B line {i}",
            semantic_score=0.91 if i == 0 else 0.70,
            keyword_score=1.0,
        )
        for i in range(8)
    ]
    # Under default (0.72/8.0), INC-A has 8 qualifying hits vs INC-B's 1 -> INC-A leads
    default_ranked = _select_diverse_memories(inc_a + inc_b, limit=14, min_semantic=0.72, min_keyword=8.0)
    assert default_ranked[0].incident_id == "INC-A"
    # Under strict (0.90/20.0), INC-B has 1 qualifying hit vs INC-A's 0 -> INC-B leads
    strict_ranked = _select_diverse_memories(inc_a + inc_b, limit=14, min_semantic=0.90, min_keyword=20.0)
    assert strict_ranked[0].incident_id == "INC-B"


# ---------------------------------------------------------------------------
# Item 12 — `scores is None` fail-closed
# ---------------------------------------------------------------------------


def test_recall_incidents_scores_none_fails_closed_and_keeps_matched_siblings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mock_client = MagicMock()
    mock_client.recall.return_value = SimpleNamespace(
        results=[
            SimpleNamespace(
                id="m-unscored-orphan",
                document_id="INC-999",
                text="unscored unrelated item",
                context=None,
                tags=["INC-999"],
                scores=None,
            ),
            SimpleNamespace(
                id="m-match",
                document_id="INC-010",
                text="matched root cause",
                context=None,
                tags=["INC-010"],
                scores=SimpleNamespace(semantic=0.84, keyword=11.0),
            ),
            SimpleNamespace(
                id="m-unscored-sibling",
                document_id="INC-010",
                text="unscored sibling failed fix",
                context=None,
                tags=["INC-010"],
                scores=None,
            ),
        ]
    )
    mem = HindsightMemory(
        settings=Settings(_env_file=None, hindsight_api_key="hsk_test"),
        client=mock_client,
    )

    with caplog.at_level(logging.WARNING, logger="app.memory"):
        results = mem.recall_incidents("alert")

    assert [r.id for r in results] == ["m-match", "m-unscored-sibling"]
    assert any("missing scores" in rec.message.lower() for rec in caplog.records)


# ---------------------------------------------------------------------------
# Item 13 — Sync tracking, retry, empty fix_key, and submitter
# ---------------------------------------------------------------------------


def test_ledger_migrates_older_schema_without_sync_columns(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE outcomes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_key TEXT UNIQUE NOT NULL,
                incident_id TEXT NOT NULL,
                service TEXT NOT NULL,
                fix_key TEXT NOT NULL,
                fix_label TEXT NOT NULL,
                worked INTEGER NOT NULL CHECK (worked IN (0, 1)),
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            "INSERT INTO outcomes (doc_key, incident_id, service, fix_key, fix_label, worked) "
            "VALUES ('INC-1:win', 'INC-1', 'billing', 'fix', 'Fix', 1)"
        )
        conn.commit()
    finally:
        conn.close()

    ledger = OutcomeLedger(db_path=db_path)
    check_conn = ledger._connect()
    try:
        cols = {row["name"] for row in check_conn.execute("PRAGMA table_info(outcomes)").fetchall()}
        assert "synced" in cols
        assert "payload_json" in cols
        row = check_conn.execute("SELECT synced, payload_json FROM outcomes WHERE doc_key = 'INC-1:win'").fetchone()
        assert row["synced"] == 1
        assert row["payload_json"] == ""
    finally:
        check_conn.close()


def test_feedback_sync_tracking_mark_synced_and_retry(tmp_path: Path) -> None:
    ledger = OutcomeLedger(db_path=tmp_path / "sync.db")
    mock_memory = MagicMock(spec=HindsightMemory)
    mock_memory.retain_incident.side_effect = HindsightUnavailableError("offline")

    req1 = FeedbackRequest(
        alert="billing 500 timeout",
        service="billing",
        action="Restart billing pods",
        worked=False,
    )
    req2 = FeedbackRequest(
        alert="search 504 timeout",
        service="search",
        action="Clear search cache",
        worked=False,
    )

    res1 = record_feedback(req1, mock_memory, ledger)
    res2 = record_feedback(req2, mock_memory, ledger)
    assert res1.status == "recorded_local_only"
    assert res2.status == "recorded_local_only"

    unsynced = ledger.get_unsynced_outcomes()
    assert len(unsynced) == 2
    assert all(row["payload_json"] for row in unsynced)

    # First retry succeeds, second still fails with HindsightUnavailableError
    mock_memory.retain_incident.side_effect = [True, HindsightUnavailableError("still down")]
    summary = retry_unsynced_feedback(mock_memory, ledger)
    assert summary == {"attempted": 2, "synced": 1, "failed": 1}

    remaining = ledger.get_unsynced_outcomes()
    assert [row["doc_key"] for row in remaining] == [res2.document_id]

    # Direct mark_synced flips remaining row to synced=1
    ledger.mark_synced(str(res2.document_id))
    assert ledger.get_unsynced_outcomes() == []


def test_empty_fix_key_raises_value_error_and_returns_422(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = OutcomeLedger(db_path=tmp_path / "empty_key.db")
    with pytest.raises(ValueError, match="alphanumeric"):
        ledger.record_outcome(
            doc_key="k1",
            incident_id="INC-001",
            service="billing",
            action="!!!",
            worked=False,
        )

    monkeypatch.setenv("API_KEY", "")
    get_settings.cache_clear()
    try:
        client = TestClient(app)
        resp = client.post(
            "/feedback",
            json={
                "alert": "billing 500",
                "service": "billing",
                "action": "!!!",
                "worked": False,
            },
        )
        assert resp.status_code == 422
    finally:
        get_settings.cache_clear()


def test_make_feedback_doc_id_scopes_by_submitter() -> None:
    id_alice_1 = OutcomeLedger.make_feedback_doc_id("billing", "500s", "Restart pods", False, submitter="alice")
    id_alice_2 = OutcomeLedger.make_feedback_doc_id("billing", "500s", "Restart pods", False, submitter="  Alice ")
    id_bob = OutcomeLedger.make_feedback_doc_id("billing", "500s", "Restart pods", False, submitter="bob")
    id_anon_1 = OutcomeLedger.make_feedback_doc_id("billing", "500s", "Restart pods", False)
    id_anon_2 = OutcomeLedger.make_feedback_doc_id("billing", "500s", "Restart pods", False)

    assert id_alice_1 == id_alice_2
    assert id_alice_1 != id_bob
    assert id_anon_1 == id_anon_2
    assert id_anon_1 != id_alice_1


# ---------------------------------------------------------------------------
# Item 14 — normalize_fix canonicalization & approximate default
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Restart pods", "Restarted the pods"),
        ("Clearing cache", "Cleared the cache"),
        ("Rolling back deployment", "Rollback deployment"),
    ],
)
def test_normalize_fix_canonicalizes_common_inflections(a: str, b: str) -> None:
    key_a, _ = normalize_fix(a)
    key_b, _ = normalize_fix(b)
    assert key_a == key_b


def test_scoreboard_entry_approximate_defaults_true() -> None:
    entry = ScoreboardEntry(fix="Restart pods", worked=0, failed=1)
    assert entry.approximate is True


# ---------------------------------------------------------------------------
# Item 15 — Project-root anchoring & SecretStr
# ---------------------------------------------------------------------------


def test_settings_anchors_relative_ledger_path_and_preserves_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    rel_settings = Settings(_env_file=None, ledger_db_path="data/custom.db")
    assert Path(rel_settings.ledger_db_path) == (PROJECT_ROOT / "data" / "custom.db").resolve()

    abs_db = (tmp_path / "explicit.db").resolve()
    abs_settings = Settings(_env_file=None, ledger_db_path=str(abs_db))
    assert Path(abs_settings.ledger_db_path) == abs_db


def test_settings_api_keys_are_secret_str_and_masked() -> None:
    settings = Settings(
        _env_file=None,
        hindsight_api_key="hsk_super_secret_123",
        llm_api_key="gsk_super_secret_456",
        api_key="api_super_secret_789",
    )
    assert isinstance(settings.hindsight_api_key, SecretStr)
    assert isinstance(settings.llm_api_key, SecretStr)
    assert isinstance(settings.api_key, SecretStr)

    rendered = f"{settings!r} {settings!s}"
    assert "hsk_super_secret_123" not in rendered
    assert "gsk_super_secret_456" not in rendered
    assert "api_super_secret_789" not in rendered
    assert settings.hindsight_api_key.get_secret_value() == "hsk_super_secret_123"
    assert settings.llm_api_key.get_secret_value() == "gsk_super_secret_456"
    assert settings.api_key.get_secret_value() == "api_super_secret_789"


# ---------------------------------------------------------------------------
# Item 16 — Postmortem grounding & used_memory
# ---------------------------------------------------------------------------


def test_postmortem_prompt_grounding_and_used_memory_flag() -> None:
    prompt_lower = _POSTMORTEM_SYSTEM_PROMPT.lower()
    assert "use only data provided" in prompt_lower
    assert "'unknown'" in prompt_lower or "unknown" in prompt_lower

    llm_payload = {
        "title": "Outage",
        "summary": "unknown",
        "timeline": ["unknown"],
        "root_cause": "unknown",
        "follow_ups": ["unknown"],
    }
    mock_memory = MagicMock(spec=HindsightMemory)
    mock_memory.settings = Settings(_env_file=None)

    mock_memory.recall_incidents.return_value = []
    pm_empty = draft_postmortem(
        PostmortemRequest(alert="500 spike", actions=["checked logs"]),
        memory=mock_memory,
        llm=_mock_llm_with_json(llm_payload),
    )
    assert pm_empty.used_memory is False

    mock_memory.recall_incidents.return_value = [
        RecalledMemory(id="m1", incident_id="INC-001", text="prior pool leak")
    ]
    pm_with_mem = draft_postmortem(
        PostmortemRequest(alert="500 spike", actions=["checked logs"]),
        memory=mock_memory,
        llm=_mock_llm_with_json(llm_payload),
    )
    assert pm_with_mem.used_memory is True


# ---------------------------------------------------------------------------
# Batch 2 cleanup — generate_json repair prompt caps str(first_err) at 600 chars
# ---------------------------------------------------------------------------


def test_llm_generate_json_caps_validation_error_text_at_600_chars() -> None:
    # Build invalid output producing a Pydantic ValidationError well over 1000 characters
    oversized_bad_json = json.dumps(
        {
            "likely_cause": "ok",
            "steps": [{"step": i, "risk": f"invalid-risk-{i}"} for i in range(25)],
            "confidence": "bad",
        }
    )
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
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=oversized_bad_json))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=valid_json))]),
    ]
    llm = GroqLLM(settings=Settings(_env_file=None, llm_api_key="gsk_test"), client=mock_openai)
    parsed = llm.generate_json("sys", "user ctx", LLMDiagnosisOutput)
    assert parsed.likely_cause == "Pool leak"

    repair_prompt = mock_openai.chat.completions.create.call_args_list[1].kwargs["messages"][1]["content"]
    err_section = repair_prompt.split("Validation error: ", 1)[1].split("\nPrevious output:\n", 1)[0]
    assert len(err_section) == 600


# ---------------------------------------------------------------------------
# Medium #21 recheck regressions (task #23)
# ---------------------------------------------------------------------------


def test_diagnose_alert_blocks_cross_incident_avoid_leak() -> None:
    mock_memory = MagicMock(spec=HindsightMemory)
    mock_memory.settings = Settings(_env_file=None)
    mock_memory.recall_incidents.return_value = [
        RecalledMemory(
            id="m1",
            document_id="INC-001",
            incident_id="INC-001",
            text="Root cause: Pool exhausted. Successful fix: Increased pool size.",
            semantic_score=0.90,
            keyword_score=15.0,
        ),
        RecalledMemory(
            id="m2",
            document_id="INC-999",
            incident_id="INC-999",
            text="Failed fix: Flush DNS cache",
            semantic_score=0.78,
            keyword_score=9.0,
        ),
    ]

    mock_ledger = MagicMock()
    mock_ledger.get_scoreboard.return_value = []

    llm = _mock_llm_with_json(
        {
            "likely_cause": "Pool exhausted.",
            "steps": [{"step": "Check pool metrics", "risk": "read-only"}],
            "avoid": [{"action": "Flush DNS cache", "reason": "From unrelated INC-999"}],
            "evidence": ["INC-001"],
            "confidence": "high",
        }
    )

    resp = diagnose_alert(
        alert="checkout-api 500s",
        use_memory=True,
        memory=mock_memory,
        llm=llm,
        ledger=mock_ledger,
    )
    assert resp.evidence == ["INC-001"]
    assert resp.avoid == []


@pytest.mark.parametrize(
    ("memory_text", "scoreboard", "action", "expected_kept"),
    [
        # Against failed fix prose mentioning service and symptom
        (
            "Failed fix: Restarting checkout-api pods did not help DB pool exhaustion",
            [],
            "pods",
            False,
        ),
        (
            "Failed fix: Restarting checkout-api pods did not help DB pool exhaustion",
            [],
            "restart",
            False,
        ),
        (
            "Failed fix: Restarting checkout-api pods did not help DB pool exhaustion",
            [],
            "exhausted",
            False,
        ),
        (
            "Failed fix: Restarting checkout-api pods did not help DB pool exhaustion",
            [],
            "because",
            False,
        ),
        (
            "Failed fix: Restarting checkout-api pods did not help DB pool exhaustion",
            [],
            "db pool",
            False,
        ),
        (
            "Failed fix: Restarting checkout-api pods did not help DB pool exhaustion",
            [],
            "checkout-api",
            False,
        ),
        (
            "Failed fix: Restarting checkout-api pods did not help DB pool exhaustion",
            [],
            "Restart pods",
            True,
        ),
        (
            "Failed fix: Restarting checkout-api pods did not help DB pool exhaustion",
            [],
            "Restarted the pods",
            True,
        ),
        # Trailing successful fix clause must not ground avoid
        (
            "Failed fix: Restart pods; Successful fix: Increased DB connection pool size",
            [],
            "Increased DB connection pool size",
            False,
        ),
        (
            "Failed fix: Restart pods; Successful fix: Increased DB connection pool size",
            [],
            "Restart pods",
            True,
        ),
        # Alert line must not ground avoid
        (
            "Alert: checkout-api failed to connect to primary database",
            [],
            "primary database",
            False,
        ),
        (
            "Alert: checkout-api failed to connect to primary database",
            [],
            "connect",
            False,
        ),
        # Scoreboard entry requires full/meaningful match, not single token
        (
            "",
            [ScoreboardEntry(fix="Restart redis", worked=0, failed=2)],
            "restart",
            False,
        ),
        (
            "",
            [ScoreboardEntry(fix="Restart redis", worked=0, failed=2)],
            "Restart redis",
            True,
        ),
    ],
)
def test_filter_grounded_avoid_rejects_false_positives_and_keeps_valid_matches(
    memory_text: str,
    scoreboard: list[ScoreboardEntry],
    action: str,
    expected_kept: bool,
) -> None:
    recalled = (
        [RecalledMemory(id="m1", incident_id="INC-001", text=memory_text)] if memory_text else []
    )
    kept = _filter_grounded_avoid(
        [AvoidItem(action=action, reason="test")],
        recalled,
        scoreboard,
    )
    if expected_kept:
        assert [item.action for item in kept] == [action]
    else:
        assert kept == []


@pytest.mark.parametrize("bad_action", ["the", "a an the", "the (note)"])
def test_feedback_request_rejects_stopword_only_actions(bad_action: str) -> None:
    with pytest.raises(ValidationError):
        FeedbackRequest(
            alert="checkout-api 500s",
            service="checkout-api",
            action=bad_action,
            worked=False,
        )


def test_post_feedback_rejects_action_the_with_422_when_ledger_is_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("API_KEY", "")
    monkeypatch.setenv("LEDGER_DB_PATH", str(tmp_path))
    get_settings.cache_clear()
    retain_mock = MagicMock(return_value=True)
    monkeypatch.setattr("app.main.HindsightMemory.retain_incident", retain_mock)

    try:
        with TestClient(app) as client:
            assert app.state.ledger is None
            resp = client.post(
                "/feedback",
                json={
                    "alert": "checkout-api 500s",
                    "service": "checkout-api",
                    "action": "the",
                    "worked": False,
                },
            )
            assert resp.status_code == 422
            retain_mock.assert_not_called()
    finally:
        get_settings.cache_clear()

