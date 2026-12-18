"""Phase 4 tests: SQLite ledger, idempotent outcome seeding, /feedback, and scoreboard."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.agent import diagnose_alert, record_feedback
from app.config import Settings
from app.ledger import OutcomeLedger
from app.llm import GroqLLM
from app.main import app
from app.memory import HindsightMemory, HindsightUnavailableError
from app.schemas import FeedbackRequest, LLMDiagnosisOutput, RecalledMemory
from scripts.seed import load_incidents

ROOT = Path(__file__).resolve().parent.parent


def test_ledger_seed_is_idempotent_and_counts_accurately(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.db"
    ledger = OutcomeLedger(db_path=db_path)
    incidents = load_incidents(ROOT / "data" / "incidents.json")

    ledger.seed_from_incidents(incidents)
    ledger.seed_from_incidents(incidents)  # Second seed must not double-count

    scoreboard = ledger.get_scoreboard(incident_ids=["INC-001", "INC-003"])
    by_fix = {entry.fix: entry for entry in scoreboard}
    assert by_fix["Restarted checkout-api pods"].worked == 0
    assert by_fix["Restarted checkout-api pods"].failed == 3


def test_diagnose_uses_ledger_scoreboard_not_llm(tmp_path: Path) -> None:
    ledger = OutcomeLedger(db_path=tmp_path / "ledger.db")
    incidents = load_incidents(ROOT / "data" / "incidents.json")
    ledger.seed_from_incidents(incidents)

    mock_memory = MagicMock(spec=HindsightMemory)
    mock_memory.recall_incidents.return_value = [
        RecalledMemory(id="m1", document_id="INC-001", incident_id="INC-001", text="INC-001 pool leak"),
        RecalledMemory(id="m2", document_id="INC-003", incident_id="INC-003", text="INC-003 pool leak"),
    ]
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "likely_cause": "DB pool leak",
                            "steps": [{"step": "Check pg_stat_activity", "risk": "read-only"}],
                            "avoid": [{"action": "Restarted checkout-api pods", "reason": "Failed twice"}],
                            "evidence": ["INC-001", "INC-003"],
                            "confidence": "high",
                        }
                    )
                )
            )
        ]
    )
    llm = GroqLLM(settings=Settings(_env_file=None, llm_api_key="gsk_test"), client=mock_openai)

    resp = diagnose_alert(
        alert="checkout-api 500s",
        use_memory=True,
        memory=mock_memory,
        llm=llm,
        ledger=ledger,
    )
    assert len(resp.scoreboard) >= 1
    by_fix = {s.fix: s for s in resp.scoreboard}
    assert by_fix["Restarted checkout-api pods"].failed == 3
    assert by_fix["Restarted checkout-api pods"].worked == 0


def test_record_feedback_redacts_and_updates_scoreboard(tmp_path: Path) -> None:
    ledger = OutcomeLedger(db_path=tmp_path / "ledger.db")
    mock_memory = MagicMock(spec=HindsightMemory)
    mock_memory.retain_incident.return_value = True

    req = FeedbackRequest(
        alert="checkout-api 500s from 10.24.18.42",
        service="checkout-api",
        action="Flush Redis cache",
        worked=False,
        real_cause="DB pool leak reported by oncall@shop.example.com",
        notes="Token Bearer sk_live_demo987654321 failed",
        incident_ids=["INC-001"],
    )
    res = record_feedback(payload=req, memory=mock_memory, ledger=ledger)

    assert res.status == "recorded"
    assert res.retained is True
    assert res.document_id and res.document_id.startswith("FB-")

    retain_content = mock_memory.retain_incident.call_args.kwargs["content"]
    assert "10.24.18.42" not in retain_content
    assert "oncall@shop.example.com" not in retain_content
    assert "sk_live_demo987654321" not in retain_content
    assert "Failed fix (DO NOT TRY / AVOID): Flush Redis cache" in retain_content

    board = ledger.get_scoreboard(incident_ids=[res.document_id])
    assert len(board) == 1
    assert board[0].fix == "Flush Redis cache"
    assert board[0].worked == 0
    assert board[0].failed == 1


def test_record_feedback_hindsight_down_saves_locally(tmp_path: Path) -> None:
    ledger = OutcomeLedger(db_path=tmp_path / "ledger.db")
    mock_memory = MagicMock(spec=HindsightMemory)
    mock_memory.retain_incident.side_effect = HindsightUnavailableError("offline")

    req = FeedbackRequest(
        alert="search 504 timeout",
        service="search",
        action="Restart search pods",
        worked=False,
    )
    res = record_feedback(payload=req, memory=mock_memory, ledger=ledger)
    assert res.status == "recorded_local_only"
    assert res.retained is False
    assert res.warning is not None and "local ledger only" in res.warning.lower()

    board = ledger.get_scoreboard(incident_ids=[res.document_id])
    assert board[0].failed == 1


def test_post_feedback_endpoint_then_diagnose_shows_avoid_and_scoreboard(
    tmp_path: Path, monkeypatch
) -> None:
    db_path = tmp_path / "api_ledger.db"
    monkeypatch.setenv("LEDGER_DB_PATH", str(db_path))
    monkeypatch.setenv("HINDSIGHT_API_KEY", "hsk_test")
    monkeypatch.setenv("LLM_API_KEY", "gsk_test")
    from app.config import get_settings

    get_settings.cache_clear()
    retained_docs: dict[str, str] = {}

    def fake_retain(self, **kwargs):
        retained_docs[kwargs["document_id"]] = kwargs["content"]
        return True

    def fake_recall(self, **kwargs):
        return [
            RecalledMemory(
                id="m-fb",
                document_id=doc_id,
                incident_id=doc_id,
                text=text,
            )
            for doc_id, text in retained_docs.items()
        ]

    monkeypatch.setattr("app.main.HindsightMemory.retain_incident", fake_retain)
    monkeypatch.setattr("app.main.HindsightMemory.recall_incidents", fake_recall)
    monkeypatch.setattr(
        "app.main.GroqLLM.generate_json",
        lambda self, **kwargs: LLMDiagnosisOutput(
            likely_cause="Redis cache flush did not help disk exhaustion.",
            steps=[{"step": "Check df -h", "risk": "read-only"}],
            avoid=[{"action": "Flush Redis cache", "reason": "Recorded as failed fix in feedback"}],
            evidence=list(retained_docs.keys()),
            confidence="medium",
        ),
    )

    client = TestClient(app)
    fb_resp = client.post(
        "/feedback",
        json={
            "alert": "checkout-api disk full ENOSPC",
            "service": "checkout-api",
            "action": "Flush Redis cache",
            "worked": False,
            "real_cause": "Unrotated logs",
            "notes": "Did nothing",
            "incident_ids": [],
        },
    )
    assert fb_resp.status_code == 200
    fb_data = fb_resp.json()
    assert fb_data["retained"] is True

    diag_resp = client.post(
        "/diagnose",
        json={"alert": "checkout-api disk full ENOSPC", "use_memory": True},
    )
    assert diag_resp.status_code == 200
    diag = diag_resp.json()
    assert any("Flush Redis cache" in item["action"] for item in diag["avoid"])
    assert diag["scoreboard"] == [
        {"fix": "Flush Redis cache", "worked": 0, "failed": 1, "approximate": True}
    ]
    get_settings.cache_clear()
