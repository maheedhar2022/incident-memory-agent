"""Phase 3 tests: /diagnose, citation filtering, memory-off, Hindsight fallback, JSON retry."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.agent import diagnose_alert
from app.config import Settings
from app.llm import GroqLLM, LLMError
from app.main import app
from app.memory import HindsightMemory, HindsightUnavailableError
from app.schemas import LLMDiagnosisOutput, RecalledMemory


def _mock_llm_with_payload(payload: dict) -> GroqLLM:
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
    )
    return GroqLLM(settings=Settings(_env_file=None, llm_api_key="gsk_test"), client=mock_openai)


def test_diagnose_use_memory_false_skips_recall_and_ledger() -> None:
    mock_memory = MagicMock(spec=HindsightMemory)
    mock_ledger = MagicMock()
    llm = _mock_llm_with_payload(
        {
            "likely_cause": "Possible DB pool exhaustion.",
            "steps": [
                {"step": "Restart service", "risk": "medium"},
                {"step": "Check pg_stat_activity", "risk": "read-only"},
            ],
            "avoid": [{"action": "Restart pods", "reason": "Avoid blind restarts without checking DB pool"}],
            "evidence": ["INC-001"],
            "confidence": "medium",
        }
    )

    resp = diagnose_alert(
        alert="checkout-api 500s from 10.24.18.42 with Bearer sk_live_secret12345",
        use_memory=False,
        memory=mock_memory,
        llm=llm,
        ledger=mock_ledger,
    )

    mock_memory.recall_incidents.assert_not_called()
    mock_ledger.get_scoreboard.assert_not_called()
    assert resp.used_memory is False
    assert resp.evidence == []
    assert resp.recalled_memories == []
    assert len(resp.avoid) == 1
    assert resp.scoreboard == []
    # Read-only step must come first
    assert resp.steps[0].risk == "read-only"
    # Alert secrets must be redacted before reaching LLM
    sent_user_prompt = llm.client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "10.24.18.42" not in sent_user_prompt
    assert "sk_live_secret12345" not in sent_user_prompt
    assert "<UNTRUSTED_ALERT_DATA>" in sent_user_prompt


def test_diagnose_drops_unrecalled_citations() -> None:
    mock_memory = MagicMock(spec=HindsightMemory)
    mock_memory.recall_incidents.return_value = [
        RecalledMemory(
            id="mem-1",
            document_id="INC-001",
            incident_id="INC-001",
            text="checkout-api DB pool leak; restarting pods helped briefly; email oncall@shop.example.com",
        )
    ]
    llm = _mock_llm_with_payload(
        {
            "likely_cause": "DB connection pool leak.",
            "steps": [{"step": "Inspect pg_stat_activity", "risk": "read-only"}],
            "avoid": [{"action": "Restarting pods", "reason": "Only helped briefly in INC-001"}],
            "evidence": ["INC-001", "INC-999"],
            "confidence": "high",
        }
    )

    resp = diagnose_alert(
        alert="checkout-api 500s, DB connection timeouts",
        use_memory=True,
        memory=mock_memory,
        llm=llm,
    )

    assert resp.used_memory is True
    assert resp.evidence == ["INC-001"]
    assert "INC-999" not in resp.evidence
    assert resp.confidence == "high"
    assert len(resp.avoid) == 1
    sent_user_prompt = llm.client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "oncall@shop.example.com" not in sent_user_prompt
    assert "<UNTRUSTED_MEMORY_DATA>" in sent_user_prompt


def test_diagnose_nothing_relevant_recalled_forces_low_confidence() -> None:
    mock_memory = MagicMock(spec=HindsightMemory)
    mock_memory.recall_incidents.return_value = []
    llm = _mock_llm_with_payload(
        {
            "likely_cause": "Local disk volume is full.",
            "steps": [{"step": "Check df -h", "risk": "read-only"}],
            "avoid": [{"action": "Made-up avoid", "reason": "Hallucinated"}],
            "evidence": ["INC-001"],
            "confidence": "high",
        }
    )

    resp = diagnose_alert(
        alert="OSError: No space left on device",
        use_memory=True,
        memory=mock_memory,
        llm=llm,
    )

    assert resp.used_memory is True
    assert resp.evidence == []
    assert resp.avoid == []
    assert resp.confidence == "low"
    assert "no relevant past incident recalled" in resp.likely_cause.lower()


def test_diagnose_hindsight_down_returns_warning_without_memory() -> None:
    mock_memory = MagicMock(spec=HindsightMemory)
    mock_memory.recall_incidents.side_effect = HindsightUnavailableError("timeout")
    llm = _mock_llm_with_payload(
        {
            "likely_cause": "Check database availability.",
            "steps": [{"step": "Inspect logs", "risk": "read-only"}],
            "avoid": [],
            "evidence": [],
            "confidence": "low",
        }
    )

    resp = diagnose_alert(
        alert="checkout-api 500s",
        use_memory=True,
        memory=mock_memory,
        llm=llm,
    )

    assert resp.used_memory is False
    assert resp.warning is not None
    assert "without memory" in resp.warning.lower()
    assert resp.evidence == []


def test_llm_generate_json_retries_once_on_invalid_output() -> None:
    valid_json = json.dumps(
        {
            "likely_cause": "Pool leak",
            "steps": [{"step": "Check active connections", "risk": "read-only"}],
            "avoid": [],
            "evidence": [],
            "confidence": "medium",
        }
    )
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.side_effect = [
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="not valid json"))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=valid_json))]),
    ]
    llm = GroqLLM(settings=Settings(_env_file=None, llm_api_key="gsk_test"), client=mock_openai)
    parsed = llm.generate_json("sys", "user", LLMDiagnosisOutput)
    assert parsed.likely_cause == "Pool leak"
    assert mock_openai.chat.completions.create.call_count == 2


def test_llm_generate_json_raises_after_second_failure() -> None:
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.side_effect = [
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="bad-1"))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="bad-2"))]),
    ]
    llm = GroqLLM(settings=Settings(_env_file=None, llm_api_key="gsk_test"), client=mock_openai)
    try:
        llm.generate_json("sys", "user", LLMDiagnosisOutput)
        assert False, "Expected LLMError"
    except LLMError:
        assert mock_openai.chat.completions.create.call_count == 2


def test_post_diagnose_endpoint_works(monkeypatch) -> None:
    payload = {
        "likely_cause": "Pool exhaustion",
        "steps": [{"step": "Check pg_stat_activity", "risk": "read-only"}],
        "avoid": [{"action": "Restart pods", "reason": "Helped briefly in INC-001"}],
        "evidence": ["INC-001"],
        "confidence": "high",
    }
    monkeypatch.setattr(
        "app.main.HindsightMemory.recall_incidents",
        lambda self, **kwargs: [
            RecalledMemory(
                id="m1",
                document_id="INC-001",
                incident_id="INC-001",
                text="INC-001 pool leak",
            )
        ],
    )
    monkeypatch.setattr(
        "app.main.GroqLLM.generate_json",
        lambda self, **kwargs: LLMDiagnosisOutput.model_validate(payload),
    )

    client = TestClient(app)
    resp = client.post("/diagnose", json={"alert": "checkout-api 500s", "use_memory": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["evidence"] == ["INC-001"]
    assert body["confidence"] == "high"
    assert body["used_memory"] is True


def test_build_memory_block_preserves_failed_fix_facts_beyond_index_6() -> None:
    from app.agent import _build_memory_block

    memories = [
        RecalledMemory(id=f"m{i}", incident_id="INC-003", text=f"Symptom line {i}: 500 error")
        for i in range(10)
    ] + [
        RecalledMemory(
            id="m-fix",
            incident_id="INC-001",
            text="Restarting checkout-api pods failed to resolve the issue.",
        )
    ]
    block = _build_memory_block(memories)
    assert "Restarting checkout-api pods failed to resolve the issue." in block


def test_recall_filters_low_score_and_unscored_graph_noise() -> None:
    mock_client = MagicMock()
    mock_client.recall.return_value = SimpleNamespace(
        results=[
            SimpleNamespace(
                id="m-low",
                document_id="INC-001",
                text="weak match",
                context=None,
                tags=["INC-001"],
                scores=SimpleNamespace(semantic=0.65, keyword=4.0),
            ),
            SimpleNamespace(
                id="m-none",
                document_id="INC-023",
                text="graph tail noise",
                context=None,
                tags=["INC-023"],
                scores=SimpleNamespace(semantic=None, keyword=None),
            ),
            SimpleNamespace(
                id="m-hit",
                document_id="INC-002",
                text="strong match",
                context=None,
                tags=["INC-002"],
                scores=SimpleNamespace(semantic=0.81, keyword=12.0),
            ),
        ]
    )
    mem = HindsightMemory(settings=Settings(_env_file=None, hindsight_api_key="hsk_test"), client=mock_client)
    items = mem.recall_incidents("checkout-api 500s")
    assert [i.incident_id for i in items] == ["INC-002"]


def test_post_diagnose_rejects_whitespace_only_alert() -> None:
    client = TestClient(app)
    resp = client.post("/diagnose", json={"alert": "   \t\n  ", "use_memory": True})
    assert resp.status_code == 422


def test_post_feedback_rejects_whitespace_only_required_fields() -> None:
    client = TestClient(app)
    base_payload = {
        "alert": "checkout-api 500s",
        "service": "checkout-api",
        "action": "Checked pg_stat_activity",
        "worked": True,
    }
    for field in ("alert", "service", "action"):
        bad_payload = {**base_payload, field: "  \t\n  "}
        resp = client.post("/feedback", json=bad_payload)
        assert resp.status_code == 422, f"Expected 422 when {field} is whitespace-only"


def test_recall_incidents_two_pass_retains_siblings_of_matched_incident_only() -> None:
    mock_client = MagicMock()
    mock_client.recall.return_value = SimpleNamespace(
        results=[
            SimpleNamespace(
                id="m-15-cause",
                document_id="INC-015",
                text="INC-015 root cause: host NTP clock skew on auth-east-2.",
                context=None,
                tags=["auth", "INC-015"],
                scores=SimpleNamespace(semantic=0.745, keyword=10.55),
            ),
            SimpleNamespace(
                id="m-15-avoid-low-sem",
                document_id="INC-015",
                text="Failed attempts to resolve incident INC-015 included flushing the JWKS cache.",
                context=None,
                tags=["auth", "INC-015"],
                scores=SimpleNamespace(semantic=0.7088, keyword=2.39),
            ),
            SimpleNamespace(
                id="m-15-win-none-sem",
                document_id="INC-015",
                text="Successful fix for INC-015: resync chrony NTP daemon.",
                context=None,
                tags=["auth", "INC-015"],
                scores=SimpleNamespace(semantic=None, keyword=1.98),
            ),
            SimpleNamespace(
                id="m-16-low",
                document_id="INC-016",
                text="Unrelated INC-016 low-score symptom.",
                context=None,
                tags=["auth", "INC-016"],
                scores=SimpleNamespace(semantic=0.61, keyword=3.1),
            ),
            SimpleNamespace(
                id="m-23-graph-noise",
                document_id="INC-023",
                text="Unscored graph tail noise for INC-023.",
                context=None,
                tags=["worker", "INC-023"],
                scores=SimpleNamespace(semantic=None, keyword=None),
            ),
        ]
    )
    mem = HindsightMemory(
        settings=Settings(_env_file=None, hindsight_api_key="hsk_test"),
        client=mock_client,
    )

    items = mem.recall_incidents("auth-east-2 ImmatureSignatureError iat in future")
    assert [m.id for m in items] == [
        "m-15-cause",
        "m-15-avoid-low-sem",
        "m-15-win-none-sem",
    ]


def test_recall_incidents_returns_empty_when_no_incident_passes_pass1() -> None:
    mock_client = MagicMock()
    mock_client.recall.return_value = SimpleNamespace(
        results=[
            SimpleNamespace(
                id="m-1-low",
                document_id="INC-001",
                text="checkout-api DB pool symptom",
                context=None,
                tags=["INC-001"],
                scores=SimpleNamespace(semantic=0.60, keyword=2.0),
            ),
            SimpleNamespace(
                id="m-1-sib",
                document_id="INC-001",
                text="Failed attempts on INC-001",
                context=None,
                tags=["INC-001"],
                scores=SimpleNamespace(semantic=0.55, keyword=1.0),
            ),
            SimpleNamespace(
                id="m-2-noise",
                document_id="INC-002",
                text="graph noise",
                context=None,
                tags=["INC-002"],
                scores=SimpleNamespace(semantic=None, keyword=None),
            ),
        ]
    )
    mem = HindsightMemory(
        settings=Settings(_env_file=None, hindsight_api_key="hsk_test"),
        client=mock_client,
    )

    assert mem.recall_incidents("ENOSPC No space left on device") == []


def test_select_diverse_memories_prioritizes_top_matched_incident_causes_and_failed_fixes() -> None:
    from app.agent import _select_diverse_memories

    weak_memories = [
        RecalledMemory(
            id=f"w-{i}",
            document_id=f"INC-0{16 + (i % 3)}",
            incident_id=f"INC-0{16 + (i % 3)}",
            text=f"Weakly related symptom line {i} for background noise",
            semantic_score=0.62,
            keyword_score=3.0,
        )
        for i in range(13)
    ]
    primary_memories = [
        RecalledMemory(
            id="p-sym",
            document_id="INC-019",
            incident_id="INC-019",
            text="Worker pod CrashLoopBackOff OOMKilled exit code 137 on export job.",
            semantic_score=0.86,
            keyword_score=16.0,
        ),
        RecalledMemory(
            id="p-cause",
            document_id="INC-019",
            incident_id="INC-019",
            text="Root cause: poison-pill giant export job lacked a dead-letter queue.",
            semantic_score=0.84,
            keyword_score=14.0,
        ),
        RecalledMemory(
            id="p-avoid",
            document_id="INC-019",
            incident_id="INC-019",
            text="Failed attempts to resolve INC-019 included scaling worker replicas and restarting pods.",
            semantic_score=0.70,
            keyword_score=2.5,
        ),
    ]

    selected = _select_diverse_memories(weak_memories + primary_memories, limit=14)
    assert len(selected) == 14
    selected_ids = [m.id for m in selected]
    # Primary incident (INC-019) facts must appear at the front ahead of weak incidents
    assert set(selected_ids[:3]) == {"p-sym", "p-cause", "p-avoid"}
    assert selected[0].id == "p-avoid"
    assert selected[1].id == "p-cause"

