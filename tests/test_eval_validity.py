"""Regression tests for Item 17: fair eval prompt framing and Memory-OFF parity."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.agent import _SYSTEM_PROMPT, diagnose_alert
from app.config import Settings
from app.llm import GroqLLM
from app.memory import HindsightMemory
from app.schemas import RecalledMemory, ScoreboardEntry

_MEMORY_BLOCK_RE = re.compile(
    r"<UNTRUSTED_MEMORY_DATA>.*?</UNTRUSTED_MEMORY_DATA>",
    re.DOTALL,
)

_FORBIDDEN_PROMPT_PHRASES = (
    "dlq",
    "dead-letter",
    "idempotency",
    "clock skew",
    "cache ttl",
    "disk full",
    "no relevant past incident was found",
    "memory mode:",
)


def _mock_llm(payload: dict) -> GroqLLM:
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
    )
    return GroqLLM(settings=Settings(_env_file=None, llm_api_key="gsk_test"), client=mock_openai)


@pytest.mark.parametrize("phrase", _FORBIDDEN_PROMPT_PHRASES)
def test_system_prompt_excludes_eval_hints_and_handicap_phrases(phrase: str) -> None:
    assert phrase not in _SYSTEM_PROMPT.lower()


def test_diagnose_alert_uses_identical_prompt_framing_for_memory_off_and_on() -> None:
    alert = "checkout-api returning 500s on /charge with connection timeout"
    base_payload = {
        "likely_cause": "Upstream timeout.",
        "steps": [{"step": "Check service logs", "risk": "read-only"}],
        "avoid": [],
        "evidence": [],
        "confidence": "low",
    }

    mock_memory = MagicMock(spec=HindsightMemory)
    mock_memory.settings = Settings(_env_file=None)
    mock_memory.recall_incidents.return_value = [
        RecalledMemory(
            id="m1",
            document_id="INC-001",
            incident_id="INC-001",
            text="Failed fix: Restart pods. Root cause: Pool exhaustion.",
            semantic_score=0.88,
            keyword_score=12.0,
        )
    ]

    llm_off = _mock_llm(base_payload)
    diagnose_alert(alert=alert, use_memory=False, memory=mock_memory, llm=llm_off)

    llm_on = _mock_llm(base_payload)
    diagnose_alert(alert=alert, use_memory=True, memory=mock_memory, llm=llm_on)

    msgs_off = llm_off.client.chat.completions.create.call_args.kwargs["messages"]
    msgs_on = llm_on.client.chat.completions.create.call_args.kwargs["messages"]

    sys_off, user_off = msgs_off[0]["content"], msgs_off[1]["content"]
    sys_on, user_on = msgs_on[0]["content"], msgs_on[1]["content"]

    assert sys_off == sys_on
    assert "memory mode:" not in user_off.lower()
    assert "memory mode:" not in user_on.lower()
    assert "<UNTRUSTED_MEMORY_DATA>\nNONE\n</UNTRUSTED_MEMORY_DATA>" in user_off
    assert "[INC-001]" in user_on

    stripped_off = _MEMORY_BLOCK_RE.sub("<UNTRUSTED_MEMORY_DATA></UNTRUSTED_MEMORY_DATA>", user_off)
    stripped_on = _MEMORY_BLOCK_RE.sub("<UNTRUSTED_MEMORY_DATA></UNTRUSTED_MEMORY_DATA>", user_on)
    assert stripped_off == stripped_on


def test_diagnose_alert_memory_off_preserves_avoid_and_confidence() -> None:
    mock_memory = MagicMock(spec=HindsightMemory)
    mock_ledger = MagicMock()
    llm = _mock_llm(
        {
            "likely_cause": "Possible DB connection exhaustion.",
            "steps": [{"step": "Inspect pg_stat_activity", "risk": "read-only"}],
            "avoid": [{"action": "Restart pods", "reason": "May drop in-flight requests"}],
            "evidence": ["INC-001"],
            "confidence": "high",
        }
    )

    resp = diagnose_alert(
        alert="checkout-api 500s",
        use_memory=False,
        memory=mock_memory,
        llm=llm,
        ledger=mock_ledger,
    )

    mock_memory.recall_incidents.assert_not_called()
    mock_ledger.get_scoreboard.assert_not_called()
    assert resp.used_memory is False
    assert resp.evidence == []
    assert resp.confidence == "high"
    assert [(a.action, a.reason) for a in resp.avoid] == [
        ("Restart pods", "May drop in-flight requests")
    ]


def test_diagnose_alert_memory_on_enforces_restraint_and_grounding() -> None:
    mock_memory = MagicMock(spec=HindsightMemory)
    mock_memory.settings = Settings(_env_file=None)

    # Empty valid_evidence -> enforces novel-alert restraint
    mock_memory.recall_incidents.return_value = []
    llm_novel = _mock_llm(
        {
            "likely_cause": "Unknown failure.",
            "steps": [{"step": "Check logs", "risk": "read-only"}],
            "avoid": [{"action": "Restart pods", "reason": "Fabricated past failure"}],
            "evidence": ["INC-999"],
            "confidence": "high",
        }
    )
    resp_novel = diagnose_alert(
        alert="novel kernel panic",
        use_memory=True,
        memory=mock_memory,
        llm=llm_novel,
    )
    assert resp_novel.used_memory is True
    assert resp_novel.evidence == []
    assert resp_novel.avoid == []
    assert resp_novel.confidence == "low"

    # Non-empty valid_evidence -> grounds avoid in evidence memories and failed scoreboard entries
    mock_memory.recall_incidents.return_value = [
        RecalledMemory(
            id="m1",
            document_id="INC-001",
            incident_id="INC-001",
            text="Failed fix: Restart pods briefly helped then failed again.",
            semantic_score=0.90,
            keyword_score=14.0,
        )
    ]
    mock_ledger = MagicMock()
    mock_ledger.get_scoreboard.return_value = [
        ScoreboardEntry(fix="Flush Redis cache", worked=0, failed=2),
        ScoreboardEntry(fix="Raise DB pool size", worked=3, failed=0),
    ]
    llm_grounded = _mock_llm(
        {
            "likely_cause": "DB pool exhaustion.",
            "steps": [{"step": "Check pool metrics", "risk": "read-only"}],
            "avoid": [
                {"action": "Restart pods", "reason": "Failed in INC-001"},
                {"action": "Flush Redis cache", "reason": "Failed in scoreboard"},
                {"action": "Raise DB pool size", "reason": "Worked only — must drop"},
                {"action": "Drop database", "reason": "Ungrounded — must drop"},
            ],
            "evidence": ["INC-001"],
            "confidence": "high",
        }
    )
    resp_grounded = diagnose_alert(
        alert="checkout-api 500s",
        use_memory=True,
        memory=mock_memory,
        llm=llm_grounded,
        ledger=mock_ledger,
    )
    assert resp_grounded.evidence == ["INC-001"]
    assert [a.action for a in resp_grounded.avoid] == ["Restart pods", "Flush Redis cache"]
