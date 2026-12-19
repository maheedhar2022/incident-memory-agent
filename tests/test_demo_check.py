"""Offline unit tests for scripts/demo_check.py 2-pass verification and cleanup."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.config import Settings
from app.llm import GroqLLM
from app.memory import HindsightMemory
from app.schemas import LLMDiagnosisOutput, PostmortemResponse
from scripts.demo_check import (
    DEMO_FEEDBACK_ACTION,
    delete_hindsight_document,
    run_demo_check,
)


def _make_stateful_hindsight_client(async_delete: bool = False) -> MagicMock:
    docs: set[str] = {"INC-001", "INC-002"}
    retained_feedback: list[str] = []

    client = MagicMock()

    def list_documents(bank_id: str, limit: int = 200):
        return SimpleNamespace(items=[SimpleNamespace(id=doc_id) for doc_id in sorted(docs)])

    def retain(
        bank_id: str,
        content: str,
        timestamp=None,
        context=None,
        document_id=None,
        metadata=None,
        tags=None,
        update_mode="replace",
    ):
        if document_id:
            docs.add(document_id)
            retained_feedback.append(document_id)
        return SimpleNamespace(success=True)

    def recall(bank_id: str, query: str, budget: str = "mid", max_tokens: int = 2048, tags=None):
        if "no space left on device" in query.lower() or "enospc" in query.lower():
            return SimpleNamespace(results=[])
        results = [
            SimpleNamespace(
                id="m-inc1",
                document_id="INC-001",
                text="checkout-api DB connection pool leak; restarting pods failed to resolve.",
                context=None,
                tags=["checkout-api", "INC-001"],
                scores=SimpleNamespace(semantic=0.85, keyword=14.0),
            )
        ]
        for fb_id in retained_feedback:
            if fb_id in docs:
                results.append(
                    SimpleNamespace(
                        id=f"m-{fb_id}",
                        document_id=fb_id,
                        text=f"Failed fix (DO NOT TRY / AVOID): {DEMO_FEEDBACK_ACTION}",
                        context=None,
                        tags=["checkout-api", fb_id],
                        scores=SimpleNamespace(semantic=0.88, keyword=15.0),
                    )
                )
        return SimpleNamespace(results=results)

    def reflect(bank_id: str, query: str, budget: str = "low", tags=None):
        return SimpleNamespace(
            text="Recurring checkout-api pattern: unclosed DB sessions; avoid restarting pods."
        )

    def _delete_sync(bank_id: str, document_id: str):
        docs.discard(document_id)
        return SimpleNamespace(success=True)

    async def _delete_async(bank_id: str, document_id: str):
        docs.discard(document_id)
        return SimpleNamespace(success=True)

    client.list_documents.side_effect = list_documents
    client.retain.side_effect = retain
    client.recall.side_effect = recall
    client.reflect.side_effect = reflect
    client.documents = MagicMock()
    client.documents.delete_document.side_effect = _delete_async if async_delete else _delete_sync
    client._docs = docs
    return client


def _make_mock_llm(fail_postmortem: bool = False) -> GroqLLM:
    llm = MagicMock(spec=GroqLLM)

    def fake_generate_json(system_prompt: str, user_prompt: str, schema):
        if schema is PostmortemResponse:
            if fail_postmortem:
                raise RuntimeError("simulated postmortem failure mid-pass")
            return PostmortemResponse(
                title="Checkout DB Timeout Post-Mortem",
                summary="Unclosed DB sessions exhausted the checkout-api connection pool.",
                timeline=["10:00 Alert fired", "10:15 Applied pool session fix"],
                root_cause="Missing context manager on DB session checkout path.",
                follow_ups=["Add connection pool saturation alert"],
            )
        assert schema is LLMDiagnosisOutput
        if "<UNTRUSTED_MEMORY_DATA>\nNONE\n</UNTRUSTED_MEMORY_DATA>" in user_prompt:
            if "no space left on device" in user_prompt.lower():
                return LLMDiagnosisOutput(
                    likely_cause="Disk volume full; no relevant past incident found in memory.",
                    steps=[{"step": "Run df -h", "risk": "read-only"}],
                    avoid=[],
                    evidence=[],
                    confidence="low",
                )
            return LLMDiagnosisOutput(
                likely_cause="Possible database bottleneck.",
                steps=[{"step": "Check DB logs", "risk": "read-only"}],
                avoid=[{"action": "Avoid blind restart", "reason": "Generic best practice"}],
                evidence=[],
                confidence="medium",
            )
        avoid = [{"action": "Restart pods", "reason": "Failed in INC-001"}]
        evidence = ["INC-001"]
        for fb_id in dict.fromkeys(re.findall(r"FB-[0-9a-f]+", user_prompt)):
            evidence.append(fb_id)
        if DEMO_FEEDBACK_ACTION in user_prompt:
            avoid.append(
                {
                    "action": DEMO_FEEDBACK_ACTION,
                    "reason": "Recorded as failed in engineer feedback.",
                }
            )
        return LLMDiagnosisOutput(
            likely_cause="DB connection pool leak from unclosed sessions.",
            steps=[{"step": "Inspect pg_stat_activity", "risk": "read-only"}],
            avoid=avoid,
            evidence=evidence,
            confidence="high",
        )

    llm.generate_json.side_effect = fake_generate_json
    return llm


def test_run_demo_check_two_passes_and_cleans_up_state(tmp_path: Path) -> None:
    prod_db = tmp_path / "prod_ledger.db"
    settings = Settings(
        _env_file=None,
        bank_id="test-bank",
        hindsight_api_key="hsk_test",
        llm_api_key="gsk_test",
        ledger_db_path=str(prod_db),
    )
    client = _make_stateful_hindsight_client(async_delete=False)
    memory = HindsightMemory(settings=settings, client=client)
    llm = _make_mock_llm()

    report = run_demo_check(passes=2, settings=settings, memory=memory, llm=llm)

    assert len(report["passes"]) == 2
    for idx, pass_info in enumerate(report["passes"], start=1):
        assert pass_info["pass"] == idx
        assert pass_info["on_evidence"] == ["INC-001"]
        assert pass_info["novel_confidence"] == "low"
        assert pass_info["learned_in_avoid"] is True
        assert pass_info["learned_in_scoreboard"] is True
        assert pass_info["patterns_chars"] > 0

    assert len(report["cleaned_doc_ids"]) == 1
    assert report["cleaned_doc_ids"][0].startswith("FB-")
    assert report["bank_doc_count_before"] == 2
    assert report["bank_doc_count_after"] == 2
    assert client._docs == {"INC-001", "INC-002"}
    assert client.documents.delete_document.call_count >= 2
    assert not prod_db.exists()


def test_run_demo_check_cleans_up_hindsight_doc_when_step_raises(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        bank_id="test-bank",
        hindsight_api_key="hsk_test",
        llm_api_key="gsk_test",
        ledger_db_path=str(tmp_path / "unused.db"),
    )
    client = _make_stateful_hindsight_client(async_delete=False)
    memory = HindsightMemory(settings=settings, client=client)
    llm = _make_mock_llm(fail_postmortem=True)

    with pytest.raises(RuntimeError, match="simulated postmortem failure"):
        run_demo_check(passes=2, settings=settings, memory=memory, llm=llm)

    # Feedback doc created in Step 4 must still be cleaned up in finally
    assert client.documents.delete_document.called
    assert client._docs == {"INC-001", "INC-002"}


def test_delete_hindsight_document_awaits_coroutine_result() -> None:
    settings = Settings(_env_file=None, bank_id="test-bank", hindsight_api_key="hsk_test")
    client = _make_stateful_hindsight_client(async_delete=True)
    client._docs.add("FB-async123")
    memory = HindsightMemory(settings=settings, client=client)

    delete_hindsight_document(memory, "test-bank", "FB-async123")
    assert "FB-async123" not in client._docs
    assert client.documents.delete_document.call_count == 1
