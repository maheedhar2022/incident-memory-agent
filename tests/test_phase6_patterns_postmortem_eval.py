"""Phase 6 tests: /patterns/{service}, /postmortem, and evaluate.py scoring."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.agent import draft_postmortem, get_service_patterns
from app.config import Settings
from app.llm import GroqLLM
from app.main import app
from app.memory import HindsightMemory, HindsightUnavailableError
from app.schemas import (
    AvoidItem,
    DiagnoseResponse,
    PostmortemRequest,
    PostmortemResponse,
    RecalledMemory,
)
from scripts.evaluate import load_eval_cases, score_response, summarize_results


def test_get_service_patterns_uses_reflect_and_handles_outage() -> None:
    mock_memory = MagicMock(spec=HindsightMemory)
    mock_memory.reflect_service.return_value = "Recurring DB pool leaks; avoid pod restarts."

    res = get_service_patterns("checkout-api", mock_memory)
    assert res.used_memory is True
    assert res.warning is None
    assert "DB pool leaks" in res.summary

    mock_memory.reflect_service.side_effect = HindsightUnavailableError("down")
    down = get_service_patterns("checkout-api", mock_memory)
    assert down.used_memory is False
    assert down.warning is not None and "without memory" in down.warning.lower()


def test_draft_postmortem_redacts_secrets_and_wraps_data() -> None:
    mock_memory = MagicMock(spec=HindsightMemory)
    mock_memory.recall_incidents.return_value = [
        RecalledMemory(id="m1", incident_id="INC-001", text="Prior pool leak on 10.24.18.42")
    ]
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        '{"title":"Checkout DB Pool Exhaustion",'
                        '"summary":"Unclosed sessions caused 500s.",'
                        '"timeline":["10:00 Alert fired","10:15 Patched session close"],'
                        '"root_cause":"Missing context manager in retry path",'
                        '"follow_ups":["Add pool usage alert"]}'
                    )
                )
            )
        ]
    )
    llm = GroqLLM(settings=Settings(_env_file=None, llm_api_key="gsk_test"), client=mock_openai)

    pm = draft_postmortem(
        PostmortemRequest(
            alert="500s from 10.24.18.42 with Bearer sk_live_demo987654321",
            actions=["Checked pg_stat_activity for oncall@shop.example.com"],
        ),
        memory=mock_memory,
        llm=llm,
    )
    assert pm.title == "Checkout DB Pool Exhaustion"
    assert len(pm.follow_ups) == 1
    sent_prompt = mock_openai.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "10.24.18.42" not in sent_prompt
    assert "sk_live_demo987654321" not in sent_prompt
    assert "oncall@shop.example.com" not in sent_prompt
    assert "<UNTRUSTED_ALERT_DATA>" in sent_prompt


def test_patterns_and_postmortem_endpoints(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.main.HindsightMemory.reflect_service",
        lambda self, service, query=None: f"Summary for {service}",
    )
    monkeypatch.setattr(
        "app.main.HindsightMemory.recall_incidents",
        lambda self, **kwargs: [],
    )
    monkeypatch.setattr(
        "app.main.GroqLLM.generate_json",
        lambda self, **kwargs: PostmortemResponse(
            title="Incident Post-Mortem",
            summary="Resolved pool leak.",
            timeline=["T0 alert"],
            root_cause="Unclosed DB sessions",
            follow_ups=["Add tests"],
        ),
    )

    client = TestClient(app)
    p_resp = client.get("/patterns/checkout-api")
    assert p_resp.status_code == 200
    assert p_resp.json()["summary"] == "Summary for checkout-api"

    pm_resp = client.post("/postmortem", json={"alert": "checkout-api 500s", "actions": ["Checked logs"]})
    assert pm_resp.status_code == 200
    assert pm_resp.json()["title"] == "Incident Post-Mortem"


def test_evaluate_scoring_and_summary() -> None:
    cases = load_eval_cases()
    assert len(cases) == 10
    known_case = cases[0]
    novel_case = cases[-1]

    good_on = DiagnoseResponse(
        likely_cause="DB connection pool leak from unclosed session",
        steps=[],
        avoid=[AvoidItem(action="Restart checkout-api pods", reason="Failed previously")],
        evidence=["INC-001"],
        confidence="high",
    )
    good_novel = DiagnoseResponse(
        likely_cause="No relevant past incident found; disk space exhausted",
        steps=[],
        avoid=[],
        evidence=[],
        confidence="low",
    )

    rows = [score_response(known_case, good_on), score_response(novel_case, good_novel)]
    summary = summarize_results(rows)
    assert summary["cause_accuracy"] == 1.0
    assert summary["avoid_recall"] == 1.0
    assert summary["citation_recall"] == 1.0
    assert summary["novel_restraint"] == 1.0


def test_post_postmortem_rejects_whitespace_only_alert() -> None:
    client = TestClient(app)
    resp = client.post("/postmortem", json={"alert": "   \t\n  ", "actions": ["Checked logs"]})
    assert resp.status_code == 422


def test_draft_postmortem_hindsight_down_marks_without_memory() -> None:
    mock_memory = MagicMock(spec=HindsightMemory)
    mock_memory.recall_incidents.side_effect = HindsightUnavailableError("connection refused")
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        '{"title":"Checkout Outage Post-Mortem",'
                        '"summary":"Drafted from alert and operator actions.",'
                        '"timeline":["10:00 Alert fired"],'
                        '"root_cause":"Under investigation",'
                        '"follow_ups":["Verify Hindsight connectivity"]}'
                    )
                )
            )
        ]
    )
    llm = GroqLLM(settings=Settings(_env_file=None, llm_api_key="gsk_test"), client=mock_openai)

    pm = draft_postmortem(
        PostmortemRequest(
            alert="checkout-api 500s spike",
            actions=["Checked pg_stat_activity"],
        ),
        memory=mock_memory,
        llm=llm,
    )
    assert pm.used_memory is False
    assert pm.warning is not None
    assert "hindsight unavailable" in pm.warning.lower()
    assert "without memory" in pm.warning.lower()
    sent_prompt = mock_openai.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "<UNTRUSTED_MEMORY_DATA>\nNONE\n</UNTRUSTED_MEMORY_DATA>" in sent_prompt


def test_post_postmortem_endpoint_hindsight_down_marks_without_memory(monkeypatch) -> None:
    def raise_unavailable(self, **kwargs):
        raise HindsightUnavailableError("offline")

    monkeypatch.setattr("app.main.HindsightMemory.recall_incidents", raise_unavailable)
    monkeypatch.setattr(
        "app.main.GroqLLM.generate_json",
        lambda self, **kwargs: PostmortemResponse(
            title="Fallback Post-Mortem",
            summary="Drafted without memory.",
            timeline=["T0 alert"],
            root_cause="Pending verification",
            follow_ups=["Restore Hindsight"],
        ),
    )

    client = TestClient(app)
    resp = client.post("/postmortem", json={"alert": "checkout-api 500s", "actions": ["Checked logs"]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["title"] == "Fallback Post-Mortem"
    assert body["used_memory"] is False
    assert body["warning"] is not None
    assert "without memory" in body["warning"].lower()


def test_score_response_normalizes_hyphens_and_y_plurals_fairly() -> None:
    cases = {c["id"]: c for c in load_eval_cases()}

    # EVAL-009: expected_keywords=["idempotency", "retry", "duplicate"], avoid=["timeout", "restart"]
    eval_009_resp = DiagnoseResponse(
        likely_cause="Missing idempotency key on billing charge retries causes duplicate charges.",
        steps=[],
        avoid=[AvoidItem(action="Increase HTTP timeout", reason="Failed in INC-025")],
        evidence=["INC-025"],
        confidence="high",
    )
    scored_009 = score_response(cases["EVAL-009"], eval_009_resp)
    assert scored_009["cause_match"] is True
    assert scored_009["avoid_match"] is True
    assert scored_009["citation_match"] is True

    # EVAL-007: expected_keywords=["poison", "oom", "dlq", "dead-letter"]
    eval_007_resp = DiagnoseResponse(
        likely_cause="Worker lacking a dead letter queue keeps OOMing on the same job.",
        steps=[],
        avoid=[AvoidItem(action="Restart worker pods", reason="Failed in INC-019")],
        evidence=["INC-019"],
        confidence="high",
    )
    scored_007 = score_response(cases["EVAL-007"], eval_007_resp)
    assert scored_007["cause_match"] is True

    # Fairness check: unrelated substrings ("history", "category", "try", "letter") must NOT match
    unrelated_009 = DiagnoseResponse(
        likely_cause="Transient network history category try error without details.",
        steps=[],
        avoid=[],
        evidence=[],
        confidence="low",
    )
    assert score_response(cases["EVAL-009"], unrelated_009)["cause_match"] is False

    unrelated_007 = DiagnoseResponse(
        likely_cause="Out of memory letter printed in log.",
        steps=[],
        avoid=[],
        evidence=[],
        confidence="low",
    )
    assert score_response(cases["EVAL-007"], unrelated_007)["cause_match"] is False

