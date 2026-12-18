"""Phase 2 tests: synthetic dataset, eval dataset, redaction, and idempotent seeding."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from app.config import Settings
from app.memory import HindsightMemory
from app.redact import redact_text
from scripts.seed import format_incident_memory, load_incidents, seed_incidents

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_SERVICES = {"checkout-api", "search", "auth", "worker", "billing"}
REQUIRED_INCIDENT_KEYS = {
    "id",
    "date",
    "service",
    "symptom",
    "log_excerpt",
    "cause",
    "failed_fixes",
    "successful_fix",
}


def test_incidents_dataset_shape_and_coverage() -> None:
    incidents = load_incidents(ROOT / "data" / "incidents.json")
    assert len(incidents) == 30

    ids = [inc["id"] for inc in incidents]
    assert len(set(ids)) == 30

    service_counts = Counter(inc["service"] for inc in incidents)
    assert set(service_counts.keys()) == EXPECTED_SERVICES
    assert all(count == 6 for count in service_counts.values())

    for inc in incidents:
        assert REQUIRED_INCIDENT_KEYS.issubset(inc.keys())
        assert isinstance(inc["failed_fixes"], list) and len(inc["failed_fixes"]) >= 1
        assert "no space left on device" not in inc["symptom"].lower()
        assert "enospc" not in inc["log_excerpt"].lower()


def test_eval_dataset_shape_and_not_copied() -> None:
    incidents = load_incidents(ROOT / "data" / "incidents.json")
    incident_texts = {inc["symptom"].strip().lower() for inc in incidents} | {
        inc["log_excerpt"].strip().lower() for inc in incidents
    }

    with (ROOT / "data" / "eval.json").open("r", encoding="utf-8") as fh:
        evals = json.load(fh)

    assert len(evals) == 10
    for item in evals:
        assert item["service"] in EXPECTED_SERVICES
        assert item["alert"].strip().lower() not in incident_texts
        assert item["expected_cause"]


def test_redact_text_strips_sensitive_data_preserves_versions() -> None:
    sample = (
        "Error from 10.24.18.42 by oncall@shop.example.com "
        "Authorization: Bearer sk_live_demo987654321 "
        "api_key=gsk_demo_secret_12345 version=1.3.0"
    )
    redacted = redact_text(sample)
    assert "10.24.18.42" not in redacted
    assert "oncall@shop.example.com" not in redacted
    assert "sk_live_demo987654321" not in redacted
    assert "gsk_demo_secret_12345" not in redacted
    assert "[REDACTED_IP]" in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "1.3.0" in redacted


def test_redact_text_strips_hyphenated_keys_basic_auth_and_x_api_key() -> None:
    sample = (
        "Release version=1.3.0 build v2.10.4 failed: "
        "openai=sk-proj-abc123def456ghi789 legacy=sk-test-9876543210 pub=pk-live-abc123def456 "
        "Authorization: Basic dXNlcjpzZWNyZXRwYXNz "
        "x-api-key: header_secret_12345 X-API-KEY=kv_secret_67890"
    )
    redacted = redact_text(sample)
    assert "sk-proj-abc123def456ghi789" not in redacted
    assert "sk-test-9876543210" not in redacted
    assert "pk-live-abc123def456" not in redacted
    assert "dXNlcjpzZWNyZXRwYXNz" not in redacted
    assert "header_secret_12345" not in redacted
    assert "kv_secret_67890" not in redacted
    assert "[REDACTED_KEY]" in redacted
    assert "[REDACTED_TOKEN]" in redacted
    assert "[REDACTED_SECRET]" in redacted
    assert "1.3.0" in redacted
    assert "2.10.4" in redacted


def test_format_incident_memory_redacts_before_retain() -> None:
    inc = {
        "id": "INC-TEST",
        "date": "2026-10-01",
        "service": "checkout-api",
        "symptom": "500 error",
        "log_excerpt": "host 10.24.18.42 Bearer sk_live_demo987654321 oncall@shop.example.com",
        "cause": "pool leak",
        "failed_fixes": ["restart pods"],
        "successful_fix": "fix session close",
    }
    text = format_incident_memory(inc)
    assert "10.24.18.42" not in text
    assert "sk_live_demo987654321" not in text
    assert "oncall@shop.example.com" not in text


def test_seed_incidents_uses_stable_document_ids_and_is_idempotent() -> None:
    incidents = load_incidents(ROOT / "data" / "incidents.json")
    mock_client = MagicMock()
    mock_client.retain.return_value = SimpleNamespace(success=True)
    settings = Settings(_env_file=None, hindsight_api_key="hsk_test", bank_id="test-bank")
    memory = HindsightMemory(settings=settings, client=mock_client)

    first = seed_incidents(incidents, memory)
    second = seed_incidents(incidents, memory)

    assert first == 30
    assert second == 30
    assert mock_client.retain.call_count == 60
    doc_ids = [call.kwargs["document_id"] for call in mock_client.retain.call_args_list]
    assert doc_ids[:30] == doc_ids[30:]
    assert all(call.kwargs["update_mode"] == "replace" for call in mock_client.retain.call_args_list)
