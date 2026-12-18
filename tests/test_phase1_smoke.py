"""Phase 1 tests: config, Hindsight client wrapper, Groq client wrapper, and /health."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import GroqLLM, LLMError
from app.main import app
from app.memory import HindsightMemory, HindsightUnavailableError


def test_settings_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.hindsight_url == "https://api.hindsight.vectorize.io"
    assert settings.llm_base_url == "https://api.groq.com/openai/v1"
    assert settings.llm_model == "openai/gpt-oss-120b"
    assert settings.bank_id == "incident-memory-agent"


def test_hindsight_retain_and_recall_use_stable_document_id() -> None:
    mock_client = MagicMock()
    mock_client.retain.return_value = SimpleNamespace(success=True)
    mock_client.recall.return_value = SimpleNamespace(
        results=[
            SimpleNamespace(
                id="mem-1",
                document_id="INC-001",
                text="checkout-api pool leak fixed by raising pool size",
                context="incident",
                scores=SimpleNamespace(semantic=0.85, keyword=12.0),
            )
        ]
    )

    settings = Settings(
        _env_file=None,
        hindsight_url="https://api.hindsight.vectorize.io",
        hindsight_api_key="hsk_test",
        bank_id="test-bank",
    )
    mem = HindsightMemory(settings=settings, client=mock_client)

    ok = mem.retain_incident(document_id="INC-001", content="test content", tags=["checkout-api"])
    assert ok is True
    mock_client.retain.assert_called_once()
    retain_kwargs = mock_client.retain.call_args.kwargs
    assert retain_kwargs["document_id"] == "INC-001"
    assert retain_kwargs["update_mode"] == "replace"
    assert retain_kwargs["bank_id"] == "test-bank"

    recalled = mem.recall_incidents("checkout-api 500")
    assert len(recalled) == 1
    assert recalled[0].id == "mem-1"
    assert recalled[0].document_id == "INC-001"


def test_hindsight_unreachable_raises_typed_error() -> None:
    mock_client = MagicMock()
    mock_client.recall.side_effect = ConnectionError("network down")
    settings = Settings(_env_file=None, hindsight_api_key="hsk_test")
    mem = HindsightMemory(settings=settings, client=mock_client)

    try:
        mem.recall_incidents("test query")
        assert False, "Expected HindsightUnavailableError"
    except HindsightUnavailableError as exc:
        assert "network down" in str(exc)


def test_groq_llm_smoke_test_uses_configured_model() -> None:
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))]
    )
    settings = Settings(
        _env_file=None,
        llm_api_key="gsk_test",
        llm_model="openai/gpt-oss-120b",
    )
    llm = GroqLLM(settings=settings, client=mock_openai)
    assert llm.smoke_test() == "OK"
    call_kwargs = mock_openai.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "openai/gpt-oss-120b"
    assert call_kwargs["max_tokens"] == 256


def test_groq_llm_empty_content_raises_llm_error() -> None:
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=""))]
    )
    settings = Settings(_env_file=None, llm_api_key="gsk_test")
    llm = GroqLLM(settings=settings, client=mock_openai)
    try:
        llm.smoke_test()
        assert False, "Expected LLMError on empty content"
    except LLMError as exc:
        assert "empty content" in str(exc).lower()


def test_health_endpoint_degraded_without_keys(monkeypatch) -> None:
    monkeypatch.setenv("HINDSIGHT_API_KEY", "")
    monkeypatch.setenv("LLM_API_KEY", "")
    from app.config import get_settings

    get_settings.cache_clear()
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "degraded"
    assert data["hindsight_ok"] is False
    assert data["llm_configured"] is False
    assert data["warning"] is not None
    get_settings.cache_clear()
