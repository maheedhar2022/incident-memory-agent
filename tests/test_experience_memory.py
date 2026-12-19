"""Tests for Hindsight Experience memory methods and /memories FastAPI endpoints."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

import app.main as app_main
from app.config import Settings
from app.memory import HindsightMemory, HindsightUnavailableError
from app.schemas import MemoryItem, RecalledMemory


def _make_recall_result(
    *,
    id: str,
    text: str,
    fact_type: str | None = "experience",
    document_id: str | None = "INC-001",
    context: str | None = "incident",
    tags: list[str] | None = None,
    semantic: float | None = 0.85,
    keyword: float | None = 1.0,
    final: float | None = 0.9,
    reranker: float | None = 0.88,
    scores_missing: bool = False,
    occurred_start: str | None = "2026-10-01T00:00:00Z",
) -> SimpleNamespace:
    scores = (
        None
        if scores_missing
        else SimpleNamespace(
            semantic=semantic,
            keyword=keyword,
            final=final,
            reranker=reranker,
        )
    )
    return SimpleNamespace(
        id=id,
        text=text,
        type=fact_type,
        context=context,
        document_id=document_id,
        tags=tags if tags is not None else ["checkout-api", "INC-001"],
        scores=scores,
        occurred_start=occurred_start,
    )


def _make_settings(**overrides) -> Settings:
    defaults = dict(
        _env_file=None,
        bank_id="test-bank",
        min_semantic_score=0.5,
        min_keyword_score=5.0,
        rate_limit="1000/minute",
        api_key=SecretStr(""),
    )
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.fixture
def api_client(monkeypatch: pytest.MonkeyPatch):
    settings = _make_settings()
    memory = MagicMock(spec=HindsightMemory)
    memory.settings = settings

    monkeypatch.setattr(app_main, "get_settings", lambda: settings)
    app_main.app.dependency_overrides[app_main.get_memory] = lambda: memory

    client = TestClient(app_main.app)
    try:
        yield SimpleNamespace(
            client=client,
            memory=memory,
            settings=settings,
            monkeypatch=monkeypatch,
        )
    finally:
        app_main.app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# HindsightMemory unit tests
# ---------------------------------------------------------------------------


def test_recall_incidents_legacy_client_compat_and_new_fields() -> None:
    calls: list[dict] = []

    class LegacyFakeClient:
        # Deliberately accepts only the original 5 keyword args.
        def recall(self, *, bank_id, query, budget, max_tokens, tags):
            calls.append(
                {
                    "bank_id": bank_id,
                    "query": query,
                    "budget": budget,
                    "max_tokens": max_tokens,
                    "tags": tags,
                }
            )
            return SimpleNamespace(
                results=[
                    _make_recall_result(
                        id="mem-exp-1",
                        text="Tried pod restart; failed.",
                        fact_type="experience",
                        document_id="INC-001",
                        semantic=0.82,
                        keyword=6.5,
                        final=0.91,
                        reranker=0.87,
                        occurred_start="2026-09-15T12:00:00Z",
                    ),
                    _make_recall_result(
                        id="mem-noise",
                        text="Unrelated DNS alert",
                        fact_type="world",
                        document_id="INC-999",
                        semantic=0.1,
                        keyword=0.5,
                        final=0.12,
                        reranker=0.1,
                    ),
                ]
            )

    mem = HindsightMemory(settings=_make_settings(), client=LegacyFakeClient())
    kept = mem.recall_incidents("db timeouts", budget="low", max_tokens=512, tags=["checkout-api"])

    assert calls == [
        {
            "bank_id": "test-bank",
            "query": "db timeouts",
            "budget": "low",
            "max_tokens": 512,
            "tags": ["checkout-api"],
        }
    ]
    assert len(kept) == 1
    item = kept[0]
    assert item.id == "mem-exp-1"
    assert item.fact_type == "experience"
    assert item.final_score == pytest.approx(0.91)
    assert item.reranker_score == pytest.approx(0.87)
    assert item.occurred_start == "2026-09-15T12:00:00Z"
    assert item.semantic_score == pytest.approx(0.82)
    assert item.keyword_score == pytest.approx(6.5)


def test_recall_with_trace_forwards_kwargs_counts_and_fails_closed_on_missing_scores() -> None:
    captured: list[dict] = []

    class TraceFakeClient:
        def recall(self, **kwargs):
            captured.append(kwargs)
            return SimpleNamespace(
                results=[
                    _make_recall_result(
                        id="m-keep",
                        text="Strong match on pool leak",
                        fact_type="experience",
                        document_id="INC-010",
                        semantic=0.80,
                        keyword=2.0,
                        final=0.88,
                        reranker=0.84,
                    ),
                    _make_recall_result(
                        id="m-sibling-no-score",
                        text="Sibling memory for INC-010 with missing scores",
                        fact_type="world",
                        document_id="INC-010",
                        scores_missing=True,
                    ),
                    _make_recall_result(
                        id="m-no-score-orphan",
                        text="Orphan memory missing scores must fail closed",
                        fact_type="experience",
                        document_id="INC-020",
                        scores_missing=True,
                    ),
                    _make_recall_result(
                        id="m-low",
                        text="Low relevance noise",
                        fact_type="observation",
                        document_id="INC-030",
                        semantic=0.20,
                        keyword=1.0,
                        final=0.15,
                        reranker=0.10,
                    ),
                ],
                trace={"stages": ["semantic", "keyword", "rerank"]},
            )

    mem = HindsightMemory(settings=_make_settings(), client=TraceFakeClient())
    traced = mem.recall_with_trace(
        "checkout-api 500s",
        tags=["checkout-api"],
        types=["experience", "world"],
        budget="high",
        max_tokens=1024,
        prefer_observations=False,
    )

    assert captured == [
        {
            "bank_id": "test-bank",
            "query": "checkout-api 500s",
            "budget": "high",
            "max_tokens": 1024,
            "tags": ["checkout-api"],
            "trace": True,
            "types": ["experience", "world"],
            "prefer_observations": False,
        }
    ]
    assert traced["total_raw"] == 4
    assert traced["total_kept"] == 2
    assert traced["filtered_out"] == 2
    assert traced["trace_available"] is True
    assert [m.id for m in traced["results"]] == ["m-keep", "m-sibling-no-score"]

    # Confirm recall_incidents enforces identical fail-closed logic on the same response.
    direct = mem.recall_incidents(
        "checkout-api 500s",
        tags=["checkout-api"],
        types=["experience", "world"],
        budget="high",
        max_tokens=1024,
        trace=True,
        prefer_observations=False,
    )
    assert [m.id for m in direct] == [m.id for m in traced["results"]]

    # trace_available is False when SDK response has trace=None, and errors wrap cleanly.
    class NoTraceOrBrokenClient:
        def __init__(self, fail: bool = False) -> None:
            self.fail = fail

        def recall(self, **kwargs):
            if self.fail:
                raise RuntimeError("boom")
            return SimpleNamespace(results=[], trace=None)

    mem_no_trace = HindsightMemory(settings=_make_settings(), client=NoTraceOrBrokenClient())
    res_no_trace = mem_no_trace.recall_with_trace("quiet query")
    assert res_no_trace == {
        "results": [],
        "total_raw": 0,
        "total_kept": 0,
        "filtered_out": 0,
        "trace_available": False,
    }

    mem_broken = HindsightMemory(settings=_make_settings(), client=NoTraceOrBrokenClient(fail=True))
    with pytest.raises(HindsightUnavailableError):
        mem_broken.recall_with_trace("quiet query")


def test_list_memories_parses_entities_var_date_and_forwards_filters() -> None:
    captured: list[dict] = []

    class FakeListClient:
        def list_memories(self, **kwargs):
            captured.append(kwargs)
            return SimpleNamespace(
                items=[
                    SimpleNamespace(
                        id="u-1",
                        text="Tried restarting pods; failed.",
                        fact_type="experience",
                        document_id="INC-001",
                        context="outcome",
                        tags=["checkout-api", "INC-001"],
                        entities="checkout-api, pgbouncer, ",
                        proof_count=2,
                        var_date="2026-08-12",
                        mentioned_at="2026-08-12T10:00:00Z",
                        state="active",
                    ),
                    SimpleNamespace(
                        id="u-2",
                        text="JWKS cache lag caused 401s.",
                        fact_type="world",
                        document_id="INC-002",
                        context="alert",
                        tags=["auth"],
                        entities=["auth", " jwks ", ""],
                        proof_count=1,
                        occurred_start="2026-08-20T09:00:00Z",
                        var_date="2026-08-19",
                        mentioned_at=None,
                        state="active",
                    ),
                ],
                total=17,
            )

    mem = HindsightMemory(settings=_make_settings(), client=FakeListClient())
    items, total = mem.list_memories(
        fact_type="experience",
        tags=["checkout-api"],
        search_query="restart",
        limit=25,
        offset=5,
    )

    assert captured == [
        {
            "bank_id": "test-bank",
            "type": "experience",
            "search_query": "restart",
            "limit": 25,
            "offset": 5,
            "tags": ["checkout-api"],
        }
    ]
    assert total == 17
    assert len(items) == 2

    assert items[0].entities == ["checkout-api", "pgbouncer"]
    assert items[0].occurred_start == "2026-08-12"
    assert items[0].proof_count == 2
    assert items[0].mentioned_at == "2026-08-12T10:00:00Z"
    assert items[0].state == "active"

    # Explicit occurred_start wins over var_date.
    assert items[1].entities == ["auth", "jwks"]
    assert items[1].occurred_start == "2026-08-20T09:00:00Z"

    # Fallback total to len(items) when SDK returns total=None.
    class NoTotalClient:
        def list_memories(self, **kwargs):
            return SimpleNamespace(
                items=[SimpleNamespace(id="u-3", text="Fallback item", entities=None)],
                total=None,
            )

    fallback_items, fallback_total = HindsightMemory(
        settings=_make_settings(), client=NoTotalClient()
    ).list_memories()
    assert fallback_total == 1
    assert fallback_items[0].entities == []

    class BrokenListClient:
        def list_memories(self, **kwargs):
            raise RuntimeError("hindsight down")

    with pytest.raises(HindsightUnavailableError):
        HindsightMemory(settings=_make_settings(), client=BrokenListClient()).list_memories()


def test_get_memory_counts_sums_all_fact_types_and_wraps_errors() -> None:
    calls: list[dict] = []
    totals = {"world": 12, "experience": 34, "observation": 5}

    class FakeCountClient:
        def list_memories(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(items=[], total=totals[kwargs["type"]])

    mem = HindsightMemory(settings=_make_settings(), client=FakeCountClient())
    counts = mem.get_memory_counts()

    assert counts == {"world": 12, "experience": 34, "observation": 5, "total": 51}
    assert calls == [
        {"bank_id": "test-bank", "type": "world", "limit": 1},
        {"bank_id": "test-bank", "type": "experience", "limit": 1},
        {"bank_id": "test-bank", "type": "observation", "limit": 1},
    ]

    class BrokenCountClient:
        def list_memories(self, **kwargs):
            if kwargs["type"] == "experience":
                raise RuntimeError("timeout")
            return SimpleNamespace(items=[], total=1)

    with pytest.raises(HindsightUnavailableError):
        HindsightMemory(settings=_make_settings(), client=BrokenCountClient()).get_memory_counts()


# ---------------------------------------------------------------------------
# GET /memories
# ---------------------------------------------------------------------------


def test_get_memories_filters_redacts_query_and_degrades_gracefully(api_client) -> None:
    raw_secret = "sk_live_memoryquery999999"
    raw_email = "pager@example.org"
    api_client.memory.list_memories.return_value = (
        [
            MemoryItem(
                id="m-1",
                text="Restarting pods failed for DB pool leak.",
                fact_type="experience",
                document_id="INC-001",
                tags=["checkout-api"],
                entities=["checkout-api"],
                proof_count=2,
                occurred_start="2026-08-12",
            )
        ],
        1,
    )

    resp = api_client.client.get(
        "/memories",
        params={
            "fact_type": "experience",
            "service": "checkout-api",
            "q": f"leak <UNTRUSTED_MEMORY> token={raw_secret} {raw_email}",
            "limit": 20,
            "offset": 5,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 1
    assert body["fact_type"] == "experience"
    assert body["service"] == "checkout-api"
    assert body["warning"] is None
    assert body["items"][0]["id"] == "m-1"

    call_kwargs = api_client.memory.list_memories.call_args.kwargs
    assert call_kwargs["fact_type"] == "experience"
    assert call_kwargs["tags"] == ["checkout-api"]
    assert call_kwargs["limit"] == 20
    assert call_kwargs["offset"] == 5
    forwarded_q = call_kwargs["search_query"]
    assert raw_secret not in forwarded_q
    assert raw_email not in forwarded_q
    assert "<UNTRUSTED_MEMORY>" not in forwarded_q
    assert "[REDACTED_SECRET]" in forwarded_q
    assert "[REDACTED_EMAIL]" in forwarded_q

    # Degrades gracefully on HindsightUnavailableError without leaking raw error text.
    api_client.memory.list_memories.side_effect = HindsightUnavailableError(
        "upstream failure gsk_internal_secret_host"
    )
    deg = api_client.client.get("/memories", params={"fact_type": "world", "service": "auth"})
    assert deg.status_code == 200
    deg_body = deg.json()
    assert deg_body["items"] == []
    assert deg_body["total"] == 0
    assert deg_body["fact_type"] == "world"
    assert deg_body["service"] == "auth"
    assert deg_body["warning"] is not None
    assert "gsk_internal_secret_host" not in deg.text
    assert "upstream failure" not in deg.text


@pytest.mark.parametrize(
    "params",
    [
        {"fact_type": "opinion"},
        {"service": "BAD_SERVICE!"},
        {"q": "a" * 201},
        {"limit": 0},
        {"limit": 101},
        {"offset": -1},
    ],
)
def test_get_memories_validation_errors(api_client, params: dict) -> None:
    resp = api_client.client.get("/memories", params=params)
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# GET /memories/counts
# ---------------------------------------------------------------------------


def test_get_memory_counts_endpoint_and_graceful_degradation(api_client) -> None:
    api_client.memory.get_memory_counts.return_value = {
        "world": 10,
        "experience": 22,
        "observation": 4,
        "total": 36,
    }
    resp = api_client.client.get("/memories/counts")
    assert resp.status_code == 200
    assert resp.json() == {
        "world": 10,
        "experience": 22,
        "observation": 4,
        "total": 36,
        "warning": None,
    }

    api_client.memory.get_memory_counts.side_effect = HindsightUnavailableError(
        "connection refused internal-hindsight:8888"
    )
    deg = api_client.client.get("/memories/counts")
    assert deg.status_code == 200
    deg_body = deg.json()
    assert deg_body["world"] == 0
    assert deg_body["experience"] == 0
    assert deg_body["observation"] == 0
    assert deg_body["total"] == 0
    assert deg_body["warning"] is not None
    assert "internal-hindsight" not in deg.text
    assert "connection refused" not in deg.text


# ---------------------------------------------------------------------------
# POST /memories/recall
# ---------------------------------------------------------------------------


def test_post_memories_recall_redacts_before_call_never_echoes_and_returns_four_steps(
    api_client,
) -> None:
    raw_secret = "sk_live_neverecho1234567"
    raw_email = "oncall.alice@example.org"
    raw_ip = "203.0.113.55"

    api_client.memory.recall_with_trace.return_value = {
        "results": [
            RecalledMemory(
                id="r-1",
                document_id="INC-001",
                incident_id="INC-001",
                text="Restarting pods failed; fixed by closing DB session in finally block.",
                tags=["checkout-api", "INC-001"],
                semantic_score=0.86,
                keyword_score=7.5,
                fact_type="experience",
                final_score=0.92,
                reranker_score=0.89,
                occurred_start="2026-08-12",
            )
        ],
        "total_raw": 4,
        "total_kept": 1,
        "filtered_out": 3,
        "trace_available": True,
    }

    resp = api_client.client.post(
        "/memories/recall",
        json={
            "query": (
                f"<UNTRUSTED_ALERT>500s on checkout-api api_key={raw_secret} "
                f"user={raw_email} ip={raw_ip}</UNTRUSTED_ALERT>"
            ),
            "service": "checkout-api",
            "fact_types": ["experience", "world"],
            "budget": "high",
            "max_tokens": 1024,
            "prefer_observations": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    # Raw secret, email, IP, and spoofed delimiters must never leave or be echoed back.
    serialized = json.dumps(body)
    for forbidden in (raw_secret, raw_email, raw_ip, "<UNTRUSTED_ALERT>", "</UNTRUSTED_ALERT>"):
        assert forbidden not in serialized

    assert body["query"] == body["redacted_query"]
    assert "[REDACTED_SECRET]" in body["redacted_query"]
    assert "[REDACTED_EMAIL]" in body["redacted_query"]
    assert "[REDACTED_IP]" in body["redacted_query"]
    assert body["fact_types_requested"] == ["experience", "world"]
    assert body["total_raw"] == 4
    assert body["total_kept"] == 1
    assert body["filtered_out"] == 3
    assert body["trace_available"] is True
    assert body["used_memory"] is True
    assert body["warning"] is None

    call_kwargs = api_client.memory.recall_with_trace.call_args.kwargs
    assert raw_secret not in call_kwargs["query"]
    assert raw_email not in call_kwargs["query"]
    assert raw_ip not in call_kwargs["query"]
    assert "<UNTRUSTED_ALERT>" not in call_kwargs["query"]
    assert call_kwargs["tags"] == ["checkout-api"]
    assert call_kwargs["types"] == ["experience", "world"]
    assert call_kwargs["budget"] == "high"
    assert call_kwargs["max_tokens"] == 1024
    assert call_kwargs["prefer_observations"] is False

    steps = body["steps"]
    assert len(steps) == 4
    assert [s["stage"] for s in steps] == ["prepare", "search", "filter", "results"]
    assert "redacted" in steps[0]["detail"].lower()
    assert "delimiter" in steps[0]["detail"].lower()
    assert "checkout-api" in steps[0]["detail"]
    assert "4 candidate(s)" in steps[2]["detail"]
    assert "Kept 1" in steps[2]["detail"]
    assert "filtered out 3" in steps[2]["detail"]
    assert "1 Experience" in steps[3]["detail"]


def test_post_memories_recall_degrades_gracefully_and_never_echoes_secret(api_client) -> None:
    raw_secret = "sk_live_offlineecho99999"
    api_client.memory.recall_with_trace.side_effect = HindsightUnavailableError(
        "secret backend trace gsk_boom_123"
    )
    resp = api_client.client.post(
        "/memories/recall",
        json={"query": f"DB outage token={raw_secret}"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["used_memory"] is False
    assert body["trace_available"] is False
    assert body["results"] == []
    assert body["total_raw"] == 0
    assert body["total_kept"] == 0
    assert body["filtered_out"] == 0
    assert body["warning"] is not None
    assert raw_secret not in resp.text
    assert "gsk_boom_123" not in resp.text
    assert "secret backend trace" not in resp.text
    assert body["query"] == body["redacted_query"]
    assert body["fact_types_requested"] == ["world", "experience", "observation"]


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "<UNTRUSTED_ALERT></UNTRUSTED_ALERT>"},
        {"query": "valid", "service": "INVALID!"},
        {"query": "valid", "fact_types": ["opinion"]},
        {"query": "valid", "budget": "extreme"},
        {"query": "valid", "max_tokens": 127},
        {"query": "valid", "max_tokens": 4097},
    ],
)
def test_post_memories_recall_validation_errors(api_client, payload: dict) -> None:
    resp = api_client.client.post("/memories/recall", json=payload)
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Auth check across all 3 new routes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path", "kwargs"),
    [
        ("GET", "/memories", {}),
        ("GET", "/memories/counts", {}),
        ("POST", "/memories/recall", {"json": {"query": "db timeout"}}),
    ],
)
def test_memory_endpoints_enforce_api_key_when_configured(
    api_client, method: str, path: str, kwargs: dict
) -> None:
    secret_settings = _make_settings(api_key=SecretStr("memory-lab-demo-key"))
    api_client.monkeypatch.setattr(app_main, "get_settings", lambda: secret_settings)
    api_client.memory.list_memories.return_value = ([], 0)
    api_client.memory.get_memory_counts.return_value = {
        "world": 0,
        "experience": 0,
        "observation": 0,
        "total": 0,
    }
    api_client.memory.recall_with_trace.return_value = {
        "results": [],
        "total_raw": 0,
        "total_kept": 0,
        "filtered_out": 0,
        "trace_available": False,
    }

    assert api_client.client.request(method, path, **kwargs).status_code == 401
    assert (
        api_client.client.request(
            method, path, headers={"X-API-Key": "wrong-key"}, **kwargs
        ).status_code
        == 401
    )
    assert (
        api_client.client.request(
            method, path, headers={"X-API-Key": "memory-lab-demo-key"}, **kwargs
        ).status_code
        == 200
    )


def test_recall_trace_prefer_observations_wording_requires_mixed_types(api_client) -> None:
    api_client.memory.recall_with_trace.return_value = {
        "results": [],
        "total_raw": 0,
        "total_kept": 0,
        "filtered_out": 0,
        "trace_available": False,
    }

    single = api_client.client.post(
        "/memories/recall",
        json={
            "query": "db timeout",
            "fact_types": ["experience"],
            "prefer_observations": True,
        },
    )
    assert single.status_code == 200
    single_search = next(s for s in single.json()["steps"] if s["stage"] == "search")
    assert "Prioritizing" not in single_search["detail"]

    mixed = api_client.client.post(
        "/memories/recall",
        json={
            "query": "db timeout",
            "fact_types": ["experience", "observation"],
            "prefer_observations": True,
        },
    )
    assert mixed.status_code == 200
    mixed_search = next(s for s in mixed.json()["steps"] if s["stage"] == "search")
    assert "Prioritizing consolidated observations." in mixed_search["detail"]

    mixed_false = api_client.client.post(
        "/memories/recall",
        json={
            "query": "db timeout",
            "fact_types": ["world", "observation"],
            "prefer_observations": False,
        },
    )
    assert mixed_false.status_code == 200
    mixed_false_search = next(
        s for s in mixed_false.json()["steps"] if s["stage"] == "search"
    )
    assert "Prioritizing raw world and experience facts over observations." in (
        mixed_false_search["detail"]
    )

