"""Phase 5 tests: Streamlit UI module structure, sample alerts, and API helpers."""

from __future__ import annotations

import httpx

import ui


def test_ui_has_three_sample_alerts_and_five_services() -> None:
    assert len(ui.SAMPLE_ALERTS) == 3
    assert ui.SERVICES == ["checkout-api", "search", "auth", "worker", "billing"]


def test_api_helpers_handle_unreachable_backend(monkeypatch) -> None:
    class BrokenClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            pass

        def get(self, url: str):
            raise httpx.ConnectError("connection refused")

        def post(self, url: str, json: dict):
            raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(ui.httpx, "Client", BrokenClient)

    data, err = ui.api_get("/health", base_url="http://127.0.0.1:9999")
    assert data is None
    assert err is not None and "unreachable" in err.lower()

    data2, err2 = ui.api_post("/diagnose", {"alert": "test"}, base_url="http://127.0.0.1:9999")
    assert data2 is None
    assert err2 is not None and "unreachable" in err2.lower()
