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


def test_ui_outcome_submit_and_rediagnose_updates_diagnosis(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    post_calls: list[tuple[str, dict]] = []

    def fake_api_get(path: str, base_url: str = ui.API_URL):
        if path == "/health":
            return {
                "hindsight_ok": True,
                "bank_id": "test-bank",
                "hindsight_version": "1.3.0",
            }, None
        return None, f"unexpected GET {path}"

    def fake_api_post(path: str, payload: dict, base_url: str = ui.API_URL):
        post_calls.append((path, payload))
        if path == "/feedback":
            return {
                "status": "recorded",
                "retained": True,
                "document_id": "FB-deadbeef1234",
                "warning": None,
            }, None
        if path == "/diagnose":
            return {
                "likely_cause": "Updated memory: DB pool leak in checkout-api retry handler.",
                "steps": [
                    {"step": "Inspect pg_stat_activity idle_in_transaction", "risk": "read-only"},
                    {"step": "Deploy connection context manager fix", "risk": "medium"},
                ],
                "avoid": [
                    {
                        "action": "Restarted pgbouncer and flushed DNS cache",
                        "reason": "Recorded as failed in FB-deadbeef1234",
                    }
                ],
                "evidence": ["INC-001", "FB-deadbeef1234"],
                "confidence": "high",
                "scoreboard": [
                    {"fix": "Restarted pgbouncer and flushed DNS cache", "worked": 0, "failed": 1},
                    {"fix": "Close DB session in finally block", "worked": 3, "failed": 0},
                ],
                "recalled_memories": [
                    {
                        "id": "m-fb",
                        "document_id": "FB-deadbeef1234",
                        "incident_id": "FB-deadbeef1234",
                        "text": "Failed fix (DO NOT TRY / AVOID): Restarted pgbouncer and flushed DNS cache",
                        "semantic_score": 0.91,
                    }
                ],
                "used_memory": True,
                "warning": None,
            }, None
        return None, f"unexpected POST {path}"

    monkeypatch.setattr(ui, "api_get", fake_api_get)
    monkeypatch.setattr(ui, "api_post", fake_api_post)

    def _run_app() -> None:
        import ui as app_ui

        app_ui.main()

    at = AppTest.from_function(_run_app, default_timeout=15)
    at.run()
    assert not at.exception

    # Fill and submit the outcome form
    action_input = next(t for t in at.text_input if t.label == "Action taken")
    action_input.set_value("Restarted pgbouncer and flushed DNS cache")
    cause_input = next(t for t in at.text_input if t.label == "Real root cause")
    cause_input.set_value("DB connection pool leak in retry handler")
    outcome_radio = next(r for r in at.radio if r.label == "Outcome")
    outcome_radio.set_value("Failed")
    notes_area = next(a for a in at.text_area if a.label == "Notes")
    notes_area.set_value("500s persisted after pgbouncer restart")

    submit_btn = next(b for b in at.button if b.label == "Save Outcome to Hindsight & Ledger")
    submit_btn.click().run()
    assert not at.exception

    assert any(path == "/feedback" for path, _ in post_calls)
    assert any("FB-deadbeef1234" in s.value for s in at.success)

    rediag_btn = next(
        b for b in at.button if b.label == "Re-diagnose with updated memory"
    )
    rediag_btn.click().run()
    assert not at.exception

    diagnose_calls = [payload for path, payload in post_calls if path == "/diagnose"]
    assert len(diagnose_calls) == 1
    assert diagnose_calls[0]["use_memory"] is True
    assert diagnose_calls[0]["alert"] == ui.SAMPLE_ALERTS["Sample 1: checkout-api DB timeouts"][1]

    # Verify updated recommendation, red Do Not Try box, and SQLite scoreboard are rendered
    markdown_blob = "\n".join(m.value for m in at.markdown)
    assert "Updated memory: DB pool leak in checkout-api retry handler." in markdown_blob
    assert "DO NOT TRY (Failed Previously)" in markdown_blob
    assert "Restarted pgbouncer and flushed DNS cache" in markdown_blob
    assert len(at.dataframe) >= 1
    sb_df = at.dataframe[0].value
    assert "Restarted pgbouncer and flushed DNS cache" in sb_df["fix"].tolist()

