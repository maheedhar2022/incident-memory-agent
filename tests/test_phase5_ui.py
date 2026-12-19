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


# ---------------------------------------------------------------------------
# Helpers for 6-page AppTest coverage
# ---------------------------------------------------------------------------


def _fake_health() -> dict:
    return {
        "status": "ok",
        "hindsight_ok": True,
        "hindsight_version": "1.3.0",
        "llm_configured": True,
        "bank_id": "test-bank",
        "warning": None,
    }


def _fake_overview() -> dict:
    return {
        "hindsight_ok": True,
        "llm_configured": True,
        "ledger_ok": True,
        "incidents_count": 30,
        "total_outcomes": 45,
        "worked_count": 20,
        "failed_count": 25,
        "unsynced_count": 3,
        "distinct_incidents": 30,
        "services": [
            {"service": "checkout-api", "worked": 8, "failed": 12, "total": 20, "success_rate": 40.0},
            {"service": "auth", "worked": 6, "failed": 4, "total": 10, "success_rate": 60.0},
        ],
        "top_worked": [{"fix": "Close DB session in finally block", "worked": 6, "failed": 0, "approximate": True}],
        "top_failed": [{"fix": "Restart checkout-api pods", "worked": 0, "failed": 9, "approximate": True}],
        "recent_outcomes": [
            {
                "doc_key": "INC-001:fail:0",
                "incident_id": "INC-001",
                "service": "checkout-api",
                "fix_label": "Restart checkout-api pods",
                "worked": False,
                "notes": "Helped briefly",
                "synced": True,
                "created_at": "2026-12-18 10:00:00",
            },
            {
                "doc_key": "FB-abc123456789",
                "incident_id": "FB-abc123456789",
                "service": "auth",
                "fix_label": "Sync JWKS cache",
                "worked": True,
                "notes": "Restored JWT validation",
                "synced": False,
                "created_at": "2026-12-18 11:00:00",
            },
        ],
        "warning": None,
    }


def _fake_incidents() -> dict:
    return {
        "incidents": [
            {
                "id": "INC-001",
                "date": "2026-08-12",
                "service": "checkout-api",
                "symptom": "HTTP 500 spike and DB connection timeouts",
                "log_excerpt": "TimeoutError; client_ip=[REDACTED_IP]",
                "cause": "DB connection pool leak",
                "failed_fixes": ["Restarted checkout-api pods"],
                "successful_fix": "Closed sessions via context manager",
            }
        ],
        "total": 1,
        "warning": None,
    }


def _fake_outcomes() -> dict:
    return {
        "outcomes": [
            {
                "doc_key": "INC-001:fail:0",
                "incident_id": "INC-001",
                "service": "checkout-api",
                "fix_label": "Restarted checkout-api pods",
                "worked": False,
                "notes": "500s came back",
                "synced": True,
                "created_at": "2026-12-18 10:00:00",
            },
            {
                "doc_key": "FB-abc123456789",
                "incident_id": "FB-abc123456789",
                "service": "auth",
                "fix_label": "Synced JWKS cache",
                "worked": True,
                "notes": "Resolved 401s",
                "synced": False,
                "created_at": "2026-12-18 11:00:00",
            },
        ],
        "total": 2,
        "warning": None,
    }


def _fake_scoreboard() -> dict:
    return {
        "entries": [
            {"fix": "Close DB session in finally block", "worked": 4, "failed": 0, "approximate": True},
            {"fix": "Restarted checkout-api pods", "worked": 0, "failed": 3, "approximate": True},
        ],
        "service": None,
        "warning": None,
    }


def _make_fake_get(get_calls: list[str] | None = None):
    def _fake_get(path: str, base_url: str = ui.API_URL):
        if get_calls is not None:
            get_calls.append(path)
        if path == "/health":
            return _fake_health(), None
        if path == "/overview":
            return _fake_overview(), None
        if path.startswith("/incidents"):
            return _fake_incidents(), None
        if path.startswith("/outcomes"):
            return _fake_outcomes(), None
        if path.startswith("/scoreboard"):
            return _fake_scoreboard(), None
        if path == "/memories/counts":
            return {
                "world": 10,
                "experience": 22,
                "observation": 4,
                "total": 36,
                "warning": None,
            }, None
        if path.startswith("/memories?"):
            return {
                "items": [
                    {
                        "id": "mem-1",
                        "text": "Restarting checkout-api pods failed during DB pool leak.",
                        "fact_type": "experience",
                        "document_id": "INC-001",
                        "context": "outcome",
                        "tags": ["checkout-api", "INC-001"],
                        "entities": ["checkout-api"],
                        "proof_count": 2,
                        "occurred_start": "2026-08-12",
                        "mentioned_at": None,
                        "state": "active",
                    }
                ],
                "total": 1,
                "fact_type": "experience",
                "service": None,
                "warning": None,
            }, None
        if path.startswith("/patterns/"):
            svc = path.split("/patterns/", 1)[1]
            return {
                "service": svc,
                "summary": f"Recurring DB pool leaks detected in {svc}.",
                "used_memory": True,
                "warning": None,
            }, None
        return None, f"unexpected GET {path}"

    return _fake_get


def _make_fake_post(post_calls: list[tuple[str, dict]] | None = None):
    def _fake_post(path: str, payload: dict, base_url: str = ui.API_URL):
        if post_calls is not None:
            post_calls.append((path, payload))
        if path == "/diagnose":
            mem = bool(payload.get("use_memory", True))
            return {
                "likely_cause": "Memory-backed DB pool leak." if mem else "Generic DB timeout.",
                "steps": [
                    {"step": "Check pg_stat_activity", "risk": "read-only"},
                    {"step": "Close leaked sessions", "risk": "medium"},
                ],
                "avoid": (
                    [{"action": "Restart pods", "reason": "Failed in INC-001"}] if mem else []
                ),
                "evidence": ["INC-001"] if mem else [],
                "confidence": "high" if mem else "low",
                "scoreboard": (
                    [{"fix": "Restart pods", "worked": 0, "failed": 2, "approximate": True}]
                    if mem
                    else []
                ),
                "recalled_memories": [],
                "used_memory": mem,
                "warning": None,
            }, None
        if path == "/memories/recall":
            return {
                "query": payload.get("query", ""),
                "redacted_query": payload.get("query", ""),
                "fact_types_requested": payload.get("fact_types")
                or ["world", "experience", "observation"],
                "total_raw": 4,
                "total_kept": 1,
                "filtered_out": 3,
                "results": [
                    {
                        "id": "r-1",
                        "document_id": "INC-001",
                        "incident_id": "INC-001",
                        "text": "Restarting pods failed; closing DB sessions resolved the 500s.",
                        "context": "outcome",
                        "tags": ["checkout-api", "INC-001"],
                        "semantic_score": 0.87,
                        "keyword_score": 8.5,
                        "fact_type": "experience",
                        "final_score": 0.91,
                        "reranker_score": 0.89,
                        "occurred_start": "2026-08-12",
                    }
                ],
                "steps": [
                    {"stage": "prepare", "label": "Query prepared & scrubbed", "detail": "No secrets detected in your query."},
                    {"stage": "search", "label": "Parallel memory search", "detail": "Searched Hindsight across Experience."},
                    {"stage": "filter", "label": "Relevance noise filter", "detail": "Hindsight returned 4 candidate(s). Kept 1; filtered out 3."},
                    {"stage": "results", "label": "Ranked matches returned", "detail": "Returned 1 ranked match(es): 1 Experience."},
                ],
                "trace_available": True,
                "used_memory": True,
                "warning": None,
            }, None
        if path == "/postmortem":
            return {
                "title": "Checkout DB Pool Exhaustion",
                "summary": "Unclosed DB sessions caused 500s.",
                "timeline": ["10:00 Alert fired", "10:15 Patched retry handler"],
                "root_cause": "Missing session cleanup in retry path.",
                "follow_ups": ["Add pool exhaustion alert"],
                "used_memory": True,
                "warning": None,
            }, None
        if path == "/feedback":
            return {
                "status": "recorded",
                "retained": True,
                "document_id": "FB-111122223333",
                "warning": None,
            }, None
        return None, f"unexpected POST {path}"

    return _fake_post


def _run_ui_app() -> None:
    import ui as app_ui

    app_ui.main()


# ---------------------------------------------------------------------------
# All 6 pages: healthy & unreachable backend
# ---------------------------------------------------------------------------


def test_all_six_pages_render_cleanly_with_fake_api_and_when_offline(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(ui, "api_get", _make_fake_get())
    monkeypatch.setattr(ui, "api_post", _make_fake_post())

    for page in ui.PAGES:
        at = AppTest.from_function(_run_ui_app, default_timeout=15)
        at.session_state["nav_page"] = page
        at.run()
        assert not at.exception, f"Exception on {page} (healthy): {at.exception}"

    def _down_get(path: str, base_url: str = ui.API_URL):
        return None, "Backend unreachable (connection refused)."

    def _down_post(path: str, payload: dict, base_url: str = ui.API_URL):
        return None, "Backend unreachable (connection refused)."

    monkeypatch.setattr(ui, "api_get", _down_get)
    monkeypatch.setattr(ui, "api_post", _down_post)

    for page in ui.PAGES:
        at = AppTest.from_function(_run_ui_app, default_timeout=15)
        at.session_state["nav_page"] = page
        at.run()
        assert not at.exception, f"Exception on {page} (offline): {at.exception}"


# ---------------------------------------------------------------------------
# Home: /overview metrics, /health fallback, quick-start navigation
# ---------------------------------------------------------------------------


def test_home_renders_overview_falls_back_to_health_and_quick_navigates(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(ui, "api_get", _make_fake_get())
    monkeypatch.setattr(ui, "api_post", _make_fake_post())

    at = AppTest.from_function(_run_ui_app, default_timeout=15)
    at.session_state["nav_page"] = "Home"
    at.run()
    assert not at.exception
    md_blob = "\n".join(m.value for m in at.markdown)
    assert "30" in md_blob
    assert "45" in md_blob
    assert "25" in md_blob
    assert "checkout-api" in md_blob
    assert "Connected" in md_blob

    # Quick-start button switches nav_page
    nav_btn = next(b for b in at.button if b.label == "Browse Past Incidents")
    nav_btn.click().run()
    assert not at.exception
    assert at.session_state["nav_page"] == "Past Incidents"

    # Fallback to /health when /overview fails
    def _overview_down_get(path: str, base_url: str = ui.API_URL):
        if path == "/overview":
            return None, "API error 503: overview down"
        if path == "/health":
            return _fake_health(), None
        return None, f"unexpected GET {path}"

    monkeypatch.setattr(ui, "api_get", _overview_down_get)
    at_fb = AppTest.from_function(_run_ui_app, default_timeout=15)
    at_fb.session_state["nav_page"] = "Home"
    at_fb.run()
    assert not at_fb.exception
    assert any("temporarily unavailable" in w.value.lower() for w in at_fb.warning)
    fb_md = "\n".join(m.value for m in at_fb.markdown)
    assert "Connected" in fb_md
    assert "Ready" in fb_md
    assert "Unavailable" in fb_md


# ---------------------------------------------------------------------------
# Check an Alert: Compare OFF vs ON, no approximate column, XSS escaping
# ---------------------------------------------------------------------------


def test_triage_compare_omits_approximate_and_escapes_xss(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    post_calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(ui, "api_get", _make_fake_get())
    monkeypatch.setattr(ui, "api_post", _make_fake_post(post_calls))

    at = AppTest.from_function(_run_ui_app, default_timeout=15)
    at.run()
    assert not at.exception

    compare_btn = next(b for b in at.button if b.label == "Compare: Memory OFF vs ON")
    compare_btn.click().run()
    assert not at.exception

    diag_calls = [p for path, p in post_calls if path == "/diagnose"]
    assert [c["use_memory"] for c in diag_calls] == [False, True]

    subheaders = [s.value for s in at.subheader]
    assert "Without past memory" in subheaders
    assert "With past memory" in subheaders

    md_blob = "\n".join(m.value for m in at.markdown)
    assert "Generic DB timeout." in md_blob
    assert "Memory-backed DB pool leak." in md_blob
    assert len(at.dataframe) >= 1
    assert "approximate" not in at.dataframe[0].value.columns

    # Verify XSS escaping in likely_cause, avoid, and steps
    xss = "<script>alert(1)</script>"
    escaped = "&lt;script&gt;alert(1)&lt;/script&gt;"

    def _xss_post(path: str, payload: dict, base_url: str = ui.API_URL):
        if path == "/diagnose":
            return {
                "likely_cause": f"Cause {xss}",
                "steps": [{"step": f"Step {xss}", "risk": "read-only"}],
                "avoid": [{"action": f"Action {xss}", "reason": f"Reason {xss}"}],
                "evidence": ["INC-001"],
                "confidence": "medium",
                "scoreboard": [{"fix": "Restart pods", "worked": 0, "failed": 1, "approximate": True}],
                "recalled_memories": [],
                "used_memory": True,
                "warning": None,
            }, None
        return None, f"unexpected POST {path}"

    monkeypatch.setattr(ui, "api_post", _xss_post)
    at_xss = AppTest.from_function(_run_ui_app, default_timeout=15)
    at_xss.run()
    next(b for b in at_xss.button if b.label == "Diagnose Alert").click().run()
    assert not at_xss.exception

    xss_md = "\n".join(m.value for m in at_xss.markdown)
    assert xss not in xss_md
    assert xss_md.count(escaped) >= 4
    assert "approximate" not in at_xss.dataframe[0].value.columns


# ---------------------------------------------------------------------------
# Past Incidents: both tabs, filters, redacted log excerpt, sync pills
# ---------------------------------------------------------------------------


def test_past_incidents_both_tabs_filters_and_sync_pills(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    get_calls: list[str] = []
    monkeypatch.setattr(ui, "api_get", _make_fake_get(get_calls))
    monkeypatch.setattr(ui, "api_post", _make_fake_post())

    at = AppTest.from_function(_run_ui_app, default_timeout=15)
    at.session_state["nav_page"] = "Past Incidents"
    at.run()
    assert not at.exception

    # Browse Incidents tab
    md_blob = "\n".join(m.value for m in at.markdown)
    assert "DB connection pool leak" in md_blob
    assert "Closed sessions via context manager" in md_blob
    assert any("[REDACTED_IP]" in c.value for c in at.code)

    # Fix Track Record tab renders scoreboard and sync pills
    assert "Close DB session in finally block" in md_blob
    assert "Synced" in md_blob
    assert "Waiting to sync" in md_blob

    # Applying search/service/outcome filters forwards query params
    search_input = next(t for t in at.text_input if t.label == "Search incidents")
    search_input.set_value("timeout").run()
    assert not at.exception
    assert any(p.startswith("/incidents?") and "q=timeout" in p for p in get_calls)

    outcome_radio = next(r for r in at.radio if r.label == "Show outcomes")
    outcome_radio.set_value("Failed").run()
    assert not at.exception
    assert any(p.startswith("/outcomes?") and "worked=false" in p for p in get_calls)


# ---------------------------------------------------------------------------
# Service Insights: KPIs, chart, scoreboard, Summarize Recurring Patterns
# ---------------------------------------------------------------------------


def test_service_insights_renders_kpis_scoreboard_and_patterns(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    get_calls: list[str] = []
    monkeypatch.setattr(ui, "api_get", _make_fake_get(get_calls))
    monkeypatch.setattr(ui, "api_post", _make_fake_post())

    at = AppTest.from_function(_run_ui_app, default_timeout=15)
    at.session_state["nav_page"] = "Service Insights"
    at.run()
    assert not at.exception

    md_blob = "\n".join(m.value for m in at.markdown)
    assert "40.0%" in md_blob
    assert "Close DB session in finally block" in md_blob

    pat_btn = next(b for b in at.button if b.label == "Summarize Recurring Patterns")
    pat_btn.click().run()
    assert not at.exception
    assert any(p == "/patterns/checkout-api" for p in get_calls)
    assert "Recurring DB pool leaks detected in checkout-api." in "\n".join(m.value for m in at.markdown)


# ---------------------------------------------------------------------------
# Post-Mortem: standalone drafting, Markdown download, formatter edge cases
# ---------------------------------------------------------------------------


def test_postmortem_page_drafts_report_and_exports_markdown(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    post_calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(ui, "api_get", _make_fake_get())
    monkeypatch.setattr(ui, "api_post", _make_fake_post(post_calls))

    at = AppTest.from_function(_run_ui_app, default_timeout=15)
    at.session_state["nav_page"] = "Post-Mortem"
    at.run()
    assert not at.exception

    alert_box = next(a for a in at.text_area if a.label == "Alert or incident summary")
    alert_box.set_value("checkout-api 500 spike after deploy")
    actions_box = next(a for a in at.text_area if a.label == "Actions taken (one per line)")
    actions_box.set_value("Checked pg_stat_activity\nPatched retry handler")

    next(b for b in at.button if b.label == "Draft Post-Mortem").click().run()
    assert not at.exception

    pm_calls = [payload for path, payload in post_calls if path == "/postmortem"]
    assert len(pm_calls) == 1
    assert pm_calls[0]["actions"] == ["Checked pg_stat_activity", "Patched retry handler"]

    assert "Checkout DB Pool Exhaustion" in [s.value for s in at.subheader]
    md_blob = "\n".join(m.value for m in at.markdown)
    assert "Unclosed DB sessions caused 500s." in md_blob
    assert "Missing session cleanup in retry path." in md_blob
    assert any("Download as Markdown" in str(el.proto.label) for el in at.get("download_button"))


def test_format_postmortem_markdown_special_chars_and_defaults() -> None:
    from ui_theme import format_postmortem_markdown

    xss = "<script>alert(1)</script>"
    md = format_postmortem_markdown(
        {
            "title": f"Post-Mortem: {xss}",
            "summary": "Summary with *stars* & `code`",
            "root_cause": "Pool exhaustion #1",
            "timeline": [],
            "follow_ups": [],
            "used_memory": False,
        },
        alert_text=f"Alert line 1\n{xss}",
    )
    assert f"# Post-Mortem: {xss}" in md
    assert "_Written without past incident memory_" in md
    assert "```text\nAlert line 1\n<script>alert(1)</script>\n```" in md
    assert "- No timeline entries recorded." in md
    assert "- No follow-ups recorded." in md


# ---------------------------------------------------------------------------
# Status & Settings: health cards, technical details, session-only api_key
# ---------------------------------------------------------------------------


def test_settings_page_health_details_and_session_api_key_controls(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(ui, "api_get", _make_fake_get())
    monkeypatch.setattr(ui, "api_post", _make_fake_post())

    at = AppTest.from_function(_run_ui_app, default_timeout=15)
    at.session_state["nav_page"] = "Status & Settings"
    at.run()
    assert not at.exception

    md_blob = "\n".join(m.value for m in at.markdown)
    assert "Connected" in md_blob
    assert "test-bank" in md_blob
    assert "1.3.0" in md_blob
    assert "3" in md_blob

    url_input = next(t for t in at.text_input if t.label == "Backend API URL")
    key_input = next(t for t in at.text_input if t.label == "API Key (session only)")
    url_input.set_value("http://127.0.0.1:9001/")
    key_input.set_value("session-secret-key")
    next(b for b in at.button if b.label == "Apply settings").click().run()
    assert not at.exception
    assert at.session_state["api_url"] == "http://127.0.0.1:9001"
    assert at.session_state["api_key"] == "session-secret-key"
    assert any("updated" in s.value.lower() for s in at.success)

    next(b for b in at.button if b.label == "Clear API key").click().run()
    assert not at.exception
    assert at.session_state["api_key"] == ""
    assert any("cleared" in s.value.lower() for s in at.success)


def test_api_helpers_forward_session_api_key_without_leaking(monkeypatch, caplog) -> None:
    captured: list[tuple[str, str, dict | None]] = []

    class FakeResponse:
        def __init__(self, status_code: int = 200, payload: dict | None = None, text: str = "ok") -> None:
            self.status_code = status_code
            self._payload = payload or {"ok": True}
            self.text = text

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                req = httpx.Request("GET", "http://127.0.0.1:9002/overview")
                resp = httpx.Response(self.status_code, text=self.text, request=req)
                raise httpx.HTTPStatusError("error", request=req, response=resp)

        def json(self) -> dict:
            return self._payload

    class RecordingClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            pass

        def get(self, url: str, headers: dict | None = None):
            captured.append(("GET", url, headers))
            return FakeResponse(payload={"ok": True})

        def post(self, url: str, json: dict, headers: dict | None = None):
            captured.append(("POST", url, headers))
            return FakeResponse(payload={"ok": True})

    secret_key = "sk-session-only-secret-42"
    fake_state = {"api_url": "http://127.0.0.1:9002/", "api_key": secret_key}
    monkeypatch.setattr(ui.httpx, "Client", RecordingClient)
    monkeypatch.setattr(ui.st, "session_state", fake_state)

    with caplog.at_level("DEBUG"):
        data_g, err_g = ui.api_get("/overview")
        data_p, err_p = ui.api_post("/diagnose", {"alert": "test"})

    assert err_g is None and data_g == {"ok": True}
    assert err_p is None and data_p == {"ok": True}
    assert captured == [
        ("GET", "http://127.0.0.1:9002/overview", {"X-API-Key": secret_key}),
        ("POST", "http://127.0.0.1:9002/diagnose", {"X-API-Key": secret_key}),
    ]
    assert secret_key not in caplog.text

    # When api_key is empty, no X-API-Key header is forwarded
    captured.clear()
    fake_state["api_key"] = ""
    ui.api_get("/overview")
    assert captured == [("GET", "http://127.0.0.1:9002/overview", None)]


# ---------------------------------------------------------------------------
# Memory Lab, Experience badges, Home quick-nav, and ui_theme helpers
# ---------------------------------------------------------------------------


def test_memory_lab_renders_all_three_tabs_and_offline_fallback(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(ui, "api_get", _make_fake_get())
    monkeypatch.setattr(ui, "api_post", _make_fake_post())

    at = AppTest.from_function(_run_ui_app, default_timeout=15)
    at.session_state["nav_page"] = "Memory Lab"
    at.run()
    assert not at.exception

    tab_labels = [t.label for t in at.tabs]
    assert tab_labels == ["How It Works", "Browse Experiences", "Try Live Recall"]

    md_blob = "\n".join(m.value for m in at.markdown)
    assert "22" in md_blob
    assert "10" in md_blob
    assert "4" in md_blob
    assert "api_key=REDACTED_DEMO" in md_blob
    assert "How Retain works" in md_blob
    assert "How Recall works" in md_blob
    assert "Backed by 2 sources" in md_blob

    # Backend unreachable -> em-dash counts + warning banners
    def _down_get(path: str, base_url: str = ui.API_URL):
        return None, "Backend unreachable (connection refused)."

    def _down_post(path: str, payload: dict, base_url: str = ui.API_URL):
        return None, "Backend unreachable (connection refused)."

    monkeypatch.setattr(ui, "api_get", _down_get)
    monkeypatch.setattr(ui, "api_post", _down_post)

    at_down = AppTest.from_function(_run_ui_app, default_timeout=15)
    at_down.session_state["nav_page"] = "Memory Lab"
    at_down.run()
    assert not at_down.exception
    down_md = "\n".join(m.value for m in at_down.markdown)
    assert down_md.count("\u2014") >= 3
    assert any("unavailable" in w.value.lower() for w in at_down.warning)

    # Hindsight unavailable (200 with warning) -> em-dash counts + warning banners
    def _hs_down_get(path: str, base_url: str = ui.API_URL):
        if path == "/health":
            return {"hindsight_ok": False, "bank_id": "test-bank"}, None
        if path == "/memories/counts":
            return {
                "world": 0,
                "experience": 0,
                "observation": 0,
                "total": 0,
                "warning": "Hindsight unavailable. Could not load memory counts right now.",
            }, None
        if path.startswith("/memories?"):
            return {
                "items": [],
                "total": 0,
                "warning": "Hindsight unavailable. Could not load memories right now.",
            }, None
        return None, f"unexpected GET {path}"

    monkeypatch.setattr(ui, "api_get", _hs_down_get)
    at_hs = AppTest.from_function(_run_ui_app, default_timeout=15)
    at_hs.session_state["nav_page"] = "Memory Lab"
    at_hs.run()
    assert not at_hs.exception
    hs_md = "\n".join(m.value for m in at_hs.markdown)
    assert hs_md.count("\u2014") >= 3
    assert any("hindsight unavailable" in w.value.lower() for w in at_hs.warning)


def test_memory_lab_browse_defaults_to_experience_and_escapes_xss(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    xss = "<script>alert('browse')</script>"
    escaped = "&lt;script&gt;alert(&#x27;browse&#x27;)&lt;/script&gt;"
    get_calls: list[str] = []

    def _xss_get(path: str, base_url: str = ui.API_URL):
        get_calls.append(path)
        if path == "/health":
            return _fake_health(), None
        if path == "/memories/counts":
            return {"world": 1, "experience": 1, "observation": 0, "total": 2, "warning": None}, None
        if path.startswith("/memories?"):
            return {
                "items": [
                    {
                        "id": "m-xss",
                        "text": f"Bad fix {xss}",
                        "fact_type": "experience",
                        "document_id": "INC-007",
                        "context": f"ctx {xss}",
                        "tags": ["checkout-api"],
                        "entities": [],
                        "proof_count": 1,
                        "occurred_start": "2026-10-01",
                    }
                ],
                "total": 1,
                "fact_type": "experience",
                "service": None,
                "warning": None,
            }, None
        return None, f"unexpected GET {path}"

    monkeypatch.setattr(ui, "api_get", _xss_get)
    monkeypatch.setattr(ui, "api_post", _make_fake_post())

    at = AppTest.from_function(_run_ui_app, default_timeout=15)
    at.session_state["nav_page"] = "Memory Lab"
    at.run()
    assert not at.exception

    mem_calls = [p for p in get_calls if p.startswith("/memories?")]
    assert len(mem_calls) == 1
    assert "fact_type=experience" in mem_calls[0]

    md_blob = "\n".join(m.value for m in at.markdown)
    assert xss not in md_blob
    assert escaped in md_blob
    assert "Backed by 1 source" in md_blob


def test_memory_lab_live_recall_posts_fact_types_renders_trace_and_escapes_xss(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    xss_step = "<img src=x onerror=alert(1)>"
    escaped_step = "&lt;img src=x onerror=alert(1)&gt;"
    xss_res = "<script>alert('res')</script>"
    escaped_res = "&lt;script&gt;alert(&#x27;res&#x27;)&lt;/script&gt;"
    post_calls: list[tuple[str, dict]] = []

    def _recall_xss_post(path: str, payload: dict, base_url: str = ui.API_URL):
        post_calls.append((path, payload))
        if path == "/memories/recall":
            return {
                "query": payload["query"],
                "redacted_query": payload["query"],
                "fact_types_requested": payload.get("fact_types") or ["experience"],
                "total_raw": 5,
                "total_kept": 1,
                "filtered_out": 4,
                "results": [
                    {
                        "id": "r-xss",
                        "document_id": "INC-042",
                        "incident_id": "INC-042",
                        "text": f"Match {xss_res}",
                        "semantic_score": 0.88,
                        "keyword_score": 10.0,
                        "fact_type": "experience",
                        "final_score": 0.93,
                        "occurred_start": "2026-11-01",
                    }
                ],
                "steps": [
                    {"stage": "prepare", "label": "Query prepared", "detail": f"Detail {xss_step}"},
                    {"stage": "search", "label": "Parallel search", "detail": "Searched Experience."},
                    {"stage": "filter", "label": "Noise filter", "detail": "Kept 1 of 5."},
                    {"stage": "results", "label": "Ranked matches", "detail": "Returned 1 Experience."},
                ],
                "trace_available": True,
                "used_memory": True,
                "warning": None,
            }, None
        return None, f"unexpected POST {path}"

    monkeypatch.setattr(ui, "api_get", _make_fake_get())
    monkeypatch.setattr(ui, "api_post", _recall_xss_post)

    at = AppTest.from_function(_run_ui_app, default_timeout=15)
    at.session_state["nav_page"] = "Memory Lab"
    at.run()
    assert not at.exception

    next(b for b in at.button if b.label == "Run Recall").click().run()
    assert not at.exception

    recall_calls = [payload for path, payload in post_calls if path == "/memories/recall"]
    assert len(recall_calls) == 1
    assert recall_calls[0]["fact_types"] == ["experience"]

    md_blob = "\n".join(m.value for m in at.markdown)
    assert "Step-by-step recall trace" in md_blob
    assert "Query prepared" in md_blob
    assert "Meaning" in md_blob
    assert "Word match" in md_blob
    assert "Overall" in md_blob
    assert xss_step not in md_blob
    assert escaped_step in md_blob
    assert xss_res not in md_blob
    assert escaped_res in md_blob


def test_triage_renders_fact_type_badge_scores_and_retain_caption(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    def _post(path: str, payload: dict, base_url: str = ui.API_URL):
        if path == "/diagnose":
            return {
                "likely_cause": "DB pool exhaustion",
                "steps": [{"step": "Check pg_stat_activity", "risk": "read-only"}],
                "avoid": [],
                "evidence": ["INC-001"],
                "confidence": "high",
                "scoreboard": [],
                "recalled_memories": [
                    {
                        "id": "m-1",
                        "document_id": "INC-001",
                        "incident_id": "INC-001",
                        "text": "Restarting pods failed previously.",
                        "fact_type": "experience",
                        "semantic_score": 0.88,
                        "keyword_score": 7.2,
                        "final_score": 0.91,
                    },
                    {
                        "id": "m-2",
                        "document_id": "INC-002",
                        "incident_id": "INC-002",
                        "text": "Timeout errors spiked on checkout-api.",
                        "fact_type": "world",
                        "semantic_score": 0.75,
                    },
                ],
                "used_memory": True,
                "warning": None,
            }, None
        if path == "/feedback":
            return {
                "status": "recorded",
                "retained": True,
                "document_id": "FB-123456abcdef",
                "warning": None,
            }, None
        return None, f"unexpected POST {path}"

    monkeypatch.setattr(ui, "api_get", _make_fake_get())
    monkeypatch.setattr(ui, "api_post", _post)

    at = AppTest.from_function(_run_ui_app, default_timeout=15)
    at.run()
    assert not at.exception

    next(b for b in at.button if b.label == "Diagnose Alert").click().run()
    assert not at.exception

    md_blob = "\n".join(m.value for m in at.markdown)
    assert "Experience" in md_blob
    assert "World Fact" in md_blob
    assert "semantic 0.88" in md_blob
    assert "keyword 7.20" in md_blob
    assert "final 0.91" in md_blob
    assert "semantic 0.75" in md_blob

    # Save clean feedback -> displays Retain path caption
    next(t for t in at.text_input if t.label == "Action taken").set_value(
        "Closed leaked DB sessions"
    )
    next(b for b in at.button if b.label == "Save Outcome to Hindsight & Ledger").click().run()
    assert not at.exception
    captions = [c.value for c in at.caption]
    assert any(
        "Retain path: redacted locally -> saved to Hindsight as a new Experience & logged in history."
        in c
        for c in captions
    )


def test_home_open_memory_lab_button_navigates(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(ui, "api_get", _make_fake_get())
    monkeypatch.setattr(ui, "api_post", _make_fake_post())

    at = AppTest.from_function(_run_ui_app, default_timeout=15)
    at.session_state["nav_page"] = "Home"
    at.run()
    assert not at.exception

    nav_btn = next(b for b in at.button if b.label == "Open Memory Lab")
    nav_btn.click().run()
    assert not at.exception
    assert at.session_state["nav_page"] == "Memory Lab"


def test_fact_type_badge_variants_and_escaping() -> None:
    from ui_theme import fact_type_badge

    assert "Experience" in fact_type_badge("experience")
    assert "#6366f1" in fact_type_badge("  EXPERIENCE ")
    assert "World Fact" in fact_type_badge("world")
    assert "#3b82f6" in fact_type_badge("world")
    assert "Observation" in fact_type_badge("observation")
    assert "#10b981" in fact_type_badge("observation")

    for fallback in (None, "", "unknown", "<script>alert(1)</script>"):
        badge = fact_type_badge(fallback)
        assert "Memory" in badge
        assert "#64748b" in badge
        assert "<script>" not in badge


def test_score_bar_clamping_none_and_escaping() -> None:
    from ui_theme import score_bar

    none_bar = score_bar("Meaning", None)
    assert "width:0.0%;" in none_bar
    assert "\u2014" in none_bar

    bool_bar = score_bar("Meaning", True)  # type: ignore[arg-type]
    assert "width:0.0%;" in bool_bar
    assert "\u2014" in bool_bar

    neg_bar = score_bar("Meaning", -0.5, max_value=1.0)
    assert "width:0.0%;" in neg_bar
    assert "-0.50" in neg_bar

    over_bar = score_bar("Word match", 45.0, max_value=20.0, tone="blue")
    assert "width:100.0%;" in over_bar
    assert "45.00" in over_bar
    assert "#3b82f6" in over_bar

    zero_max_bar = score_bar("Meaning", 0.5, max_value=0.0)
    assert "width:0.0%;" in zero_max_bar
    assert "\u2014" in zero_max_bar

    mid_bar = score_bar("Overall", 0.75, max_value=1.0, tone="emerald")
    assert "width:75.0%;" in mid_bar
    assert "0.75" in mid_bar

    xss_bar = score_bar("<b>Label</b>", 0.5)
    assert "<b>Label</b>" not in xss_bar
    assert "&lt;b&gt;Label&lt;/b&gt;" in xss_bar

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_bar = score_bar("Meaning", bad_val, max_value=1.0)
        assert "width:0.0%;" in bad_bar
        assert "\u2014" in bad_bar

    bad_max_bar = score_bar("Meaning", 0.5, max_value=float("inf"))
    assert "width:0.0%;" in bad_max_bar
    assert "\u2014" in bad_max_bar



