"""Home overview page for the Incident Memory Agent."""

from __future__ import annotations

import html
from typing import Any, Callable

import streamlit as st

from ui_theme import metric_card, page_header, ratio_bar, render_status_card

ApiGetFn = Callable[[str], tuple[dict[str, Any] | None, str | None]]


def _go_to(page: str) -> None:
    st.session_state["pending_nav_page"] = page
    st.rerun()


def render(api_get: ApiGetFn) -> None:
    """Render the calm Home overview dashboard."""
    page_header(
        "Welcome to Incident Memory Agent",
        "Paste an alert, skip fixes that failed before, and teach the app what worked.",
        eyebrow="Overview",
    )

    # 3-step how-it-works strip
    step_cols = st.columns(3)
    steps = [
        ("1", "Check an alert", "Paste any error or log excerpt to see likely causes and risky actions to avoid."),
        ("2", "Learn from history", "Compare advice with and without past incidents before taking action."),
        ("3", "Save what happened", "Record whether a fix worked or failed so the next alert gets smarter."),
    ]
    for col, (num, title, desc) in zip(step_cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="ima-card" style="height:100%;">
                    <div style="display:flex;align-items:center;gap:0.55rem;margin-bottom:0.35rem;">
                        <span class="ima-step-num" style="margin-top:0;">{html.escape(num, quote=True)}</span>
                        <span style="font-weight:700;font-size:0.98rem;color:var(--text-color);">{html.escape(title, quote=True)}</span>
                    </div>
                    <div class="ima-card-hint" style="margin-top:0;">{html.escape(desc, quote=True)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Fetch live overview, falling back to /health if /overview fails
    overview, overview_err = api_get("/overview")
    fallback_health: dict[str, Any] | None = None
    if overview_err:
        fallback_health, _ = api_get("/health")

    if overview_err and fallback_health is None:
        st.error(
            f"Could not reach the backend service. Make sure the API is running, or check Status & Settings. ({overview_err})"
        )
    elif overview_err and fallback_health is not None:
        st.warning("Live summary metrics are temporarily unavailable. Showing connection status instead.")
    elif overview and overview.get("warning"):
        st.warning(str(overview["warning"]))

    src = overview or fallback_health or {}
    has_status = overview is not None or fallback_health is not None

    mem_ok = bool(src.get("hindsight_ok"))
    llm_ok = bool(src.get("llm_configured"))
    ledger_ok = bool(overview.get("ledger_ok")) if overview is not None else False

    st.markdown("### System at a glance")
    st_cols = st.columns(3)
    with st_cols[0]:
        if not has_status:
            render_status_card("Memory", "Offline", "Waiting for the backend to respond.", tone="slate")
        elif mem_ok:
            render_status_card("Memory", "Connected", "Past incidents are ready to search.", tone="emerald")
        else:
            render_status_card("Memory", "Unavailable", "Advice will still work without past memory.", tone="amber")
    with st_cols[1]:
        if not has_status:
            render_status_card("AI Advisor", "Offline", "Waiting for the backend to respond.", tone="slate")
        elif llm_ok:
            render_status_card("AI Advisor", "Ready", "Configured to analyze new alerts and drafts.", tone="emerald")
        else:
            render_status_card("AI Advisor", "Needs key", "Add an LLM API key on the server to analyze alerts.", tone="amber")
    with st_cols[2]:
        if overview is None:
            render_status_card("History DB", "Unavailable", "Fix counts could not be loaded right now.", tone="amber" if has_status else "slate")
        elif ledger_ok:
            render_status_card("History DB", "Connected", "Tracking worked and failed fixes locally.", tone="emerald")
        else:
            render_status_card("History DB", "Unavailable", "Fix counts are temporarily omitted.", tone="amber")

    st.markdown("### Memory snapshot")
    incidents_count = int(overview.get("incidents_count", 0)) if overview else 0
    total_outcomes = int(overview.get("total_outcomes", 0)) if overview else 0
    failed_count = int(overview.get("failed_count", 0)) if overview else 0
    services = (overview.get("services") or []) if overview else []
    services_count = len(services)

    m_cols = st.columns(4)
    with m_cols[0]:
        metric_card("Past incidents", incidents_count if overview else "—", "Reference cases loaded", tone="indigo")
    with m_cols[1]:
        metric_card("Fixes recorded", total_outcomes if overview else "—", "Outcomes tracked so far", tone="emerald")
    with m_cols[2]:
        metric_card("Failed attempts flagged", failed_count if overview else "—", "Marked to avoid repeating", tone="crimson")
    with m_cols[3]:
        metric_card("Services covered", services_count if overview else "—", "With recorded history", tone="slate")

    if services:
        st.markdown("### Success rate by service")
        for svc in services:
            name = html.escape(str(svc.get("service", "")), quote=True)
            worked = int(svc.get("worked", 0))
            failed = int(svc.get("failed", 0))
            bar = ratio_bar(worked, failed)
            st.markdown(
                f"""
                <div class="ima-card" style="padding:0.75rem 1rem;">
                    <div style="font-weight:600;font-size:0.94rem;color:var(--text-color);margin-bottom:0.2rem;">{name}</div>
                    {bar}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Quick actions")
    q_cols = st.columns(5)
    if q_cols[0].button("Check an Alert", type="primary", use_container_width=True):
        _go_to("Check an Alert")
    if q_cols[1].button("Browse Past Incidents", use_container_width=True):
        _go_to("Past Incidents")
    if q_cols[2].button("Open Memory Lab", use_container_width=True):
        _go_to("Memory Lab")
    if q_cols[3].button("View Service Insights", use_container_width=True):
        _go_to("Service Insights")
    if q_cols[4].button("Draft a Post-Mortem", use_container_width=True):
        _go_to("Post-Mortem")
