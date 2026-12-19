"""Standalone Post-Mortem builder page with Markdown export."""

from __future__ import annotations

import re
from typing import Any, Callable

import streamlit as st

from ui_theme import format_postmortem_markdown, page_header, render_card, status_pill

ApiPostFn = Callable[[str, dict[str, Any]], tuple[dict[str, Any] | None, str | None]]


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return cleaned[:48] or "incident-postmortem"


def render(
    api_post: ApiPostFn,
    sample_alerts: dict[str, tuple[str, str]],
) -> None:
    """Render the standalone blameless post-mortem drafting page."""
    page_header(
        "Post-Mortem Builder",
        "Turn an alert and the steps you took into a clean, blameless report you can download.",
        eyebrow="Share & learn",
    )

    if "pm_pending_alert" in st.session_state:
        st.session_state["pm_alert_input"] = st.session_state.pop("pm_pending_alert")
    if "pm_alert_input" not in st.session_state:
        st.session_state["pm_alert_input"] = st.session_state.get("alert_input", "")

    st.caption("Quick-fill from your active alert or a sample:")
    fill_cols = st.columns(1 + len(sample_alerts))
    if fill_cols[0].button("Use active alert", use_container_width=True):
        st.session_state["pm_pending_alert"] = st.session_state.get("alert_input", "")
        st.rerun()
    for col, (label, (_, text)) in zip(fill_cols[1:], sample_alerts.items()):
        if col.button(label, key=f"pm_{label}", use_container_width=True):
            st.session_state["pm_pending_alert"] = text
            st.rerun()

    pm_alert = st.text_area(
        "Alert or incident summary",
        key="pm_alert_input",
        height=115,
        placeholder="Paste the alert or describe what happened...",
    )
    pm_actions = st.text_area(
        "Actions taken (one per line)",
        key="pm_actions_input",
        height=105,
        placeholder="Checked active database connections\nSkipped pod restart\nDeployed session cleanup patch",
    )

    if st.button("Draft Post-Mortem", type="primary"):
        if not pm_alert.strip():
            st.warning("Please enter an alert or incident summary before drafting.")
        else:
            actions_list = [line.strip() for line in pm_actions.splitlines() if line.strip()]
            with st.spinner("Drafting blameless post-mortem..."):
                pm_res, pm_err = api_post(
                    "/postmortem",
                    {"alert": pm_alert, "actions": actions_list},
                )
            if pm_err:
                st.error(pm_err)
            elif pm_res:
                st.session_state["last_postmortem"] = (pm_res, pm_alert)

    saved = st.session_state.get("last_postmortem")
    if saved:
        pm_res, source_alert = saved
        st.divider()
        if pm_res.get("warning"):
            st.warning(str(pm_res["warning"]))

        used_memory = pm_res.get("used_memory", True) is not False
        pill = (
            status_pill("Written with past memory", tone="indigo")
            if used_memory
            else status_pill("Written without past memory", tone="slate")
        )
        st.markdown(pill, unsafe_allow_html=True)

        title = str(pm_res.get("title") or "Incident Post-Mortem")
        st.subheader(title)

        render_card("Summary", str(pm_res.get("summary") or "No summary provided."), tone="indigo")
        render_card("Root Cause", str(pm_res.get("root_cause") or "Not yet determined."), tone="amber")

        c_time, c_follow = st.columns(2)
        with c_time:
            with st.container(border=True):
                st.markdown("**Timeline**")
                timeline = pm_res.get("timeline") or []
                if timeline:
                    for item in timeline:
                        st.markdown(f"- {item}")
                else:
                    st.caption("No timeline entries returned.")
        with c_follow:
            with st.container(border=True):
                st.markdown("**Follow-ups**")
                follow_ups = pm_res.get("follow_ups") or []
                if follow_ups:
                    for item in follow_ups:
                        st.markdown(f"- [ ] {item}")
                else:
                    st.caption("No follow-ups returned.")

        md_content = format_postmortem_markdown(pm_res, source_alert)
        st.download_button(
            "Download as Markdown (.md)",
            data=md_content,
            file_name=f"{_slugify(title)}.md",
            mime="text/markdown",
            use_container_width=False,
        )
