"""Past Incidents & Fix Track Record page."""

from __future__ import annotations

import html
from typing import Any, Callable
from urllib.parse import urlencode

import streamlit as st

from ui_theme import page_header, ratio_bar, render_card, status_pill

ApiGetFn = Callable[[str], tuple[dict[str, Any] | None, str | None]]


def render(api_get: ApiGetFn, services: list[str]) -> None:
    """Render searchable past incidents and fix track record tabs."""
    page_header(
        "Past Incidents & Fixes",
        "Search past incidents with sensitive details removed, and see which fixes have worked or failed.",
        eyebrow="History",
    )

    tab_incidents, tab_track = st.tabs(["Browse Incidents", "Fix Track Record"])

    with tab_incidents:
        f_col1, f_col2 = st.columns([2, 1])
        search_q = f_col1.text_input(
            "Search incidents",
            placeholder="Search by symptom, cause, ID, or fix...",
            key="history_search_q",
        )
        svc_filter = f_col2.selectbox(
            "Service",
            ["All", *services],
            key="history_incident_service",
        )

        params: dict[str, Any] = {"limit": 50}
        if svc_filter != "All":
            params["service"] = svc_filter
        if search_q.strip():
            params["q"] = search_q.strip()[:100]

        data, err = api_get(f"/incidents?{urlencode(params)}")
        if err:
            st.error(err)
        elif data:
            if data.get("warning"):
                st.warning(str(data["warning"]))
            incidents = data.get("incidents") or []
            total = int(data.get("total", len(incidents)))
            st.caption(f"Showing {len(incidents)} of {total} matching incident{'s' if total != 1 else ''}.")

            if not incidents:
                st.info("No past incidents match your filters.")
            else:
                for inc in incidents:
                    inc_id = str(inc.get("id", ""))
                    inc_date = str(inc.get("date", ""))
                    inc_svc = str(inc.get("service", ""))
                    symptom = str(inc.get("symptom", ""))
                    title = f"{inc_id} · {inc_svc} — {symptom}"
                    if inc_date:
                        title = f"{inc_id} ({inc_date}) · {inc_svc} — {symptom}"
                    with st.expander(title, expanded=False):
                        badge = status_pill(inc_svc or "service", tone="indigo")
                        date_badge = status_pill(inc_date, tone="slate") if inc_date else ""
                        st.markdown(
                            f'<div style="display:flex;gap:0.4rem;margin-bottom:0.5rem;">{badge}{date_badge}</div>',
                            unsafe_allow_html=True,
                        )
                        render_card("Symptom", symptom, tone="slate")
                        render_card("Likely Cause", str(inc.get("cause", "")), tone="indigo")

                        c_worked, c_failed = st.columns(2)
                        with c_worked:
                            render_card(
                                "What worked",
                                str(inc.get("successful_fix", "") or "Not recorded."),
                                tone="emerald",
                            )
                        with c_failed:
                            failed_list = inc.get("failed_fixes") or []
                            if failed_list:
                                items_html = "".join(
                                    f'<li style="margin-bottom:4px;">{html.escape(str(item), quote=True)}</li>'
                                    for item in failed_list
                                )
                                st.markdown(
                                    f"""
                                    <div class="ima-card" style="background:rgba(239,68,68,0.12);border-color:rgba(239,68,68,0.42);border-left:4px solid #ef4444;">
                                        <div style="font-weight:700;font-size:0.9rem;color:var(--text-color);margin-bottom:0.3rem;">What failed</div>
                                        <ul style="margin:0;padding-left:18px;color:var(--text-color);font-size:0.92rem;">{items_html}</ul>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                            else:
                                render_card("What failed", "None recorded.", tone="slate")

                        log_excerpt = str(inc.get("log_excerpt", "") or "")
                        if log_excerpt:
                            with st.expander("Redacted log excerpt", expanded=False):
                                st.code(log_excerpt, language="text")

    with tab_track:
        t_col1, t_col2 = st.columns(2)
        sb_svc = t_col1.selectbox(
            "Filter by service",
            ["All", *services],
            key="history_track_service",
        )
        outcome_filter = t_col2.radio(
            "Show outcomes",
            ["All", "Worked", "Failed"],
            horizontal=True,
            key="history_outcome_filter",
        )

        st.markdown("### Fix rankings")
        sb_params: dict[str, Any] = {"limit": 25}
        if sb_svc != "All":
            sb_params["service"] = sb_svc
        sb_data, sb_err = api_get(f"/scoreboard?{urlencode(sb_params)}")
        if sb_err:
            st.error(sb_err)
        elif sb_data:
            if sb_data.get("warning"):
                st.warning(str(sb_data["warning"]))
            entries = sb_data.get("entries") or []
            if not entries:
                st.info("No fix history recorded for this filter yet.")
            else:
                st.caption("Counts are grouped by similar action names.")
                for entry in entries:
                    fix_name = html.escape(str(entry.get("fix", "")), quote=True)
                    bar = ratio_bar(int(entry.get("worked", 0)), int(entry.get("failed", 0)))
                    st.markdown(
                        f"""
                        <div class="ima-card" style="padding:0.75rem 1rem;">
                            <div style="font-weight:600;font-size:0.95rem;color:var(--text-color);margin-bottom:0.2rem;">{fix_name}</div>
                            {bar}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        st.markdown("### Recent recorded outcomes")
        out_params: dict[str, Any] = {"limit": 50, "offset": 0}
        if sb_svc != "All":
            out_params["service"] = sb_svc
        if outcome_filter == "Worked":
            out_params["worked"] = "true"
        elif outcome_filter == "Failed":
            out_params["worked"] = "false"

        out_data, out_err = api_get(f"/outcomes?{urlencode(out_params)}")
        if out_err:
            st.error(out_err)
        elif out_data:
            if out_data.get("warning"):
                st.warning(str(out_data["warning"]))
            outcomes = out_data.get("outcomes") or []
            total_out = int(out_data.get("total", len(outcomes)))
            st.caption(f"Showing {len(outcomes)} of {total_out} recorded outcome{'s' if total_out != 1 else ''}.")
            if not outcomes:
                st.info("No recorded outcomes match your filters.")
            else:
                for row in outcomes:
                    worked = bool(row.get("worked"))
                    synced = bool(row.get("synced", True))
                    result_pill = status_pill("Worked" if worked else "Failed", tone="emerald" if worked else "crimson")
                    sync_pill = status_pill("Synced" if synced else "Waiting to sync", tone="slate" if synced else "amber")
                    svc_pill = status_pill(str(row.get("service", "")), tone="indigo")
                    fix_label = html.escape(str(row.get("fix_label", "")), quote=True)
                    notes = str(row.get("notes", "") or "").strip()
                    notes_html = (
                        f'<div class="ima-card-hint">{html.escape(notes, quote=True)}</div>'
                        if notes
                        else ""
                    )
                    created = html.escape(str(row.get("created_at", "")), quote=True)
                    inc_id = html.escape(str(row.get("incident_id", "")), quote=True)
                    st.markdown(
                        f"""
                        <div class="ima-card" style="padding:0.78rem 1rem;">
                            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;">
                                <span style="font-weight:600;color:var(--text-color);">{fix_label}</span>
                                <div style="display:flex;gap:0.35rem;flex-wrap:wrap;">{result_pill}{svc_pill}{sync_pill}</div>
                            </div>
                            {notes_html}
                            <div class="ima-card-hint" style="margin-top:0.3rem;">Reference: {inc_id} · {created}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
