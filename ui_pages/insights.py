"""Service Insights page with live KPIs, comparison chart, and pattern summaries."""

from __future__ import annotations

import html
from typing import Any, Callable
from urllib.parse import urlencode

import pandas as pd
import streamlit as st

from ui_theme import metric_card, page_header, ratio_bar

ApiGetFn = Callable[[str], tuple[dict[str, Any] | None, str | None]]


def render(api_get: ApiGetFn, services: list[str]) -> None:
    """Render per-service metrics, charts, scoreboard, and AI pattern summary."""
    page_header(
        "Service Insights",
        "Spot which fixes work reliably per service and ask memory to summarize recurring patterns.",
        eyebrow="Trends & patterns",
    )

    selected_svc = st.selectbox("Select service", services, key="insights_service")

    overview, ov_err = api_get("/overview")
    if ov_err:
        st.error(ov_err)
    elif overview and overview.get("warning"):
        st.warning(str(overview["warning"]))

    svc_stats = (overview.get("services") or []) if overview else []
    selected_stat = next((s for s in svc_stats if s.get("service") == selected_svc), None)

    worked = int(selected_stat.get("worked", 0)) if selected_stat else 0
    failed = int(selected_stat.get("failed", 0)) if selected_stat else 0
    total = int(selected_stat.get("total", 0)) if selected_stat else 0
    rate = f"{float(selected_stat.get('success_rate', 0.0)):.1f}%" if selected_stat else "—"

    k_cols = st.columns(4)
    with k_cols[0]:
        metric_card("Worked", worked if overview else "—", f"For {selected_svc}", tone="emerald")
    with k_cols[1]:
        metric_card("Failed", failed if overview else "—", f"For {selected_svc}", tone="crimson")
    with k_cols[2]:
        metric_card("Total checks", total if overview else "—", "Recorded outcomes", tone="indigo")
    with k_cols[3]:
        metric_card("Success rate", rate, "Worked out of total", tone="slate")

    if svc_stats:
        st.markdown("### Worked vs failed across all services")
        chart_df = pd.DataFrame(
            [
                {
                    "Service": str(row.get("service", "")),
                    "Worked": int(row.get("worked", 0)),
                    "Failed": int(row.get("failed", 0)),
                }
                for row in svc_stats
            ]
        ).set_index("Service")
        st.bar_chart(chart_df, color=["#10b981", "#ef4444"])

    st.markdown(f"### Top fixes for `{selected_svc}`")
    sb_data, sb_err = api_get(f"/scoreboard?{urlencode({'service': selected_svc, 'limit': 10})}")
    if sb_err:
        st.error(sb_err)
    elif sb_data:
        if sb_data.get("warning"):
            st.warning(str(sb_data["warning"]))
        entries = sb_data.get("entries") or []
        if not entries:
            st.info(f"No fix history recorded yet for {selected_svc}.")
        else:
            st.caption("Counts are grouped by similar action names.")
            for entry in entries:
                fix_name = html.escape(str(entry.get("fix", "")), quote=True)
                bar = ratio_bar(int(entry.get("worked", 0)), int(entry.get("failed", 0)))
                st.markdown(
                    f"""
                    <div class="ima-card" style="padding:0.72rem 1rem;">
                        <div style="font-weight:600;color:var(--text-color);margin-bottom:0.2rem;">{fix_name}</div>
                        {bar}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.divider()
    st.markdown("### Recurring patterns summary")
    st.caption("Ask memory to summarize repeat root causes and lessons learned for this service.")
    if st.button("Summarize Recurring Patterns", type="primary"):
        with st.spinner(f"Reviewing history for {selected_svc}..."):
            pat_res, pat_err = api_get(f"/patterns/{selected_svc}")
        if pat_err:
            st.error(pat_err)
        elif pat_res:
            st.session_state["last_patterns"] = (selected_svc, pat_res)

    last_pat = st.session_state.get("last_patterns")
    if last_pat and last_pat[0] == selected_svc:
        pat_res = last_pat[1]
        if pat_res.get("warning"):
            st.warning(str(pat_res["warning"]))
        summary_text = str(pat_res.get("summary", "") or "").strip()
        if summary_text:
            with st.container(border=True):
                st.markdown(summary_text)
        else:
            st.info("No recurring patterns summary was returned.")
