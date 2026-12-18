"""Streamlit single-screen UI for the Incident Memory Agent."""

from __future__ import annotations

import html
import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
SERVICES = ["checkout-api", "search", "auth", "worker", "billing"]

SAMPLE_ALERTS: dict[str, tuple[str, str]] = {
    "Sample 1: checkout-api DB timeouts": (
        "checkout-api",
        "checkout-api 500s, DB connection timeouts",
    ),
    "Sample 2: auth 401 key rotation": (
        "auth",
        "auth service rejecting newly minted JWTs with 401 InvalidSignatureError: "
        "unknown kid=key-2026-12c right after signing key rotation",
    ),
    "Sample 3: novel disk-full alert": (
        "checkout-api",
        "CRITICAL disk-full alert on checkout-api node: /var/log volume 100% used, "
        "OSError: [Errno 28] No space left on device",
    ),
}


def api_get(path: str, base_url: str = API_URL) -> tuple[dict[str, Any] | None, str | None]:
    """Perform a GET request to the FastAPI backend."""
    try:
        with httpx.Client(timeout=45.0) as client:
            resp = client.get(f"{base_url}{path}")
            resp.raise_for_status()
            return resp.json(), None
    except httpx.HTTPStatusError as exc:
        return None, f"API error {exc.response.status_code}: {exc.response.text}"
    except Exception as exc:
        return None, f"Backend unreachable ({exc}). Start FastAPI with: uvicorn app.main:app --reload"


def api_post(
    path: str, payload: dict[str, Any], base_url: str = API_URL
) -> tuple[dict[str, Any] | None, str | None]:
    """Perform a POST request to the FastAPI backend."""
    try:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(f"{base_url}{path}", json=payload)
            resp.raise_for_status()
            return resp.json(), None
    except httpx.HTTPStatusError as exc:
        return None, f"API error {exc.response.status_code}: {exc.response.text}"
    except Exception as exc:
        return None, f"Backend unreachable ({exc}). Start FastAPI with: uvicorn app.main:app --reload"


def render_do_not_try_box(avoid_items: list[dict[str, str]]) -> None:
    """Render a prominent red 'Do not try' warning box for failed fixes."""
    if not avoid_items:
        st.info("No prior failed fixes flagged for this alert.")
        return

    rows_html = "".join(
        f"<li style='margin-bottom:6px;'><strong>{html.escape(item.get('action', ''))}</strong>"
        f" &mdash; {html.escape(item.get('reason', ''))}</li>"
        for item in avoid_items
    )
    st.markdown(
        f"""
        <div style="background-color:#3b0d0c;border:2px solid #ef4444;border-radius:8px;padding:14px 16px;color:#fee2e2;margin:8px 0;">
            <div style="font-weight:700;font-size:1.05rem;color:#fca5a5;margin-bottom:8px;">
                DO NOT TRY (Failed Previously)
            </div>
            <ul style="margin:0;padding-left:20px;">{rows_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_diagnosis(result: dict[str, Any], header: str | None = None) -> None:
    """Render cause, confidence, steps, Do Not Try box, scoreboard, and recalled memories."""
    if header:
        st.subheader(header)

    if result.get("warning"):
        st.warning(result["warning"])

    used_memory = bool(result.get("used_memory"))
    confidence = str(result.get("confidence", "low")).upper()
    evidence = result.get("evidence") or []

    badge = "Memory ON" if used_memory else "Made Without Memory"
    st.caption(f"Mode: **{badge}** | Confidence: **{confidence}** | Cited IDs: `{', '.join(evidence) if evidence else 'None'}`")

    st.markdown(f"**Likely Cause:** {result.get('likely_cause', '')}")

    # Red "Do not try" box
    render_do_not_try_box(result.get("avoid") or [])

    # Ordered steps (read-only checks first, each with a risk flag)
    st.markdown("**Suggested Next Steps (Advisory Only — Never Auto-Executed)**")
    steps = result.get("steps") or []
    if not steps:
        st.write("No steps returned.")
    else:
        for idx, item in enumerate(steps, start=1):
            risk = item.get("risk", "read-only")
            step_text = item.get("step", "")
            st.markdown(f"{idx}. `[{risk}]` {step_text}")

    # Scoreboard from SQLite ledger
    st.markdown("**Fix Scoreboard (SQLite Ledger)**")
    scoreboard = result.get("scoreboard") or []
    if scoreboard:
        st.dataframe(scoreboard, use_container_width=True, hide_index=True)
    else:
        st.caption("No ledger scoreboard rows for this query.")

    # Expandable recalled memories
    recalled = result.get("recalled_memories") or []
    with st.expander(f"Recalled Hindsight Memories ({len(recalled)})", expanded=False):
        if not recalled:
            st.write("No memories recalled.")
        else:
            for mem in recalled:
                doc_label = mem.get("incident_id") or mem.get("document_id") or mem.get("id")
                sem = mem.get("semantic_score")
                score_note = f" (semantic={sem:.2f})" if isinstance(sem, float) else ""
                st.markdown(f"- **`{doc_label}`**{score_note}: {mem.get('text', '')}")


def main() -> None:
    """Render the Streamlit single-screen Incident Memory Agent UI."""
    st.set_page_config(page_title="Incident Memory Agent", layout="wide")
    st.title("Incident Memory Agent")
    st.caption("Powered by Hindsight Cloud & Groq — remembers what failed as well as what worked.")

    # Health check banner
    health, health_err = api_get("/health")
    if health_err:
        st.error(health_err)
    elif health:
        if health.get("hindsight_ok"):
            st.success(
                f"Hindsight connected (bank: `{health.get('bank_id')}`, "
                f"version: `{health.get('hindsight_version')}`)"
            )
        else:
            st.warning(
                f"Hindsight unavailable — answers will be generated without memory. "
                f"Details: {health.get('warning')}"
            )

    if "alert_input" not in st.session_state:
        st.session_state["alert_input"] = SAMPLE_ALERTS["Sample 1: checkout-api DB timeouts"][1]
    if "selected_service" not in st.session_state:
        st.session_state["selected_service"] = "checkout-api"

    tab_triage, tab_patterns = st.tabs(["Incident Triage", "Service Patterns & Post-Mortem"])

    with tab_triage:
        st.markdown("**Quick Sample Alerts**")
        sample_cols = st.columns(len(SAMPLE_ALERTS))
        for col, (label, (svc, text)) in zip(sample_cols, SAMPLE_ALERTS.items()):
            if col.button(label, use_container_width=True):
                st.session_state["alert_input"] = text
                st.session_state["selected_service"] = svc

        alert_text = st.text_area(
            "Production Alert / Log Excerpt",
            key="alert_input",
            height=110,
            placeholder="Paste an alert or error log excerpt...",
        )

        ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.2, 1, 1.5])
        with ctrl_col1:
            use_memory = st.toggle("Use Hindsight Memory", value=True)
        with ctrl_col2:
            run_single = st.button("Diagnose Alert", type="primary", use_container_width=True)
        with ctrl_col3:
            run_compare = st.button("Compare: Memory OFF vs ON", use_container_width=True)

        if (run_single or run_compare) and not alert_text.strip():
            st.warning("Please enter an alert or log excerpt before running diagnosis.")

        if run_single and alert_text.strip():
            with st.spinner("Diagnosing alert..."):
                res, err = api_post("/diagnose", {"alert": alert_text, "use_memory": use_memory})
            if err:
                st.error(err)
            else:
                st.session_state["single_result"] = res
                st.session_state.pop("compare_results", None)

        if run_compare and alert_text.strip():
            with st.spinner("Running side-by-side comparison (Memory OFF vs Memory ON)..."):
                res_off, err_off = api_post("/diagnose", {"alert": alert_text, "use_memory": False})
                res_on, err_on = api_post("/diagnose", {"alert": alert_text, "use_memory": True})
            if err_off or err_on:
                st.error(err_off or err_on)
            else:
                st.session_state["compare_results"] = (res_off, res_on)
                st.session_state.pop("single_result", None)

        if "compare_results" in st.session_state:
            res_off, res_on = st.session_state["compare_results"]
            col_off, col_on = st.columns(2)
            with col_off:
                render_diagnosis(res_off, header="Memory OFF (Generic Baseline)")
            with col_on:
                render_diagnosis(res_on, header="Memory ON (Hindsight + Ledger)")
        elif "single_result" in st.session_state:
            render_diagnosis(st.session_state["single_result"], header="Diagnosis")

        st.divider()
        st.subheader("Record Outcome & Learn")
        latest_evidence: list[str] = []
        if "compare_results" in st.session_state:
            latest_evidence = st.session_state["compare_results"][1].get("evidence") or []
        elif "single_result" in st.session_state:
            latest_evidence = st.session_state["single_result"].get("evidence") or []

        with st.form("outcome_form"):
            f_col1, f_col2 = st.columns(2)
            with f_col1:
                fb_service = st.selectbox(
                    "Service",
                    SERVICES,
                    index=SERVICES.index(st.session_state["selected_service"])
                    if st.session_state["selected_service"] in SERVICES
                    else 0,
                )
                fb_action = st.text_input(
                    "Action taken",
                    placeholder="e.g. Restarted checkout-api pods or Rotated /var/log",
                )
                fb_outcome = st.radio("Outcome", ["Worked", "Failed"], horizontal=True)
            with f_col2:
                fb_cause = st.text_input(
                    "Real root cause",
                    placeholder="e.g. Unclosed DB sessions or Unrotated debug logs",
                )
                fb_notes = st.text_area(
                    "Notes",
                    height=82,
                    placeholder="What happened after trying this action?",
                )

            submitted = st.form_submit_button("Save Outcome to Hindsight & Ledger", type="primary")
            if submitted:
                if not alert_text.strip() or not fb_action.strip():
                    st.error("Alert text and Action taken are required.")
                else:
                    fb_payload = {
                        "alert": alert_text,
                        "service": fb_service,
                        "action": fb_action,
                        "worked": fb_outcome == "Worked",
                        "real_cause": fb_cause,
                        "notes": fb_notes,
                        "incident_ids": latest_evidence,
                    }
                    fb_res, fb_err = api_post("/feedback", fb_payload)
                    if fb_err:
                        st.session_state.pop("last_feedback", None)
                        st.error(fb_err)
                    elif fb_res:
                        st.session_state["last_feedback"] = {
                            "document_id": fb_res.get("document_id"),
                            "service": fb_service,
                            "action": fb_action,
                            "worked": fb_outcome == "Worked",
                            "retained": bool(fb_res.get("retained", True)),
                            "warning": fb_res.get("warning"),
                            "refreshed": False,
                        }

        last_fb = st.session_state.get("last_feedback")
        if last_fb:
            if last_fb.get("warning"):
                st.warning(last_fb["warning"])
            else:
                outcome_word = "Worked" if last_fb.get("worked") else "Failed"
                refreshed_note = (
                    " Diagnosis refreshed above with updated memory."
                    if last_fb.get("refreshed")
                    else " Click below to re-diagnose with updated memory."
                )
                st.success(
                    f"Learned! Recorded `{last_fb.get('action')}` ({outcome_word}) as "
                    f"`{last_fb.get('document_id')}` in Hindsight & SQLite ledger.{refreshed_note}"
                )
            if st.button(
                "Re-diagnose with updated memory",
                key="rediagnose_updated_memory",
                type="secondary",
            ):
                if not alert_text.strip():
                    st.warning("Please enter an alert or log excerpt before running diagnosis.")
                else:
                    with st.spinner("Re-diagnosing with updated Hindsight memory & ledger..."):
                        re_res, re_err = api_post(
                            "/diagnose", {"alert": alert_text, "use_memory": True}
                        )
                    if re_err:
                        st.error(re_err)
                    elif re_res:
                        st.session_state["single_result"] = re_res
                        if "compare_results" in st.session_state:
                            prev_off, _ = st.session_state["compare_results"]
                            st.session_state["compare_results"] = (prev_off, re_res)
                        last_fb["refreshed"] = True
                        st.session_state["last_feedback"] = last_fb
                        st.rerun()

    with tab_patterns:
        st.subheader("Service Recurring Patterns (Hindsight Reflect)")
        pat_service = st.selectbox("Select Service", SERVICES, key="pattern_service")
        if st.button("Reflect on Service Patterns", type="primary"):
            with st.spinner(f"Reflecting on {pat_service} memories..."):
                pat_res, pat_err = api_get(f"/patterns/{pat_service}")
            if pat_err:
                st.error(pat_err)
            elif pat_res:
                if pat_res.get("warning"):
                    st.warning(pat_res["warning"])
                st.markdown(pat_res.get("summary", ""))

        st.divider()
        st.subheader("Draft Post-Mortem")
        active_alert = st.session_state.get("alert_input", "")
        if active_alert.strip():
            preview = " ".join(active_alert.strip().split())
            if len(preview) > 120:
                preview = f"{preview[:117]}..."
            st.caption(f"Active alert preview: `{preview}`")
        else:
            st.caption("No active alert set in the Incident Triage tab.")

        pm_actions = st.text_area(
            "Actions taken during incident (one per line)",
            placeholder="Checked pg_stat_activity\nAvoided pod restart\nPatched session close in retry handler",
            height=90,
        )
        if st.button("Draft Post-Mortem"):
            if not active_alert.strip():
                st.warning("Please enter an alert in the Incident Triage tab before drafting a post-mortem.")
            else:
                actions_list = [line.strip() for line in pm_actions.splitlines() if line.strip()]
                with st.spinner("Drafting post-mortem..."):
                    pm_res, pm_err = api_post(
                        "/postmortem",
                        {"alert": active_alert, "actions": actions_list},
                    )
                if pm_err:
                    st.error(pm_err)
                elif pm_res:
                    if pm_res.get("warning"):
                        st.warning(pm_res["warning"])
                    if pm_res.get("used_memory") is False:
                        st.caption("Mode: **Made Without Memory**")
                    st.markdown(f"### {pm_res.get('title', 'Post-Mortem')}")
                    st.markdown(f"**Summary:** {pm_res.get('summary', '')}")
                    st.markdown(f"**Root Cause:** {pm_res.get('root_cause', '')}")
                    st.markdown("**Timeline:**")
                    for item in pm_res.get("timeline") or []:
                        st.markdown(f"- {item}")
                    st.markdown("**Follow-ups:**")
                    for item in pm_res.get("follow_ups") or []:
                        st.markdown(f"- {item}")


if __name__ == "__main__":
    main()
