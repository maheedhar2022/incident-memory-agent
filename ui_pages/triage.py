"""Check an Alert (3-step triage + outcome feedback) page."""

from __future__ import annotations

import html
from typing import Any, Callable

import pandas as pd
import streamlit as st

from ui_theme import (
    confidence_badge,
    fact_type_badge,
    page_header,
    render_card,
    render_do_not_try_box,
    risk_badge,
    status_pill,
)

ApiPostFn = Callable[[str, dict[str, Any]], tuple[dict[str, Any] | None, str | None]]


def render_diagnosis(result: dict[str, Any], header: str | None = None) -> None:
    """Render cause, confidence, Do Not Try box, steps, scoreboard, and collapsed details."""
    if header:
        st.subheader(header)

    if result.get("warning"):
        st.warning(str(result["warning"]))

    used_memory = bool(result.get("used_memory"))
    confidence = str(result.get("confidence", "low"))
    evidence = [str(item) for item in (result.get("evidence") or [])]

    mode_pill = (
        status_pill("Using past memory", tone="indigo")
        if used_memory
        else status_pill("Without past memory", tone="slate")
    )
    conf_pill = confidence_badge(confidence)
    cited_pill = (
        status_pill(f"{len(evidence)} related incident{'s' if len(evidence) != 1 else ''}", tone="neutral")
        if evidence
        else status_pill("No past matches", tone="slate")
    )
    st.markdown(
        f'<div style="display:flex;flex-wrap:wrap;gap:0.45rem;margin-bottom:0.65rem;">'
        f"{mode_pill}{conf_pill}{cited_pill}</div>",
        unsafe_allow_html=True,
    )

    render_card(
        "Likely Cause",
        str(result.get("likely_cause", "") or "No cause returned."),
        tone="indigo",
    )

    # Prominent crimson warning box (heading kept exact for compatibility)
    render_do_not_try_box(result.get("avoid") or [])

    # Numbered next steps with friendly risk pills
    st.markdown("**Suggested Next Steps** *(advisory only — never run automatically)*")
    steps = result.get("steps") or []
    if not steps:
        st.write("No steps returned.")
    else:
        for idx, item in enumerate(steps, start=1):
            risk = str(item.get("risk", "read-only"))
            step_text = html.escape(str(item.get("step", "")), quote=True)
            badge = risk_badge(risk)
            st.markdown(
                f"""
                <div class="ima-step-row">
                    <span class="ima-step-num">{idx}</span>
                    <div class="ima-step-body">
                        <div style="margin-bottom:0.28rem;">{badge}</div>
                        <div>{step_text}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Fix scoreboard table (keep fix, worked, failed; omit approximate column)
    st.markdown("**Fix Scoreboard**")
    scoreboard = result.get("scoreboard") or []
    if scoreboard:
        df = pd.DataFrame(
            [
                {
                    "fix": row.get("fix", ""),
                    "worked": int(row.get("worked", 0)),
                    "failed": int(row.get("failed", 0)),
                }
                for row in scoreboard
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption("Counts are grouped by similar action names.")
    else:
        st.caption("No past fix counts matched this alert.")

    # Collapsed technical details
    recalled = result.get("recalled_memories") or []
    with st.expander(
        f"Past incidents & technical details ({len(recalled)})",
        expanded=False,
    ):
        st.caption(
            f"Referenced IDs: {', '.join(evidence) if evidence else 'None'}"
        )
        if not recalled:
            st.write("No past incident records were matched.")
        else:
            for mem in recalled:
                doc_label = str(
                    mem.get("incident_id")
                    or mem.get("document_id")
                    or mem.get("id")
                    or "record"
                )
                badge_html = fact_type_badge(mem.get("fact_type"))
                score_parts: list[str] = []
                sem = mem.get("semantic_score")
                kw = mem.get("keyword_score")
                final = mem.get("final_score")
                if isinstance(sem, (int, float)) and not isinstance(sem, bool):
                    score_parts.append(f"semantic {float(sem):.2f}")
                if isinstance(kw, (int, float)) and not isinstance(kw, bool):
                    score_parts.append(f"keyword {float(kw):.2f}")
                if isinstance(final, (int, float)) and not isinstance(final, bool):
                    score_parts.append(f"final {float(final):.2f}")
                score_text = " · ".join(score_parts)
                score_html = (
                    f' <span style="font-size:0.8rem;opacity:0.75;">({html.escape(score_text, quote=True)})</span>'
                    if score_parts
                    else ""
                )
                doc_html = html.escape(doc_label, quote=True)
                text_html = html.escape(str(mem.get("text", "")), quote=True)
                st.markdown(
                    f'<div style="padding:0.4rem 0;border-bottom:1px solid rgba(148,163,184,0.18);">'
                    f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:0.4rem;margin-bottom:0.2rem;">'
                    f"{badge_html}"
                    f'<strong style="font-size:0.86rem;color:var(--text-color);">{doc_html}</strong>'
                    f"{score_html}</div>"
                    f'<div style="font-size:0.9rem;color:var(--text-color);line-height:1.4;">{text_html}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )


def render(
    api_post: ApiPostFn,
    services: list[str],
    sample_alerts: dict[str, tuple[str, str]],
) -> None:
    """Render the guided 3-step alert triage and outcome feedback page."""
    page_header(
        "Check an Alert",
        "Get a plain-English likely cause, see fixes that failed before, and save what happened.",
        eyebrow="Step-by-step triage",
    )

    default_sample = next(iter(sample_alerts.values()))
    if "pending_alert_input" in st.session_state:
        st.session_state["alert_input"] = st.session_state.pop("pending_alert_input")
    if "alert_input" not in st.session_state:
        st.session_state["alert_input"] = default_sample[1]
    if "selected_service" not in st.session_state:
        st.session_state["selected_service"] = default_sample[0]

    # Step 1
    st.markdown("### 1. Describe the alert")
    st.caption("Try a sample alert or paste your own log excerpt below.")
    sample_cols = st.columns(len(sample_alerts))
    for col, (label, (svc, text)) in zip(sample_cols, sample_alerts.items()):
        if col.button(label, use_container_width=True):
            st.session_state["pending_alert_input"] = text
            st.session_state["selected_service"] = svc
            st.session_state["pending_fb_service"] = svc
            st.session_state.pop("single_result", None)
            st.session_state.pop("compare_results", None)
            st.session_state.pop("diagnosed_alert", None)
            st.session_state.pop("last_feedback", None)
            st.rerun()

    svc_options = ["Auto-detect", *services]
    selected_filter = st.selectbox(
        "Filter by service (optional)",
        svc_options,
        index=0,
        key="triage_service_filter",
    )

    alert_text = st.text_area(
        "Alert or log excerpt",
        key="alert_input",
        height=115,
        placeholder="Paste an alert message or error log excerpt...",
    )

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.3, 1, 1.5])
    with ctrl_col1:
        use_memory = st.toggle("Use past incident memory", value=True)
    with ctrl_col2:
        run_single = st.button("Diagnose Alert", type="primary", use_container_width=True)
    with ctrl_col3:
        run_compare = st.button("Compare: Memory OFF vs ON", use_container_width=True)

    service_arg = None if selected_filter == "Auto-detect" else selected_filter

    def _build_payload(mem_flag: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {"alert": alert_text, "use_memory": mem_flag}
        if service_arg is not None:
            payload["service"] = service_arg
        return payload

    if (run_single or run_compare) and not alert_text.strip():
        st.warning("Please enter an alert or log excerpt before checking.")

    if run_single and alert_text.strip():
        st.session_state.pop("last_feedback", None)
        with st.spinner("Checking this alert..."):
            res, err = api_post("/diagnose", _build_payload(use_memory))
        if err:
            st.error(err)
        else:
            st.session_state["single_result"] = res
            st.session_state["diagnosed_alert"] = alert_text.strip()
            st.session_state.pop("compare_results", None)

    if run_compare and alert_text.strip():
        st.session_state.pop("last_feedback", None)
        with st.spinner("Comparing advice without vs with past memory..."):
            res_off, err_off = api_post("/diagnose", _build_payload(False))
            res_on, err_on = api_post("/diagnose", _build_payload(True))
        if err_off or err_on:
            st.error(err_off or err_on)
        else:
            st.session_state["compare_results"] = (res_off, res_on)
            st.session_state["diagnosed_alert"] = alert_text.strip()
            st.session_state.pop("single_result", None)

    # Step 2
    if "compare_results" in st.session_state or "single_result" in st.session_state:
        st.divider()
        st.markdown("### 2. Review guidance")
    if "compare_results" in st.session_state:
        res_off, res_on = st.session_state["compare_results"]
        col_off, col_on = st.columns(2)
        with col_off:
            render_diagnosis(res_off, header="Without past memory")
        with col_on:
            render_diagnosis(res_on, header="With past memory")
    elif "single_result" in st.session_state:
        render_diagnosis(st.session_state["single_result"], header="Diagnosis")

    # Step 3
    st.divider()
    st.markdown("### 3. Save what happened")
    st.caption("Tell the app whether a fix worked or failed so future alerts learn from it.")

    latest_evidence: list[str] = []
    if alert_text.strip() == st.session_state.get("diagnosed_alert"):
        if "compare_results" in st.session_state:
            latest_evidence = st.session_state["compare_results"][1].get("evidence") or []
        elif "single_result" in st.session_state:
            latest_evidence = st.session_state["single_result"].get("evidence") or []

    default_svc = st.session_state.get("selected_service", services[0])
    if "pending_fb_service" in st.session_state:
        pending_svc = st.session_state.pop("pending_fb_service")
        if pending_svc in services:
            st.session_state["fb_service"] = pending_svc
    if "fb_service" not in st.session_state or st.session_state["fb_service"] not in services:
        st.session_state["fb_service"] = default_svc if default_svc in services else services[0]

    with st.form("outcome_form"):
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            fb_service = st.selectbox("Service", services, key="fb_service")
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
                height=86,
                placeholder="What happened after trying this action?",
            )

        submitted = st.form_submit_button(
            "Save Outcome to Hindsight & Ledger",
            type="primary",
        )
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
            st.warning(str(last_fb["warning"]))
        else:
            outcome_word = "Worked" if last_fb.get("worked") else "Failed"
            refreshed_note = (
                " Diagnosis refreshed above with updated memory."
                if last_fb.get("refreshed")
                else " Click below to re-check this alert with the updated history."
            )
            st.success(
                f"Saved! Recorded `{last_fb.get('action')}` ({outcome_word}) as "
                f"`{last_fb.get('document_id')}`.{refreshed_note}"
            )
            st.caption(
                "Retain path: redacted locally -> saved to Hindsight as a new Experience & logged in history."
            )
        if st.button(
            "Re-diagnose with updated memory",
            key="rediagnose_updated_memory",
            type="secondary",
        ):
            if not alert_text.strip():
                st.warning("Please enter an alert or log excerpt before checking.")
            else:
                with st.spinner("Re-checking alert with updated memory..."):
                    re_res, re_err = api_post("/diagnose", _build_payload(True))
                if re_err:
                    st.error(re_err)
                elif re_res:
                    st.session_state["single_result"] = re_res
                    st.session_state["diagnosed_alert"] = alert_text.strip()
                    if "compare_results" in st.session_state:
                        prev_off, _ = st.session_state["compare_results"]
                        st.session_state["compare_results"] = (prev_off, re_res)
                    if re_res.get("used_memory"):
                        last_fb["refreshed"] = True
                        st.session_state["last_feedback"] = last_fb
                    st.rerun()
