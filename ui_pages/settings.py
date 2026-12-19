"""Status & Settings page with plain-English health checks and session-only connection settings."""

from __future__ import annotations

from typing import Any, Callable

import streamlit as st

from ui_theme import page_header, render_card, render_status_card

ApiGetFn = Callable[[str], tuple[dict[str, Any] | None, str | None]]
ApiPostFn = Callable[[str, dict[str, Any]], tuple[dict[str, Any] | None, str | None]]


def render(
    api_get: ApiGetFn,
    default_api_url: str,
    api_post: ApiPostFn | None = None,
) -> None:
    """Render system status cards, technical details, and session-only connection settings."""
    page_header(
        "Status & Settings",
        "Check whether each part of the app is connected and configure your local session.",
        eyebrow="System",
    )

    health, health_err = api_get("/health")
    overview, overview_err = api_get("/overview")

    if health_err and overview_err:
        st.error(f"Could not reach the backend service. ({health_err})")
    else:
        combined_warn = (
            (overview.get("warning") if overview else None)
            or (health.get("warning") if health else None)
        )
        if combined_warn:
            st.warning(str(combined_warn))

    src = health or overview or {}
    has_any = health is not None or overview is not None
    mem_ok = bool(src.get("hindsight_ok"))
    llm_ok = bool(src.get("llm_configured"))
    ledger_ok = bool(overview.get("ledger_ok")) if overview else False

    st.markdown("### Service health")
    cols = st.columns(3)
    with cols[0]:
        if not has_any:
            render_status_card("Memory", "Offline", "Backend did not respond.", tone="slate")
        elif mem_ok:
            render_status_card("Memory", "Connected", "Past incidents can be recalled and saved.", tone="emerald")
        else:
            render_status_card("Memory", "Unavailable", "The app can still give advice without past memory.", tone="amber")
    with cols[1]:
        if not has_any:
            render_status_card("AI Advisor", "Offline", "Backend did not respond.", tone="slate")
        elif llm_ok:
            render_status_card("AI Advisor", "Ready", "Configured to analyze alerts and draft reports.", tone="emerald")
        else:
            render_status_card("AI Advisor", "Needs key", "Configure an LLM API key on the server.", tone="amber")
    with cols[2]:
        if overview is None:
            render_status_card("History DB", "Unavailable", "Could not read local fix counts.", tone="amber" if has_any else "slate")
        elif ledger_ok:
            render_status_card("History DB", "Connected", "Local outcome history is up to date.", tone="emerald")
        else:
            render_status_card("History DB", "Unavailable", "Fix counts are currently unavailable.", tone="amber")

    with st.expander("Technical details", expanded=False):
        bank_id = health.get("bank_id") if health else None
        hs_ver = health.get("hindsight_version") if health else None
        unsynced = overview.get("unsynced_count") if overview else None
        st.markdown(f"- **Memory bank ID:** `{bank_id or 'unavailable'}`")
        st.markdown(f"- **Memory service version:** `{hs_ver or 'unavailable'}`")
        st.markdown(f"- **Outcomes waiting to sync:** `{unsynced if unsynced is not None else 'unavailable'}`")

    retry_flash = st.session_state.pop("retry_flash", None)
    if retry_flash:
        level, msg = retry_flash
        if level == "success":
            st.success(str(msg))
        else:
            st.warning(str(msg))

    if isinstance(unsynced, int) and unsynced > 0 and api_post is not None:
        if st.button(f"Retry {unsynced} unsynced outcome{'s' if unsynced != 1 else ''}", key="retry_unsynced_btn"):
            with st.spinner("Syncing pending outcomes to Hindsight..."):
                retry_res, retry_err = api_post("/feedback/retry", {})
            if retry_err:
                st.session_state["retry_flash"] = ("warning", f"Sync failed: {retry_err}")
            elif retry_res:
                synced_n = int(retry_res.get("synced", 0))
                attempted_n = int(retry_res.get("attempted", 0))
                warn_text = retry_res.get("warning")
                if warn_text:
                    st.session_state["retry_flash"] = (
                        "warning",
                        f"Synced {synced_n}/{attempted_n} outcome(s). {warn_text}",
                    )
                else:
                    st.session_state["retry_flash"] = (
                        "success",
                        f"Synced {synced_n}/{attempted_n} pending outcome(s) to Hindsight.",
                    )
            st.rerun()

    st.divider()
    st.markdown("### Connection settings (this session only)")
    st.caption("Values entered here stay in your browser session memory and are never saved to disk.")

    flash = st.session_state.pop("settings_flash", None)
    if flash:
        st.success(str(flash))

    current_url = str(st.session_state.get("api_url") or default_api_url)
    current_key = str(st.session_state.get("api_key") or "")

    with st.form("connection_settings_form"):
        url_input = st.text_input(
            "Backend API URL",
            value=current_url,
            placeholder="http://127.0.0.1:8000",
        )
        key_input = st.text_input(
            "API Key (session only)",
            value=current_key,
            type="password",
            help="Optional. Only needed if the backend sets API_KEY.",
        )
        c_save, c_clear = st.columns([1, 1])
        save_clicked = c_save.form_submit_button("Apply settings", type="primary")
        clear_clicked = c_clear.form_submit_button("Clear API key")

    if save_clicked:
        cleaned_url = url_input.strip().rstrip("/") or default_api_url
        if not cleaned_url.startswith(("http://", "https://")):
            st.error("Backend API URL must start with http:// or https://")
        else:
            st.session_state["api_url"] = cleaned_url
            st.session_state["api_key"] = key_input.strip()
            st.session_state["settings_flash"] = "Session connection settings updated."
            st.rerun()

    if clear_clicked:
        st.session_state["api_key"] = ""
        st.session_state["settings_flash"] = "Session API key cleared."
        st.rerun()

    st.divider()
    render_card(
        "How it protects your data",
        "Common secrets, tokens, email addresses, and IP addresses are automatically redacted before alerts are stored or shared. "
        "All suggestions are advisory only — this app never runs commands on your systems.",
        tone="indigo",
    )
