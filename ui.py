"""Streamlit multi-page UI entrypoint for the Incident Memory Agent."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

from ui_pages import history, home, insights, memory, postmortem, settings, triage
from ui_pages.triage import render_diagnosis
from ui_theme import inject_theme, render_do_not_try_box, status_pill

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

PAGES = [
    "Home",
    "Check an Alert",
    "Past Incidents",
    "Memory Lab",
    "Service Insights",
    "Post-Mortem",
    "Status & Settings",
]

__all__ = [
    "API_URL",
    "SERVICES",
    "SAMPLE_ALERTS",
    "PAGES",
    "api_get",
    "api_post",
    "render_do_not_try_box",
    "render_diagnosis",
    "main",
]


def _effective_base_url(base_url: str | None) -> str:
    if base_url is not None and base_url != API_URL:
        return base_url.rstrip("/")
    try:
        session_url = st.session_state.get("api_url")
        if session_url and str(session_url).strip():
            return str(session_url).strip().rstrip("/")
    except Exception:
        pass
    return (base_url or API_URL).rstrip("/")


def _session_headers() -> dict[str, str]:
    try:
        api_key = str(st.session_state.get("api_key") or "").strip()
    except Exception:
        api_key = ""
    if not api_key:
        return {}
    return {"X-API-Key": api_key}


def api_get(path: str, base_url: str = API_URL) -> tuple[dict[str, Any] | None, str | None]:
    """Perform a GET request to the FastAPI backend with optional session-only auth."""
    url = f"{_effective_base_url(base_url)}{path}"
    headers = _session_headers()
    try:
        with httpx.Client(timeout=45.0) as client:
            if headers:
                resp = client.get(url, headers=headers)
            else:
                resp = client.get(url)
            resp.raise_for_status()
            return resp.json(), None
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:300]
        return None, f"API error {exc.response.status_code}: {detail}"
    except Exception as exc:
        return None, f"Backend unreachable ({exc}). Start FastAPI with: uvicorn app.main:app --reload"


def api_post(
    path: str, payload: dict[str, Any], base_url: str = API_URL
) -> tuple[dict[str, Any] | None, str | None]:
    """Perform a POST request to the FastAPI backend with optional session-only auth."""
    url = f"{_effective_base_url(base_url)}{path}"
    headers = _session_headers()
    try:
        with httpx.Client(timeout=60.0) as client:
            if headers:
                resp = client.post(url, json=payload, headers=headers)
            else:
                resp = client.post(url, json=payload)
            resp.raise_for_status()
            return resp.json(), None
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:300]
        return None, f"API error {exc.response.status_code}: {detail}"
    except Exception as exc:
        return None, f"Backend unreachable ({exc}). Start FastAPI with: uvicorn app.main:app --reload"


def _call_get(path: str) -> tuple[dict[str, Any] | None, str | None]:
    """Dynamic lookup so monkeypatch.setattr(ui, 'api_get', ...) applies to all pages."""
    return api_get(path)


def _call_post(path: str, payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Dynamic lookup so monkeypatch.setattr(ui, 'api_post', ...) applies to all pages."""
    return api_post(path, payload)


def main() -> None:
    """Render the multi-page Incident Memory Agent Streamlit UI."""
    st.set_page_config(
        page_title="Incident Memory Agent",
        page_icon="🛡️",
        layout="wide",
    )
    inject_theme()

    if "pending_nav_page" in st.session_state:
        target = st.session_state.pop("pending_nav_page")
        if target in PAGES:
            st.session_state["nav_page"] = target
    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in PAGES:
        st.session_state["nav_page"] = "Check an Alert"

    with st.sidebar:
        st.markdown(
            """
            <div class="ima-sidebar-brand">
                <div class="ima-sidebar-name">Incident Memory Agent</div>
                <div class="ima-sidebar-tag">Skip failed fixes. Learn from every alert.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigate",
            PAGES,
            key="nav_page",
            label_visibility="collapsed",
        )
        st.divider()

        health, health_err = _call_get("/health")
        if health_err:
            pill_html = status_pill("Backend offline", tone="crimson")
            st.markdown(pill_html, unsafe_allow_html=True)
            st.caption("Start the API server to check alerts.")
        elif health and health.get("hindsight_ok"):
            pill_html = status_pill("Memory connected", tone="emerald")
            st.markdown(pill_html, unsafe_allow_html=True)
        else:
            pill_html = status_pill("Memory unavailable", tone="amber")
            st.markdown(pill_html, unsafe_allow_html=True)
            st.caption("Advice works without past memory.")

    if page == "Home":
        home.render(api_get=_call_get)
    elif page == "Check an Alert":
        triage.render(
            api_post=_call_post,
            services=SERVICES,
            sample_alerts=SAMPLE_ALERTS,
        )
    elif page == "Past Incidents":
        history.render(api_get=_call_get, services=SERVICES)
    elif page == "Memory Lab":
        memory.render(api_get=_call_get, api_post=_call_post, services=SERVICES)
    elif page == "Service Insights":
        insights.render(api_get=_call_get, services=SERVICES)
    elif page == "Post-Mortem":
        postmortem.render(api_post=_call_post, sample_alerts=SAMPLE_ALERTS)
    elif page == "Status & Settings":
        settings.render(api_get=_call_get, default_api_url=API_URL, api_post=_call_post)


if __name__ == "__main__":
    main()
