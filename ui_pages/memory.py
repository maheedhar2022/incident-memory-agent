"""Memory Lab page explaining Hindsight Experience, Retain, and Recall."""

from __future__ import annotations

import html
from typing import Any, Callable
from urllib.parse import urlencode

import streamlit as st

from ui_theme import fact_type_badge, metric_card, page_header, score_bar, status_pill

ApiGetFn = Callable[[str], tuple[dict[str, Any] | None, str | None]]
ApiPostFn = Callable[[str, dict[str, Any]], tuple[dict[str, Any] | None, str | None]]

_BROWSE_TYPE_OPTIONS: dict[str, str | None] = {
    "Experiences": "experience",
    "Observations": "observation",
    "World Facts": "world",
    "All": None,
}

_RECALL_TYPE_LABELS: dict[str, str] = {
    "experience": "Experience",
    "world": "World Fact",
    "observation": "Observation",
}

_SAMPLE_RECALL_QUERIES: list[tuple[str, str]] = [
    ("Failed DB fixes", "Which fixes failed for checkout-api DB timeouts?"),
    ("Key rotation 401s", "JWT 401 errors right after signing key rotation"),
    ("Worker memory spikes", "High memory usage or OOM in worker pods"),
]


def _render_flow_steps(steps: list[tuple[str, str, str]]) -> None:
    """Render a horizontal row of numbered visual flow cards."""
    cols = st.columns(len(steps))
    for col, (num, title, desc) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="ima-card" style="height:100%;">
                    <div style="display:flex;align-items:center;gap:0.55rem;margin-bottom:0.35rem;">
                        <span class="ima-step-num" style="margin-top:0;">{html.escape(num, quote=True)}</span>
                        <span style="font-weight:700;font-size:0.95rem;color:var(--text-color);">{html.escape(title, quote=True)}</span>
                    </div>
                    <div class="ima-card-hint" style="margin-top:0;">{html.escape(desc, quote=True)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_how_it_works() -> None:
    """Explain Hindsight memory types, Retain flow, and Recall flow in plain English."""
    st.markdown("#### The 3 kinds of memory Hindsight stores")
    t_cols = st.columns(3)
    type_cards = [
        (
            "experience",
            "Experience",
            "What your team actually tried during past incidents — including fixes that failed so you can skip them next time.",
            "indigo",
        ),
        (
            "world",
            "World Fact",
            "Objective details from alerts and logs: error messages, affected services, timestamps, and root causes.",
            "blue",
        ),
        (
            "observation",
            "Observation",
            "Bigger patterns Hindsight spots by connecting repeated World Facts and Experiences over time.",
            "emerald",
        ),
    ]
    for col, (ft, _, desc, tone) in zip(t_cols, type_cards):
        with col:
            badge_html = fact_type_badge(ft)
            border_color = {
                "indigo": "rgba(99, 102, 241, 0.36)",
                "blue": "rgba(59, 130, 246, 0.36)",
                "emerald": "rgba(16, 185, 129, 0.36)",
            }[tone]
            st.markdown(
                f"""
                <div class="ima-card" style="height:100%;border-color:{border_color};">
                    <div style="margin-bottom:0.45rem;">{badge_html}</div>
                    <div class="ima-card-hint" style="margin-top:0;font-size:0.88rem;opacity:0.86;">{html.escape(desc, quote=True)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### How Retain works (saving memory)")
    _render_flow_steps(
        [
            (
                "1",
                "Alert or outcome",
                "An engineer records what happened — an alert, root cause, and whether a fix worked or failed.",
            ),
            (
                "2",
                "Secrets removed",
                "API keys, passwords, emails, and IP addresses are scrubbed locally before anything leaves this app.",
            ),
            (
                "3",
                "Saved by type",
                "Hindsight stores the cleaned note as an Experience, World Fact, or consolidated Observation.",
            ),
        ]
    )

    st.markdown("##### Example: scrubbed before leaving your machine")
    before_col, after_col = st.columns(2)
    with before_col:
        st.markdown(
            """
            <div class="ima-card" style="border-color:rgba(245, 158, 11, 0.42);background:rgba(245, 158, 11, 0.08);">
                <div class="ima-card-title">Before (raw draft — never sent)</div>
                <code style="font-size:0.84rem;color:var(--text-color);white-space:pre-wrap;">502 on checkout-api | api_key=REDACTED_DEMO | email=oncall@example.invalid | ip=203.0.113.10</code>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with after_col:
        st.markdown(
            """
            <div class="ima-card" style="border-color:rgba(16, 185, 129, 0.42);background:rgba(16, 185, 129, 0.08);">
                <div class="ima-card-title">After (safe text saved to Hindsight)</div>
                <code style="font-size:0.84rem;color:var(--text-color);white-space:pre-wrap;">502 on checkout-api | api_key=[REDACTED_SECRET] | email=[REDACTED_EMAIL] | ip=[REDACTED_IP]</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### How Recall works (finding memory)")
    _render_flow_steps(
        [
            (
                "1",
                "Question cleaned",
                "Your search text is stripped of secrets and unsafe delimiter tags before contacting Hindsight.",
            ),
            (
                "2",
                "Parallel search",
                "Hindsight searches across meaning, exact keywords, and requested types (Experience, World Fact, Observation).",
            ),
            (
                "3",
                "Noise filter",
                "Low-relevance matches and results missing scores are dropped so unrelated incidents do not confuse advice.",
            ),
            (
                "4",
                "Ranked matches",
                "The strongest memories come back with clear type badges and match scores you can inspect.",
            ),
        ]
    )


def _render_browse_tab(api_get: ApiGetFn, services: list[str]) -> None:
    """Browse stored Hindsight memories filtered by type, service, and query."""
    f_col1, f_col2, f_col3 = st.columns([1.2, 1.1, 2.0])
    with f_col1:
        type_label = st.selectbox(
            "Memory type",
            list(_BROWSE_TYPE_OPTIONS.keys()),
            index=0,
            key="memory_browse_type",
        )
    with f_col2:
        svc_choice = st.selectbox(
            "Service",
            ["All", *services],
            index=0,
            key="memory_browse_service",
        )
    with f_col3:
        search_q = st.text_input(
            "Search memories",
            max_chars=200,
            key="memory_browse_query",
            placeholder="e.g. pool exhaustion, rollback, key rotation",
        )

    params: dict[str, Any] = {"limit": 50}
    fact_type = _BROWSE_TYPE_OPTIONS[type_label]
    if fact_type:
        params["fact_type"] = fact_type
    if svc_choice != "All":
        params["service"] = svc_choice
    if search_q.strip():
        params["q"] = search_q.strip()

    data, err = api_get(f"/memories?{urlencode(params)}")
    if err:
        st.warning(f"Could not load memories right now. ({err})")
        return
    if data and data.get("warning"):
        st.warning(str(data["warning"]))

    items = (data or {}).get("items") or []
    total = int((data or {}).get("total", len(items)))
    st.caption(f"Showing {len(items)} of {total} memories")

    if not items:
        st.info("No memories match those filters yet.")
        return

    for item in items:
        badge_html = fact_type_badge(item.get("fact_type"))
        doc_id = str(item.get("document_id") or "").strip()
        tags = [str(t) for t in (item.get("tags") or []) if str(t).strip()]
        proof_count = item.get("proof_count")
        date_str = str(item.get("occurred_start") or item.get("mentioned_at") or "").strip()
        text_html = html.escape(str(item.get("text") or ""), quote=True)

        meta_pills = [badge_html]
        if doc_id:
            meta_pills.append(status_pill(doc_id, tone="slate"))
        for tag in tags[:4]:
            meta_pills.append(status_pill(tag, tone="neutral"))

        foot_parts: list[str] = []
        if isinstance(proof_count, int) and not isinstance(proof_count, bool):
            noun = "source" if proof_count == 1 else "sources"
            foot_parts.append(f"Backed by {proof_count} {noun}")
        if date_str:
            foot_parts.append(date_str)
        foot_text = " · ".join(foot_parts)
        foot_html = (
            f'<div class="ima-card-hint" style="margin-top:0.45rem;">{html.escape(foot_text, quote=True)}</div>'
            if foot_parts
            else ""
        )

        st.markdown(
            f"""
            <div class="ima-card">
                <div style="display:flex;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.45rem;">{"".join(meta_pills)}</div>
                <div style="font-size:0.95rem;color:var(--text-color);line-height:1.48;">{text_html}</div>
                {foot_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_recall_tab(api_post: ApiPostFn, services: list[str]) -> None:
    """Interactive traced recall playground with plain-English steps and score bars."""
    if "pending_memory_recall_query" in st.session_state:
        st.session_state["memory_recall_query"] = st.session_state.pop(
            "pending_memory_recall_query"
        )
    if "memory_recall_query" not in st.session_state:
        st.session_state["memory_recall_query"] = _SAMPLE_RECALL_QUERIES[0][1]

    st.caption("Try a sample question or write your own to watch Hindsight's recall pipeline step by step.")
    s_cols = st.columns(len(_SAMPLE_RECALL_QUERIES))
    for col, (label, sample_text) in zip(s_cols, _SAMPLE_RECALL_QUERIES):
        if col.button(label, key=f"recall_sample_{label}", use_container_width=True):
            st.session_state["pending_memory_recall_query"] = sample_text
            st.rerun()

    query_text = st.text_area(
        "Question or alert text to recall",
        key="memory_recall_query",
        height=90,
        placeholder="e.g. Which fixes failed for checkout-api DB timeouts?",
    )

    c_col1, c_col2, c_col3 = st.columns([2.0, 1.1, 1.0])
    with c_col1:
        selected_types = st.multiselect(
            "Memory types to search",
            options=["experience", "world", "observation"],
            default=["experience"],
            format_func=lambda ft: _RECALL_TYPE_LABELS.get(ft, ft.title()),
            key="memory_recall_types",
        )
    with c_col2:
        svc_filter = st.selectbox(
            "Service (optional)",
            ["All", *services],
            index=0,
            key="memory_recall_service",
        )
    with c_col3:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        run_recall = st.button("Run Recall", type="primary", use_container_width=True)

    if run_recall:
        if not query_text.strip():
            st.warning("Please enter a question before running recall.")
        else:
            payload: dict[str, Any] = {
                "query": query_text.strip(),
                "fact_types": selected_types or None,
                "budget": "mid",
                "max_tokens": 2048,
            }
            if svc_filter != "All":
                payload["service"] = svc_filter
            with st.spinner("Running traced recall..."):
                res, err = api_post("/memories/recall", payload)
            if err:
                st.error(f"Could not run recall right now. ({err})")
            else:
                st.session_state["memory_recall_result"] = res

    res = st.session_state.get("memory_recall_result")
    if not res:
        return

    if res.get("warning"):
        st.warning(str(res["warning"]))

    total_raw = int(res.get("total_raw", 0))
    total_kept = int(res.get("total_kept", 0))
    filtered_out = int(res.get("filtered_out", 0))

    m_cols = st.columns(3)
    with m_cols[0]:
        metric_card("Candidates found", total_raw, "Returned by Hindsight", tone="blue")
    with m_cols[1]:
        metric_card("Matches kept", total_kept, "Passed relevance filter", tone="emerald")
    with m_cols[2]:
        metric_card("Noise filtered out", filtered_out, "Dropped below threshold", tone="slate")

    redacted_query = str(res.get("redacted_query") or res.get("query") or "")
    if redacted_query:
        st.markdown(
            f"""
            <div class="ima-card" style="padding:0.7rem 0.95rem;">
                <div class="ima-card-title" style="margin-bottom:0.2rem;">Cleaned query sent to Hindsight</div>
                <div style="font-size:0.9rem;color:var(--text-color);">{html.escape(redacted_query, quote=True)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    steps = res.get("steps") or []
    if steps:
        st.markdown("#### Step-by-step recall trace")
        for idx, step in enumerate(steps, start=1):
            label_html = html.escape(str(step.get("label") or ""), quote=True)
            detail_html = html.escape(str(step.get("detail") or ""), quote=True)
            st.markdown(
                f"""
                <div class="ima-step-row">
                    <span class="ima-step-num">{idx}</span>
                    <div class="ima-step-body">
                        <div style="font-weight:700;margin-bottom:0.15rem;">{label_html}</div>
                        <div style="opacity:0.86;">{detail_html}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    results = res.get("results") or []
    st.markdown("#### Matched memories")
    if not results:
        st.info("No memories met the relevance threshold for this query.")
        return

    for mem in results:
        badge_html = fact_type_badge(mem.get("fact_type"))
        doc_label = str(mem.get("incident_id") or mem.get("document_id") or mem.get("id") or "")
        occ = str(mem.get("occurred_start") or "").strip()
        text_html = html.escape(str(mem.get("text") or ""), quote=True)

        pills = [badge_html]
        if doc_label:
            pills.append(status_pill(doc_label, tone="slate"))
        if occ:
            pills.append(status_pill(occ, tone="neutral"))

        bars_html = score_bar("Meaning", mem.get("semantic_score"), max_value=1.0, tone="indigo")
        bars_html += score_bar("Word match", mem.get("keyword_score"), max_value=20.0, tone="blue")
        if mem.get("final_score") is not None:
            bars_html += score_bar("Overall", mem.get("final_score"), max_value=1.0, tone="emerald")

        st.markdown(
            f"""
            <div class="ima-card">
                <div style="display:flex;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.45rem;">{"".join(pills)}</div>
                <div style="font-size:0.95rem;color:var(--text-color);line-height:1.48;margin-bottom:0.55rem;">{text_html}</div>
                {bars_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render(api_get: ApiGetFn, api_post: ApiPostFn, services: list[str]) -> None:
    """Render the Hindsight Memory Lab page."""
    page_header(
        "Memory Lab",
        "See what Hindsight remembers \u2014 and how it saves and finds past incidents.",
        eyebrow="Hindsight Experience",
    )

    counts, counts_err = api_get("/memories/counts")
    counts_unavailable = (
        counts_err is not None
        or counts is None
        or bool(counts.get("warning"))
    )
    if counts_err:
        st.warning(f"Live memory counts are unavailable right now. ({counts_err})")
    elif counts and counts.get("warning"):
        st.warning(str(counts["warning"]))

    c_cols = st.columns(3)
    with c_cols[0]:
        metric_card(
            "Experiences",
            "\u2014" if counts_unavailable else int(counts.get("experience", 0)),
            "What we tried before, and whether it worked or failed",
            tone="indigo",
        )
    with c_cols[1]:
        metric_card(
            "World Facts",
            "\u2014" if counts_unavailable else int(counts.get("world", 0)),
            "Symptoms, logs, and system facts",
            tone="blue",
        )
    with c_cols[2]:
        metric_card(
            "Observations",
            "\u2014" if counts_unavailable else int(counts.get("observation", 0)),
            "Bigger patterns noticed across incidents",
            tone="emerald",
        )

    tab_how, tab_browse, tab_recall = st.tabs(
        ["How It Works", "Browse Experiences", "Try Live Recall"]
    )
    with tab_how:
        _render_how_it_works()
    with tab_browse:
        _render_browse_tab(api_get=api_get, services=services)
    with tab_recall:
        _render_recall_tab(api_post=api_post, services=services)
