"""Reusable Streamlit CSS theme and HTML-escaped UI components."""

from __future__ import annotations

import html
import math
from typing import Any

import streamlit as st

_TONE_STYLES: dict[str, tuple[str, str, str]] = {
    # tone: (accent, tinted background, border)
    "indigo": ("#6366f1", "rgba(99, 102, 241, 0.12)", "rgba(99, 102, 241, 0.36)"),
    "primary": ("#6366f1", "rgba(99, 102, 241, 0.12)", "rgba(99, 102, 241, 0.36)"),
    "emerald": ("#10b981", "rgba(16, 185, 129, 0.12)", "rgba(16, 185, 129, 0.36)"),
    "success": ("#10b981", "rgba(16, 185, 129, 0.12)", "rgba(16, 185, 129, 0.36)"),
    "healthy": ("#10b981", "rgba(16, 185, 129, 0.12)", "rgba(16, 185, 129, 0.36)"),
    "worked": ("#10b981", "rgba(16, 185, 129, 0.12)", "rgba(16, 185, 129, 0.36)"),
    "amber": ("#f59e0b", "rgba(245, 158, 11, 0.14)", "rgba(245, 158, 11, 0.40)"),
    "warning": ("#f59e0b", "rgba(245, 158, 11, 0.14)", "rgba(245, 158, 11, 0.40)"),
    "medium": ("#f59e0b", "rgba(245, 158, 11, 0.14)", "rgba(245, 158, 11, 0.40)"),
    "crimson": ("#ef4444", "rgba(239, 68, 68, 0.12)", "rgba(239, 68, 68, 0.42)"),
    "danger": ("#ef4444", "rgba(239, 68, 68, 0.12)", "rgba(239, 68, 68, 0.42)"),
    "failed": ("#ef4444", "rgba(239, 68, 68, 0.12)", "rgba(239, 68, 68, 0.42)"),
    "high": ("#ef4444", "rgba(239, 68, 68, 0.12)", "rgba(239, 68, 68, 0.42)"),
    "neutral": ("#64748b", "rgba(148, 163, 184, 0.14)", "rgba(148, 163, 184, 0.32)"),
    "slate": ("#64748b", "rgba(148, 163, 184, 0.14)", "rgba(148, 163, 184, 0.32)"),
    "blue": ("#3b82f6", "rgba(59, 130, 246, 0.12)", "rgba(59, 130, 246, 0.36)"),
}


def _tone(name: str) -> tuple[str, str, str]:
    return _TONE_STYLES.get(name.lower(), _TONE_STYLES["neutral"])


def inject_theme() -> None:
    """Inject calm, Light/Dark theme-safe CSS for the multi-page Streamlit UI."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
        }
        footer { visibility: hidden; }
        #MainMenu { visibility: hidden; }

        .ima-header {
            margin-bottom: 1.25rem;
            padding-bottom: 0.75rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.28);
        }
        .ima-eyebrow {
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #6366f1;
            margin-bottom: 0.2rem;
        }
        .ima-title {
            font-size: 1.85rem;
            font-weight: 700;
            line-height: 1.2;
            color: var(--text-color);
            margin: 0;
        }
        .ima-subtitle {
            font-size: 0.98rem;
            color: var(--text-color);
            opacity: 0.78;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }
        .ima-card {
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.28);
            background: var(--secondary-background-color);
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
        }
        .ima-card-title {
            font-size: 0.85rem;
            font-weight: 600;
            color: var(--text-color);
            opacity: 0.76;
            margin-bottom: 0.25rem;
        }
        .ima-card-value {
            font-size: 1.6rem;
            font-weight: 700;
            color: var(--text-color);
            line-height: 1.2;
        }
        .ima-card-hint {
            font-size: 0.82rem;
            color: var(--text-color);
            opacity: 0.68;
            margin-top: 0.25rem;
        }
        .ima-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            border-radius: 999px;
            padding: 0.16rem 0.62rem;
            font-size: 0.78rem;
            font-weight: 600;
            line-height: 1.4;
            color: var(--text-color);
            white-space: nowrap;
        }
        .ima-dot {
            width: 0.45rem;
            height: 0.45rem;
            border-radius: 999px;
            display: inline-block;
            flex-shrink: 0;
        }
        .ima-ratio-wrap {
            display: flex;
            flex-direction: column;
            gap: 0.28rem;
            margin: 0.25rem 0 0.45rem 0;
        }
        .ima-ratio-track {
            display: flex;
            width: 100%;
            height: 8px;
            border-radius: 999px;
            overflow: hidden;
            background: rgba(148, 163, 184, 0.22);
        }
        .ima-ratio-meta {
            font-size: 0.8rem;
            color: var(--text-color);
            opacity: 0.75;
        }
        .ima-step-row {
            display: flex;
            align-items: flex-start;
            gap: 0.65rem;
            padding: 0.65rem 0.85rem;
            margin-bottom: 0.45rem;
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.26);
            background: var(--secondary-background-color);
        }
        .ima-step-num {
            width: 1.55rem;
            height: 1.55rem;
            border-radius: 999px;
            background: rgba(99, 102, 241, 0.15);
            border: 1px solid rgba(99, 102, 241, 0.4);
            color: var(--text-color);
            font-size: 0.8rem;
            font-weight: 700;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            margin-top: 0.08rem;
        }
        .ima-step-body {
            flex: 1;
            font-size: 0.94rem;
            color: var(--text-color);
            line-height: 1.45;
        }
        .ima-sidebar-brand {
            padding: 0.35rem 0 0.75rem 0;
            margin-bottom: 0.5rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.26);
        }
        .ima-sidebar-name {
            font-size: 1.08rem;
            font-weight: 700;
            color: var(--text-color);
            margin: 0;
        }
        .ima-sidebar-tag {
            font-size: 0.8rem;
            color: var(--text-color);
            opacity: 0.7;
            margin-top: 0.18rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str, eyebrow: str | None = None) -> None:
    """Render a consistent page header with optional eyebrow label."""
    eyebrow_html = (
        f'<div class="ima-eyebrow">{html.escape(eyebrow, quote=True)}</div>'
        if eyebrow
        else ""
    )
    st.markdown(
        f"""
        <div class="ima-header">
            {eyebrow_html}
            <h1 class="ima-title">{html.escape(title, quote=True)}</h1>
            <p class="ima-subtitle">{html.escape(subtitle, quote=True)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_pill(label: str, tone: str = "neutral") -> str:
    """Return an HTML-escaped status pill badge."""
    accent, bg, border = _tone(tone)
    safe_label = html.escape(str(label), quote=True)
    return (
        f'<span class="ima-pill" style="background:{bg};border:1px solid {border};">'
        f'<span class="ima-dot" style="background:{accent};"></span>'
        f"{safe_label}</span>"
    )


def metric_card(
    label: str,
    value: str | int,
    hint: str | None = None,
    tone: str = "neutral",
) -> None:
    """Render a calm metric summary card."""
    accent, _, border = _tone(tone)
    hint_html = (
        f'<div class="ima-card-hint">{html.escape(str(hint), quote=True)}</div>'
        if hint
        else ""
    )
    st.markdown(
        f"""
        <div class="ima-card" style="border-color:{border};border-top:3px solid {accent};">
            <div class="ima-card-title">{html.escape(str(label), quote=True)}</div>
            <div class="ima-card-value">{html.escape(str(value), quote=True)}</div>
            {hint_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_card(
    title: str,
    status_label: str,
    description: str,
    tone: str = "neutral",
) -> None:
    """Render a plain-English service health card."""
    _, _, border = _tone(tone)
    pill_html = status_pill(status_label, tone=tone)
    st.markdown(
        f"""
        <div class="ima-card" style="border-color:{border};">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;margin-bottom:0.4rem;">
                <span style="font-weight:700;font-size:0.96rem;color:var(--text-color);">{html.escape(str(title), quote=True)}</span>
                {pill_html}
            </div>
            <div class="ima-card-hint" style="margin-top:0;">{html.escape(str(description), quote=True)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_card(
    title: str,
    body: str,
    tone: str = "neutral",
    subtitle: str | None = None,
) -> None:
    """Render a rounded content card with an accent left border."""
    accent, bg, border = _tone(tone)
    sub_html = (
        f'<div class="ima-card-hint" style="margin-top:0;margin-bottom:0.3rem;">{html.escape(subtitle, quote=True)}</div>'
        if subtitle
        else ""
    )
    st.markdown(
        f"""
        <div class="ima-card" style="background:{bg};border-color:{border};border-left:4px solid {accent};">
            <div style="font-weight:700;font-size:0.9rem;color:var(--text-color);margin-bottom:0.25rem;">{html.escape(title, quote=True)}</div>
            {sub_html}
            <div style="font-size:0.96rem;color:var(--text-color);line-height:1.5;">{html.escape(body, quote=True)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge(risk: str) -> str:
    """Return a plain-English risk pill badge for a remediation step."""
    normalized = str(risk or "read-only").strip().lower()
    mapping = {
        "read-only": ("Safe check", "slate"),
        "low": ("Low risk", "emerald"),
        "medium": ("Medium risk", "amber"),
        "high": ("High risk", "crimson"),
    }
    label, tone = mapping.get(normalized, (normalized.title(), "neutral"))
    return status_pill(label, tone=tone)


def confidence_badge(confidence: str) -> str:
    """Return a plain-English confidence pill badge."""
    normalized = str(confidence or "low").strip().lower()
    mapping = {
        "high": ("High confidence", "emerald"),
        "medium": ("Medium confidence", "amber"),
        "low": ("Low confidence", "slate"),
    }
    label, tone = mapping.get(normalized, (f"{normalized.title()} confidence", "neutral"))
    return status_pill(label, tone=tone)


def fact_type_badge(fact_type: str | None) -> str:
    """Return a pill badge for a Hindsight memory fact type."""
    normalized = str(fact_type or "").strip().lower()
    mapping = {
        "experience": ("Experience", "indigo"),
        "world": ("World Fact", "blue"),
        "observation": ("Observation", "emerald"),
    }
    label, tone = mapping.get(normalized, ("Memory", "slate"))
    return status_pill(label, tone=tone)


def score_bar(
    label: str,
    value: float | None,
    max_value: float = 1.0,
    tone: str = "indigo",
) -> str:
    """Return a Light/Dark safe HTML horizontal score bar with label and formatted value."""
    accent, _, _ = _tone(tone)
    safe_label = html.escape(str(label), quote=True)
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isinstance(max_value, (int, float))
        and not isinstance(max_value, bool)
    ):
        num = float(value)
        denom = float(max_value)
        if math.isfinite(num) and math.isfinite(denom) and denom > 0:
            pct = max(0.0, min(100.0, (num / denom) * 100.0))
            val_text = f"{num:.2f}"
        else:
            pct = 0.0
            val_text = "\u2014"
    else:
        pct = 0.0
        val_text = "\u2014"
    safe_val = html.escape(val_text, quote=True)
    return (
        f'<div style="display:flex;align-items:center;gap:0.55rem;margin:0.2rem 0;">'
        f'<span style="font-size:0.78rem;color:var(--text-color);opacity:0.78;min-width:5.2rem;">{safe_label}</span>'
        f'<div style="flex:1;height:7px;border-radius:999px;background:rgba(148,163,184,0.22);overflow:hidden;">'
        f'<div style="width:{pct:.1f}%;height:100%;background:{accent};border-radius:999px;"></div>'
        f"</div>"
        f'<span style="font-size:0.78rem;font-weight:600;color:var(--text-color);min-width:2.8rem;text-align:right;">{safe_val}</span>'
        f"</div>"
    )


def ratio_bar(worked: int, failed: int) -> str:
    """Return an HTML segmented bar showing worked vs failed proportions."""
    w = max(0, int(worked))
    f = max(0, int(failed))
    total = w + f
    if total == 0:
        segments = ""
        meta = "No attempts recorded yet"
    else:
        w_pct = (w / total) * 100.0
        f_pct = (f / total) * 100.0
        rate = round((w / total) * 100.0)
        segments = (
            f'<div style="width:{w_pct:.1f}%;background:#10b981;"></div>'
            f'<div style="width:{f_pct:.1f}%;background:#ef4444;"></div>'
        )
        meta = f"{w} worked · {f} failed ({rate}% success)"
    return (
        f'<div class="ima-ratio-wrap">'
        f'<div class="ima-ratio-track">{segments}</div>'
        f'<div class="ima-ratio-meta">{html.escape(meta, quote=True)}</div>'
        f"</div>"
    )


def render_do_not_try_box(avoid_items: list[dict[str, str]]) -> None:
    """Render a prominent crimson warning box for previously failed fixes."""
    if not avoid_items:
        st.info("No previously failed fixes are flagged for this alert.")
        return

    rows_html = "".join(
        f'<li style="margin-bottom:6px;color:var(--text-color);">'
        f"<strong>{html.escape(str(item.get('action', '')), quote=True)}</strong>"
        f" &mdash; {html.escape(str(item.get('reason', '')), quote=True)}</li>"
        for item in avoid_items
    )
    st.markdown(
        f"""
        <div style="background:rgba(239, 68, 68, 0.12);border:2px solid #ef4444;border-radius:12px;padding:14px 16px;margin:10px 0;">
            <div style="font-weight:700;font-size:1.02rem;color:#ef4444;margin-bottom:8px;">
                DO NOT TRY (Failed Previously)
            </div>
            <ul style="margin:0;padding-left:20px;">{rows_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_postmortem_markdown(pm_res: dict[str, Any], alert_text: str) -> str:
    """Format a post-mortem API response as downloadable Markdown."""
    title = str(pm_res.get("title") or "Incident Post-Mortem")
    summary = str(pm_res.get("summary") or "")
    root_cause = str(pm_res.get("root_cause") or "")
    timeline = [str(item) for item in (pm_res.get("timeline") or [])]
    follow_ups = [str(item) for item in (pm_res.get("follow_ups") or [])]
    mode = (
        "Written using past incident memory"
        if pm_res.get("used_memory", True)
        else "Written without past incident memory"
    )

    lines = [
        f"# {title}",
        "",
        f"_{mode}_",
        "",
        "## Alert",
        "",
        "```text",
        alert_text.strip(),
        "```",
        "",
        "## Summary",
        "",
        summary,
        "",
        "## Root Cause",
        "",
        root_cause,
        "",
        "## Timeline",
        "",
    ]
    if timeline:
        lines.extend(f"- {item}" for item in timeline)
    else:
        lines.append("- No timeline entries recorded.")
    lines.extend(["", "## Follow-ups", ""])
    if follow_ups:
        lines.extend(f"- [ ] {item}" for item in follow_ups)
    else:
        lines.append("- No follow-ups recorded.")
    lines.append("")
    return "\n".join(lines)
