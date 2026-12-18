"""Redaction helpers for secrets, API keys, tokens, emails, and IP addresses."""

from __future__ import annotations

import re

_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._\-+/=]{8,}")
_BASIC_AUTH_RE = re.compile(
    r"(?i)\b(Authorization\s*[:=]\s*Basic\s+)['\"]?([A-Za-z0-9._\-+/=:]{4,})['\"]?"
)
_PREFIXED_KEY_RE = re.compile(
    r"\b(?:sk|pk|gsk|hsk|rk|ghp|gho|xoxb|xoxp)[_-][A-Za-z0-9_\-]{8,}\b"
)
_AWS_KEY_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
_KV_SECRET_RE = re.compile(
    r"(?i)\b((?:x[_-]?)?api[_-]?key|secret|token|password|passwd|auth[_-]?token)\s*([=:])\s*['\"]?([A-Za-z0-9._\-+/=]{6,})['\"]?"
)


def redact_text(text: str) -> str:
    """Redact API keys, bearer/basic credentials, secret values, emails, and IPv4 addresses."""
    if not text:
        return text

    redacted = _BEARER_RE.sub(r"\1[REDACTED_TOKEN]", text)
    redacted = _BASIC_AUTH_RE.sub(r"\1[REDACTED_TOKEN]", redacted)
    redacted = _KV_SECRET_RE.sub(r"\1\2[REDACTED_SECRET]", redacted)
    redacted = _AWS_KEY_RE.sub("[REDACTED_KEY]", redacted)
    redacted = _PREFIXED_KEY_RE.sub("[REDACTED_KEY]", redacted)
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)
    redacted = _IPV4_RE.sub("[REDACTED_IP]", redacted)
    return redacted
