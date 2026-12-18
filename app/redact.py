"""Redaction and prompt-injection sanitization helpers."""

from __future__ import annotations

import ipaddress
import re

_PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]+-----.*?-----END [A-Z0-9 ]+-----",
    re.DOTALL,
)
_URL_CREDENTIAL_RE = re.compile(
    r"(?<![A-Za-z0-9+.-])([A-Za-z][A-Za-z0-9+.-]*://)([^\s:/@]*):([^\s/@]+)@"
)
_JWT_RE = re.compile(
    r"\beyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]*"
)
_BEARER_RE = re.compile(
    r"(?i)\b(Bearer\s+)"
    r"(?!(?:authentication|authorization|auth|header|headers|scheme|schemes|"
    r"required|missing|invalid|expired|credentials|validation|middleware)\b)"
    r"[A-Za-z0-9._\-+/=]{8,}"
)
_BASIC_AUTH_RE = re.compile(
    r"(?i)\b(Authorization\s*[:=]\s*Basic\s+)"
    r"(?!(?:authentication|authorization|header|scheme|required|missing|invalid)\b)"
    r"['\"]?([A-Za-z0-9._\-+/=:]{4,})['\"]?"
)
_SECRET_KEY_NAME_RE = re.compile(
    r"(?i)(?:api[_-]?key|secret|token|passw(?:or)?d|pwd|private[_-]?key|credential)"
)
_KV_KEY_RE = re.compile(
    r"""(?:(?<![\w.-])([\w.-]+)|(["'])([\w.-]+)\2)[ \t]*[=:][ \t]*"""
)
_KV_VALUE_RE = re.compile(
    r""""((?:\\.|[^"\\])*)"|'((?:\\.|[^'\\])*)'|((?:\[REDACTED_[A-Z_]{1,24}\]|[^\s,;&"'\}\]])+)"""
)
_ALREADY_REDACTED_VALUE_RE = re.compile(r"^\[REDACTED_[A-Z_]{1,24}\]$")
_ALREADY_REDACTED_URL_RE = re.compile(
    r"^[A-Za-z][A-Za-z0-9+.-]*://\[REDACTED_USER\]:\[REDACTED_PASSWORD\]@"
)
_AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_GITHUB_PAT_RE = re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")
_GOOGLE_API_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b")
_PREFIXED_KEY_RE = re.compile(
    r"\b(?:sk|pk|gsk|hsk|rk|ghp|gho|ghu|ghs|ghr|xoxb|xoxp|xoxa|xapp)[_-][A-Za-z0-9_\-]{8,}\b"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IPV6_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9:])"
    r"(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}"
    r"(?:(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3})?"
    r"(?![A-Za-z0-9:])"
)
_IPV4_RE = re.compile(
    r"(?<![\w.])"
    r"(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"(?![\w.])"
)
_VERSION_PREFIX_RE = re.compile(
    r"(?i)(?:\b(?:version|ver|release|build)\b[ \t]*[=:]?[ \t]*$|\bv\.?[ \t]*$)"
)
_UNTRUSTED_TAG_RE = re.compile(
    r"<\s*/?\s*UNTRUSTED_[A-Z_]+(?:\s[^<>]*)?/?>",
    re.IGNORECASE,
)


def _keep_redacted_url(raw_val: str, quote: str) -> str:
    if "?" not in raw_val:
        return f"{quote}{raw_val}{quote}"
    head, tail = raw_val.split("?", 1)
    return f"{quote}{head}?{_redact_kv_secrets(tail)}{quote}"


def _redact_kv_secrets(text: str) -> str:
    parts: list[str] = []
    pos = 0
    for key_match in _KV_KEY_RE.finditer(text):
        if key_match.start() < pos:
            continue
        key = key_match.group(1) or key_match.group(3)
        if not _SECRET_KEY_NAME_RE.search(key):
            continue
        val_match = _KV_VALUE_RE.match(text, key_match.end())
        if val_match is None:
            continue
        parts.append(text[pos : key_match.end()])
        if val_match.group(1) is not None:
            raw_val = val_match.group(1)
            if _ALREADY_REDACTED_VALUE_RE.fullmatch(raw_val):
                parts.append(val_match.group(0))
            elif _ALREADY_REDACTED_URL_RE.match(raw_val):
                parts.append(_keep_redacted_url(raw_val, '"'))
            else:
                parts.append('"[REDACTED_SECRET]"')
        elif val_match.group(2) is not None:
            raw_val = val_match.group(2)
            if _ALREADY_REDACTED_VALUE_RE.fullmatch(raw_val):
                parts.append(val_match.group(0))
            elif _ALREADY_REDACTED_URL_RE.match(raw_val):
                parts.append(_keep_redacted_url(raw_val, "'"))
            else:
                parts.append("'[REDACTED_SECRET]'")
        else:
            raw_val = val_match.group(3)
            if _ALREADY_REDACTED_VALUE_RE.fullmatch(raw_val):
                parts.append(raw_val)
            elif _ALREADY_REDACTED_URL_RE.match(raw_val):
                parts.append(_keep_redacted_url(raw_val, ""))
            else:
                parts.append("[REDACTED_SECRET]")
        pos = val_match.end()
    if not parts:
        return text
    parts.append(text[pos:])
    return "".join(parts)


def _replace_ipv6(match: re.Match[str]) -> str:
    candidate = match.group(0)
    suffix = ""
    if candidate.endswith(":") and not candidate.endswith("::"):
        candidate = candidate[:-1]
        suffix = ":"
    try:
        ipaddress.IPv6Address(candidate)
    except ValueError:
        return match.group(0)
    return f"[REDACTED_IP]{suffix}"


def _replace_ipv4(text: str, match: re.Match[str]) -> str:
    preceding = text[: match.start()]
    if _VERSION_PREFIX_RE.search(preceding):
        return match.group(0)
    return "[REDACTED_IP]"


def redact_text(text: str) -> str:
    """Redact PEM keys, URL credentials, JWTs, bearer/basic auth, secrets, API keys, emails, and IPv4/IPv6 addresses."""
    if not text:
        return text

    redacted = _PEM_RE.sub("[REDACTED_PEM]", text)
    redacted = _URL_CREDENTIAL_RE.sub(r"\1[REDACTED_USER]:[REDACTED_PASSWORD]@", redacted)
    redacted = _BEARER_RE.sub(r"\1[REDACTED_TOKEN]", redacted)
    redacted = _BASIC_AUTH_RE.sub(r"\1[REDACTED_TOKEN]", redacted)
    redacted = _JWT_RE.sub("[REDACTED_TOKEN]", redacted)
    redacted = _redact_kv_secrets(redacted)
    redacted = _AWS_KEY_RE.sub("[REDACTED_KEY]", redacted)
    redacted = _GITHUB_PAT_RE.sub("[REDACTED_KEY]", redacted)
    redacted = _GOOGLE_API_KEY_RE.sub("[REDACTED_KEY]", redacted)
    redacted = _PREFIXED_KEY_RE.sub("[REDACTED_KEY]", redacted)
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)
    redacted = _IPV6_CANDIDATE_RE.sub(_replace_ipv6, redacted)
    redacted = _IPV4_RE.sub(lambda m: _replace_ipv4(redacted, m), redacted)
    return redacted


def sanitize_untrusted(text: str) -> str:
    """Strip spoofed untrusted-data delimiter tags from user/memory text."""
    if not text:
        return text
    prev = text
    while True:
        cleaned = _UNTRUSTED_TAG_RE.sub("", prev)
        if cleaned == prev:
            return cleaned
        prev = cleaned
