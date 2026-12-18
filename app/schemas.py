"""Pydantic request and response schemas for the Incident Memory Agent API."""

import re
from typing import Literal
from pydantic import BaseModel, Field, field_validator

_INCIDENT_ID_RE = re.compile(r"^(INC|FB)-[A-Za-z0-9]{3,12}$")
SERVICE_PATTERN = r"^[a-z0-9][a-z0-9-]{0,39}$"
_SERVICE_RE = re.compile(SERVICE_PATTERN)


def _strip_required_text(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("must not be empty or whitespace-only")
    return stripped


def _validate_service(value: str) -> str:
    stripped = _strip_required_text(value)
    if not _SERVICE_RE.fullmatch(stripped):
        raise ValueError(f"invalid service {value!r}: must match {SERVICE_PATTERN}")
    return stripped


class DiagnoseRequest(BaseModel):
    alert: str = Field(
        ..., min_length=1, max_length=8000, description="Production alert text or log excerpt"
    )
    use_memory: bool = Field(default=True, description="Whether to query Hindsight and ledger")
    service: str | None = Field(default=None, description="Optional service filter")

    @field_validator("alert")
    @classmethod
    def validate_alert(cls, value: str) -> str:
        return _strip_required_text(value)

    @field_validator("service")
    @classmethod
    def validate_service(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_service(value)


class DiagnoseStep(BaseModel):
    step: str
    risk: Literal["read-only", "low", "medium", "high"] = "high"


class AvoidItem(BaseModel):
    action: str
    reason: str


class ScoreboardEntry(BaseModel):
    fix: str
    worked: int = 0
    failed: int = 0
    approximate: bool = True


class RecalledMemory(BaseModel):
    id: str
    document_id: str | None = None
    incident_id: str | None = None
    text: str
    context: str | None = None
    tags: list[str] = Field(default_factory=list)
    semantic_score: float | None = None
    keyword_score: float | None = None


class LLMDiagnosisOutput(BaseModel):
    likely_cause: str = Field(..., min_length=1)
    steps: list[DiagnoseStep] = Field(default_factory=list)
    avoid: list[AvoidItem] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    confidence: Literal["low", "medium", "high"] = "low"


class DiagnoseResponse(BaseModel):
    likely_cause: str
    steps: list[DiagnoseStep] = Field(default_factory=list)
    avoid: list[AvoidItem] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    confidence: Literal["low", "medium", "high"] = "low"
    scoreboard: list[ScoreboardEntry] = Field(default_factory=list)
    recalled_memories: list[RecalledMemory] = Field(default_factory=list)
    used_memory: bool = False
    warning: str | None = None


class FeedbackRequest(BaseModel):
    alert: str = Field(..., min_length=1, max_length=8000)
    service: str = Field(..., min_length=1)
    action: str = Field(..., min_length=1, max_length=300)
    worked: bool
    real_cause: str = Field(default="", max_length=2000)
    notes: str = Field(default="", max_length=2000)
    incident_ids: list[str] = Field(default_factory=list, max_length=10)
    submitter: str = Field(default="", max_length=100)

    @field_validator("alert", "action")
    @classmethod
    def validate_required_fields(cls, value: str) -> str:
        return _strip_required_text(value)

    @field_validator("action")
    @classmethod
    def validate_action_fix_key(cls, value: str) -> str:
        from app.ledger import normalize_fix

        fix_key, _ = normalize_fix(value)
        if not fix_key:
            raise ValueError("action must derive a non-empty fix_key.")
        return value

    @field_validator("service")
    @classmethod
    def validate_service(cls, value: str) -> str:
        return _validate_service(value)

    @field_validator("incident_ids")
    @classmethod
    def validate_incident_ids(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in values:
            stripped = item.strip()
            if not _INCIDENT_ID_RE.fullmatch(stripped):
                raise ValueError(
                    f"invalid incident_id {item!r}: must match ^(INC|FB)-[A-Za-z0-9]{{3,12}}$"
                )
            cleaned.append(stripped)
        return cleaned


class FeedbackResponse(BaseModel):
    status: str
    retained: bool
    document_id: str | None = None
    warning: str | None = None


class PatternsResponse(BaseModel):
    service: str
    summary: str
    used_memory: bool = True
    warning: str | None = None


class PostmortemRequest(BaseModel):
    alert: str = Field(..., min_length=1, max_length=8000)
    actions: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("alert")
    @classmethod
    def validate_alert(cls, value: str) -> str:
        return _strip_required_text(value)

    @field_validator("actions")
    @classmethod
    def validate_actions(cls, values: list[str]) -> list[str]:
        for item in values:
            if len(item) > 300:
                raise ValueError("each action must be at most 300 characters")
        return values


class PostmortemResponse(BaseModel):
    title: str
    summary: str
    timeline: list[str] = Field(default_factory=list)
    root_cause: str
    follow_ups: list[str] = Field(default_factory=list)
    used_memory: bool = True
    warning: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    hindsight_ok: bool
    hindsight_version: str | None = None
    llm_configured: bool
    bank_id: str
    warning: str | None = None
