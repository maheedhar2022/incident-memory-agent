"""Pydantic request and response schemas for the Incident Memory Agent API."""

from typing import Literal
from pydantic import BaseModel, Field, field_validator


def _strip_required_text(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("must not be empty or whitespace-only")
    return stripped


class DiagnoseRequest(BaseModel):
    alert: str = Field(..., min_length=1, description="Production alert text or log excerpt")
    use_memory: bool = Field(default=True, description="Whether to query Hindsight and ledger")

    @field_validator("alert")
    @classmethod
    def validate_alert(cls, value: str) -> str:
        return _strip_required_text(value)


class DiagnoseStep(BaseModel):
    step: str
    risk: Literal["read-only", "low", "medium", "high"] = "read-only"


class AvoidItem(BaseModel):
    action: str
    reason: str


class ScoreboardEntry(BaseModel):
    fix: str
    worked: int = 0
    failed: int = 0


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
    alert: str = Field(..., min_length=1)
    service: str = Field(..., min_length=1)
    action: str = Field(..., min_length=1)
    worked: bool
    real_cause: str = ""
    notes: str = ""
    incident_ids: list[str] = Field(default_factory=list)

    @field_validator("alert", "service", "action")
    @classmethod
    def validate_required_fields(cls, value: str) -> str:
        return _strip_required_text(value)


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
    alert: str = Field(..., min_length=1)
    actions: list[str] = Field(default_factory=list)

    @field_validator("alert")
    @classmethod
    def validate_alert(cls, value: str) -> str:
        return _strip_required_text(value)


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
