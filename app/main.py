"""FastAPI entrypoint for the Incident Memory Agent."""

from fastapi import FastAPI, HTTPException

from app.agent import diagnose_alert, draft_postmortem, get_service_patterns, record_feedback
from app.config import get_settings
from app.ledger import OutcomeLedger
from app.llm import GroqLLM, LLMError
from app.memory import HindsightMemory
from app.schemas import (
    DiagnoseRequest,
    DiagnoseResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PatternsResponse,
    PostmortemRequest,
    PostmortemResponse,
)

app = FastAPI(title="Incident Memory Agent", version="0.1.0")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service, Hindsight, and Groq configuration health status."""
    settings = get_settings()
    memory = HindsightMemory(settings=settings)
    llm = GroqLLM(settings=settings)

    try:
        hindsight_ok, hindsight_version, warning = memory.health_check()
    finally:
        memory.close()

    llm_ok = bool(llm.is_configured)
    if not llm_ok:
        llm_warn = "LLM_API_KEY is not configured."
        warning = f"{warning}; {llm_warn}" if warning else llm_warn

    return HealthResponse(
        status="ok" if (hindsight_ok and llm_ok) else "degraded",
        hindsight_ok=hindsight_ok,
        hindsight_version=hindsight_version,
        llm_configured=llm_ok,
        bank_id=settings.bank_id,
        warning=warning,
    )


@app.post("/diagnose", response_model=DiagnoseResponse)
def diagnose(payload: DiagnoseRequest) -> DiagnoseResponse:
    """Diagnose a production alert with optional Hindsight memory and ledger scoreboard."""
    settings = get_settings()
    memory = HindsightMemory(settings=settings)
    llm = GroqLLM(settings=settings)
    ledger = OutcomeLedger(db_path=settings.ledger_db_path)
    try:
        return diagnose_alert(
            alert=payload.alert,
            use_memory=payload.use_memory,
            memory=memory,
            llm=llm,
            ledger=ledger,
        )
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        memory.close()


@app.post("/feedback", response_model=FeedbackResponse)
def feedback(payload: FeedbackRequest) -> FeedbackResponse:
    """Record an engineer's action outcome in both the SQLite ledger and Hindsight."""
    settings = get_settings()
    memory = HindsightMemory(settings=settings)
    ledger = OutcomeLedger(db_path=settings.ledger_db_path)
    try:
        return record_feedback(payload=payload, memory=memory, ledger=ledger)
    finally:
        memory.close()


@app.get("/patterns/{service}", response_model=PatternsResponse)
def patterns(service: str) -> PatternsResponse:
    """Summarize recurring incident patterns for a service using Hindsight reflect."""
    settings = get_settings()
    memory = HindsightMemory(settings=settings)
    try:
        return get_service_patterns(service=service, memory=memory)
    finally:
        memory.close()


@app.post("/postmortem", response_model=PostmortemResponse)
def postmortem(payload: PostmortemRequest) -> PostmortemResponse:
    """Draft an incident post-mortem using redacted alert, actions, and Hindsight context."""
    settings = get_settings()
    memory = HindsightMemory(settings=settings)
    llm = GroqLLM(settings=settings)
    try:
        return draft_postmortem(payload=payload, memory=memory, llm=llm)
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        memory.close()
