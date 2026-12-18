"""FastAPI entrypoint for the Incident Memory Agent."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
import secrets
import sqlite3
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Header, Path as ApiPath, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.agent import diagnose_alert, draft_postmortem, get_service_patterns, record_feedback
from app.config import get_settings
from app.ledger import OutcomeLedger
from app.llm import GroqLLM, LLMError
from app.memory import HindsightMemory
from app.schemas import (
    SERVICE_PATTERN,
    DiagnoseRequest,
    DiagnoseResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PatternsResponse,
    PostmortemRequest,
    PostmortemResponse,
)

logger = logging.getLogger(__name__)


def _get_rate_limit() -> str:
    return get_settings().rate_limit


def _init_ledger(db_path: str | Path) -> OutcomeLedger | None:
    try:
        return OutcomeLedger(db_path=db_path)
    except (sqlite3.Error, OSError) as exc:
        logger.warning("Outcome ledger initialization failed: %s", exc)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.memory = HindsightMemory(settings=settings)
    app.state.llm = GroqLLM(settings=settings)
    app.state.ledger = _init_ledger(settings.ledger_db_path)
    try:
        yield
    finally:
        memory: HindsightMemory | None = getattr(app.state, "memory", None)
        if memory is not None:
            memory.close()
        app.state.memory = None
        app.state.llm = None
        app.state.ledger = None


app = FastAPI(title="Incident Memory Agent", version="0.1.0", lifespan=lifespan)

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

_cors_origins = [
    origin.strip()
    for origin in get_settings().cors_origins.split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)


def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """Enforce X-API-Key when API_KEY is set; allow unauthenticated local demo when unset."""
    expected = get_settings().api_key.get_secret_value()
    if not expected:
        return
    if not x_api_key or not secrets.compare_digest(
        x_api_key.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def get_memory(request: Request) -> HindsightMemory:
    settings = get_settings()
    memory: HindsightMemory | None = getattr(request.app.state, "memory", None)
    if memory is None or memory.settings != settings:
        if memory is not None:
            memory.close()
        memory = HindsightMemory(settings=settings)
        request.app.state.memory = memory
    return memory


def get_llm(request: Request) -> GroqLLM:
    settings = get_settings()
    llm: GroqLLM | None = getattr(request.app.state, "llm", None)
    if llm is None or llm.settings != settings:
        llm = GroqLLM(settings=settings)
        request.app.state.llm = llm
    return llm


def get_ledger(request: Request) -> OutcomeLedger | None:
    settings = get_settings()
    target_path = Path(settings.ledger_db_path)
    ledger: OutcomeLedger | None = getattr(request.app.state, "ledger", None)
    if ledger is None or ledger.db_path != target_path:
        ledger = _init_ledger(target_path)
        request.app.state.ledger = ledger
    return ledger


@app.get("/health", response_model=HealthResponse)
def health(
    memory: HindsightMemory = Depends(get_memory),
    llm: GroqLLM = Depends(get_llm),
) -> HealthResponse:
    """Return service, Hindsight, and Groq configuration health status."""
    settings = get_settings()
    hindsight_ok, hindsight_version, warning = memory.health_check()
    if warning and warning.startswith("Hindsight unreachable:"):
        logger.warning("Hindsight health check error: %s", warning)
        warning = "Hindsight health check failed."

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


@app.post("/diagnose", response_model=DiagnoseResponse, dependencies=[Depends(require_api_key)])
@limiter.limit(_get_rate_limit)
def diagnose(
    request: Request,
    payload: DiagnoseRequest,
    memory: HindsightMemory = Depends(get_memory),
    llm: GroqLLM = Depends(get_llm),
    ledger: OutcomeLedger | None = Depends(get_ledger),
) -> DiagnoseResponse:
    """Diagnose a production alert with optional Hindsight memory and ledger scoreboard."""
    try:
        kwargs: dict[str, Any] = {
            "alert": payload.alert,
            "use_memory": payload.use_memory,
            "memory": memory,
            "llm": llm,
            "ledger": ledger,
        }
        if payload.service is not None:
            kwargs["service"] = payload.service
        result = diagnose_alert(**kwargs)
        if ledger is None and payload.use_memory:
            ledger_warn = "Outcome ledger unavailable; scoreboard omitted."
            warning = f"{result.warning} {ledger_warn}" if result.warning else ledger_warn
            return result.model_copy(update={"warning": warning})
        return result
    except LLMError as exc:
        logger.exception("LLM failure in /diagnose: %s", exc)
        raise HTTPException(status_code=502, detail="Upstream LLM request failed.") from exc


@app.post("/feedback", response_model=FeedbackResponse, dependencies=[Depends(require_api_key)])
@limiter.limit(_get_rate_limit)
def feedback(
    request: Request,
    payload: FeedbackRequest,
    memory: HindsightMemory = Depends(get_memory),
    ledger: OutcomeLedger | None = Depends(get_ledger),
) -> FeedbackResponse:
    """Record an engineer's action outcome in both the SQLite ledger and Hindsight."""
    try:
        return record_feedback(payload=payload, memory=memory, ledger=ledger)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get(
    "/patterns/{service}",
    response_model=PatternsResponse,
    dependencies=[Depends(require_api_key)],
)
@limiter.limit(_get_rate_limit)
def patterns(
    request: Request,
    service: str = ApiPath(..., pattern=SERVICE_PATTERN),
    memory: HindsightMemory = Depends(get_memory),
) -> PatternsResponse:
    """Summarize recurring incident patterns for a service using Hindsight reflect."""
    return get_service_patterns(service=service, memory=memory)


@app.post("/postmortem", response_model=PostmortemResponse, dependencies=[Depends(require_api_key)])
@limiter.limit(_get_rate_limit)
def postmortem(
    request: Request,
    payload: PostmortemRequest,
    memory: HindsightMemory = Depends(get_memory),
    llm: GroqLLM = Depends(get_llm),
) -> PostmortemResponse:
    """Draft an incident post-mortem using redacted alert, actions, and Hindsight context."""
    try:
        return draft_postmortem(payload=payload, memory=memory, llm=llm)
    except LLMError as exc:
        logger.exception("LLM failure in /postmortem: %s", exc)
        raise HTTPException(status_code=502, detail="Upstream LLM request failed.") from exc
