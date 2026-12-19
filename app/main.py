"""FastAPI entrypoint for the Incident Memory Agent."""

from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import secrets
import sqlite3
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Header, Path as ApiPath, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.agent import (
    diagnose_alert,
    draft_postmortem,
    get_service_patterns,
    record_feedback,
    retry_unsynced_feedback,
)
from app.config import PROJECT_ROOT, get_settings
from app.ledger import OutcomeLedger
from app.llm import GroqLLM, LLMError
from app.memory import HindsightMemory, HindsightUnavailableError
from app.redact import redact_text, sanitize_untrusted
from app.schemas import (
    SERVICE_PATTERN,
    DiagnoseRequest,
    DiagnoseResponse,
    FeedbackRequest,
    FeedbackResponse,
    FeedbackRetryResponse,
    HealthResponse,
    IncidentRecord,
    IncidentsResponse,
    MemoriesResponse,
    MemoryCountsResponse,
    MemoryFactType,
    MemoryRecallRequest,
    MemoryRecallResponse,
    MemoryRecallStep,
    OutcomeRecord,
    OutcomesResponse,
    OverviewResponse,
    PatternsResponse,
    PostmortemRequest,
    PostmortemResponse,
    ScoreboardResponse,
    ServiceStat,
)

logger = logging.getLogger(__name__)
_FACT_TYPE_LABELS = {
    "world": "World Fact",
    "experience": "Experience",
    "observation": "Observation",
}


def _get_rate_limit() -> str:
    return get_settings().rate_limit


def _init_ledger(db_path: str | Path) -> OutcomeLedger | None:
    try:
        return OutcomeLedger(db_path=db_path)
    except (sqlite3.Error, OSError) as exc:
        logger.warning("Outcome ledger initialization failed: %s", exc)
        return None


def _check_hindsight(memory: HindsightMemory) -> tuple[bool, str | None, str | None]:
    hindsight_ok, hindsight_version, warning = memory.health_check()
    if warning and warning.startswith("Hindsight unreachable:"):
        logger.warning("Hindsight health check error: %s", warning)
        warning = "Hindsight health check failed."
    return hindsight_ok, hindsight_version, warning


def _load_incidents() -> tuple[list[dict[str, Any]], str | None]:
    incidents_path = PROJECT_ROOT / "data" / "incidents.json"
    try:
        raw = json.loads(incidents_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.warning("Synthetic incidents file not found: %s", incidents_path)
        return [], "Synthetic incidents dataset is unavailable."
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load synthetic incidents file: %s", exc)
        return [], "Synthetic incidents dataset could not be read."
    if not isinstance(raw, list):
        logger.warning("Synthetic incidents file is not a JSON list.")
        return [], "Synthetic incidents dataset is invalid."
    return [item for item in raw if isinstance(item, dict)], None


def _to_incident_record(raw: dict[str, Any]) -> IncidentRecord:
    failed_raw = raw.get("failed_fixes") or []
    failed_fixes = [str(item) for item in failed_raw] if isinstance(failed_raw, list) else []
    return IncidentRecord(
        id=str(raw.get("id", "")),
        date=str(raw.get("date", "")),
        service=str(raw.get("service", "")),
        symptom=redact_text(str(raw.get("symptom", ""))),
        log_excerpt=redact_text(str(raw.get("log_excerpt", ""))),
        cause=redact_text(str(raw.get("cause", ""))),
        failed_fixes=failed_fixes,
        successful_fix=str(raw.get("successful_fix", "")),
    )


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
    hindsight_ok, hindsight_version, warning = _check_hindsight(memory)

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
        if not llm.is_configured and str(exc) == "LLM_API_KEY is not configured.":
            raise HTTPException(
                status_code=503, detail="LLM_API_KEY is not configured."
            ) from exc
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


@app.post(
    "/feedback/retry",
    response_model=FeedbackRetryResponse,
    dependencies=[Depends(require_api_key)],
)
@limiter.limit(_get_rate_limit)
def feedback_retry(
    request: Request,
    memory: HindsightMemory = Depends(get_memory),
    ledger: OutcomeLedger | None = Depends(get_ledger),
) -> FeedbackRetryResponse:
    """Replay unsynced local ledger feedback rows into Hindsight."""
    if ledger is None:
        return FeedbackRetryResponse(warning="Outcome ledger unavailable.")
    try:
        counts = retry_unsynced_feedback(memory=memory, ledger=ledger)
    except sqlite3.Error as exc:
        logger.warning("Ledger query failed in /feedback/retry: %s", exc)
        return FeedbackRetryResponse(warning="Outcome ledger unavailable.")
    warning: str | None = None
    if counts["failed"] > 0:
        warning = f"{counts['failed']} outcome(s) could not be synced to Hindsight yet."
    return FeedbackRetryResponse(
        attempted=counts["attempted"],
        synced=counts["synced"],
        failed=counts["failed"],
        warning=warning,
    )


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
        if not llm.is_configured and str(exc) == "LLM_API_KEY is not configured.":
            raise HTTPException(
                status_code=503, detail="LLM_API_KEY is not configured."
            ) from exc
        logger.exception("LLM failure in /postmortem: %s", exc)
        raise HTTPException(status_code=502, detail="Upstream LLM request failed.") from exc


@app.get("/overview", response_model=OverviewResponse, dependencies=[Depends(require_api_key)])
@limiter.limit(_get_rate_limit)
def overview(
    request: Request,
    memory: HindsightMemory = Depends(get_memory),
    llm: GroqLLM = Depends(get_llm),
    ledger: OutcomeLedger | None = Depends(get_ledger),
) -> OverviewResponse:
    """Return live overview stats, health flags, top fixes, and recent outcomes."""
    warnings: list[str] = []
    hindsight_ok, _, hindsight_warn = _check_hindsight(memory)
    if hindsight_warn:
        warnings.append(hindsight_warn)

    llm_ok = bool(llm.is_configured)
    if not llm_ok:
        warnings.append("LLM_API_KEY is not configured.")

    raw_incidents, incidents_warn = _load_incidents()
    if incidents_warn:
        warnings.append(incidents_warn)

    ledger_ok = False
    total_outcomes = 0
    worked_count = 0
    failed_count = 0
    unsynced_count = 0
    distinct_incidents = 0
    services: list[ServiceStat] = []
    top_worked = []
    top_failed = []
    recent_outcomes: list[OutcomeRecord] = []

    if ledger is None:
        warnings.append("Outcome ledger unavailable.")
    else:
        try:
            stats = ledger.get_overview_stats()
            board = ledger.get_global_scoreboard(limit=1000)
            recent_rows = ledger.list_outcomes(limit=8)
            ledger_ok = True
            total_outcomes = stats["total_outcomes"]
            worked_count = stats["worked_count"]
            failed_count = stats["failed_count"]
            unsynced_count = stats["unsynced_count"]
            distinct_incidents = stats["distinct_incidents"]
            services = [ServiceStat(**s) for s in stats["services"]]
            top_worked = sorted(
                (entry for entry in board if entry.worked > 0),
                key=lambda entry: (-entry.worked, entry.failed, entry.fix),
            )[:5]
            top_failed = sorted(
                (entry for entry in board if entry.failed > 0),
                key=lambda entry: (-entry.failed, entry.worked, entry.fix),
            )[:5]
            recent_outcomes = [OutcomeRecord(**row) for row in recent_rows]
        except sqlite3.Error as exc:
            logger.warning("Ledger query failed in /overview: %s", exc)
            warnings.append("Outcome ledger unavailable.")

    return OverviewResponse(
        hindsight_ok=hindsight_ok,
        llm_configured=llm_ok,
        ledger_ok=ledger_ok,
        incidents_count=len(raw_incidents),
        total_outcomes=total_outcomes,
        worked_count=worked_count,
        failed_count=failed_count,
        unsynced_count=unsynced_count,
        distinct_incidents=distinct_incidents,
        services=services,
        top_worked=top_worked,
        top_failed=top_failed,
        recent_outcomes=recent_outcomes,
        warning="; ".join(warnings) if warnings else None,
    )


@app.get("/incidents", response_model=IncidentsResponse, dependencies=[Depends(require_api_key)])
@limiter.limit(_get_rate_limit)
def incidents(
    request: Request,
    service: str | None = Query(default=None, pattern=SERVICE_PATTERN),
    q: str | None = Query(default=None, max_length=100),
    limit: int = Query(default=50, ge=1, le=100),
) -> IncidentsResponse:
    """List searchable, redacted synthetic incidents."""
    raw_incidents, warning = _load_incidents()
    if warning:
        return IncidentsResponse(incidents=[], total=0, warning=warning)

    needle = q.strip().lower() if q is not None else ""
    filtered: list[IncidentRecord] = []
    for item in raw_incidents:
        rec = _to_incident_record(item)
        if service is not None and rec.service != service:
            continue
        if needle:
            haystack_parts = [
                rec.id,
                rec.symptom,
                rec.cause,
                rec.successful_fix,
                *rec.failed_fixes,
            ]
            if not any(needle in part.lower() for part in haystack_parts):
                continue
        filtered.append(rec)

    return IncidentsResponse(incidents=filtered[:limit], total=len(filtered), warning=None)


@app.get("/outcomes", response_model=OutcomesResponse, dependencies=[Depends(require_api_key)])
@limiter.limit(_get_rate_limit)
def outcomes(
    request: Request,
    service: str | None = Query(default=None, pattern=SERVICE_PATTERN),
    worked: bool | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    ledger: OutcomeLedger | None = Depends(get_ledger),
) -> OutcomesResponse:
    """List recorded remediation outcomes from the SQLite ledger without payload_json."""
    if ledger is None:
        return OutcomesResponse(outcomes=[], total=0, warning="Outcome ledger unavailable.")
    try:
        rows = ledger.list_outcomes(service=service, worked=worked, limit=limit, offset=offset)
        total = ledger.count_outcomes(service=service, worked=worked)
    except sqlite3.Error as exc:
        logger.warning("Ledger query failed in /outcomes: %s", exc)
        return OutcomesResponse(outcomes=[], total=0, warning="Outcome ledger unavailable.")
    return OutcomesResponse(
        outcomes=[OutcomeRecord(**row) for row in rows],
        total=total,
        warning=None,
    )


@app.get("/scoreboard", response_model=ScoreboardResponse, dependencies=[Depends(require_api_key)])
@limiter.limit(_get_rate_limit)
def scoreboard(
    request: Request,
    service: str | None = Query(default=None, pattern=SERVICE_PATTERN),
    limit: int = Query(default=20, ge=1, le=100),
    ledger: OutcomeLedger | None = Depends(get_ledger),
) -> ScoreboardResponse:
    """Return global or per-service fix track record aggregated across outcomes."""
    if ledger is None:
        return ScoreboardResponse(
            entries=[],
            service=service,
            warning="Outcome ledger unavailable.",
        )
    try:
        entries = ledger.get_global_scoreboard(service=service, limit=limit)
    except sqlite3.Error as exc:
        logger.warning("Ledger query failed in /scoreboard: %s", exc)
        return ScoreboardResponse(
            entries=[],
            service=service,
            warning="Outcome ledger unavailable.",
        )
    return ScoreboardResponse(entries=entries, service=service, warning=None)


@app.get(
    "/memories/counts",
    response_model=MemoryCountsResponse,
    dependencies=[Depends(require_api_key)],
)
@limiter.limit(_get_rate_limit)
def memory_counts(
    request: Request,
    memory: HindsightMemory = Depends(get_memory),
) -> MemoryCountsResponse:
    """Return Hindsight memory unit counts grouped by fact_type."""
    try:
        counts = memory.get_memory_counts()
    except HindsightUnavailableError as exc:
        logger.warning("Hindsight memory count lookup failed: %s", exc)
        return MemoryCountsResponse(
            warning="Hindsight unavailable. Could not load memory counts right now."
        )
    return MemoryCountsResponse(
        world=counts.get("world", 0),
        experience=counts.get("experience", 0),
        observation=counts.get("observation", 0),
        total=counts.get("total", 0),
        warning=None,
    )


@app.get(
    "/memories",
    response_model=MemoriesResponse,
    dependencies=[Depends(require_api_key)],
)
@limiter.limit(_get_rate_limit)
def memories(
    request: Request,
    fact_type: MemoryFactType | None = Query(default=None),
    service: str | None = Query(default=None, pattern=SERVICE_PATTERN),
    q: str | None = Query(default=None, max_length=200),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    memory: HindsightMemory = Depends(get_memory),
) -> MemoriesResponse:
    """List Hindsight memory units filtered by fact_type, service tag, and redacted search query."""
    clean_q = redact_text(sanitize_untrusted(q.strip())) if q is not None else None
    search_query = clean_q or None
    tags = [service] if service else None
    try:
        items, total = memory.list_memories(
            fact_type=fact_type,
            tags=tags,
            search_query=search_query,
            limit=limit,
            offset=offset,
        )
    except HindsightUnavailableError as exc:
        logger.warning("Hindsight list_memories failed: %s", exc)
        return MemoriesResponse(
            items=[],
            total=0,
            fact_type=fact_type,
            service=service,
            warning="Hindsight unavailable. Could not load memories right now.",
        )
    return MemoriesResponse(
        items=items,
        total=total,
        fact_type=fact_type,
        service=service,
        warning=None,
    )


@app.post(
    "/memories/recall",
    response_model=MemoryRecallResponse,
    dependencies=[Depends(require_api_key)],
)
@limiter.limit(_get_rate_limit)
def recall_memories_trace(
    request: Request,
    payload: MemoryRecallRequest,
    memory: HindsightMemory = Depends(get_memory),
) -> MemoryRecallResponse:
    """Run a traced Hindsight recall and return plain-English steps explaining what happened."""
    raw_query = payload.query.strip()
    sanitized_query = sanitize_untrusted(raw_query).strip()
    redacted_query = redact_text(sanitized_query).strip()
    if not redacted_query:
        raise HTTPException(
            status_code=422,
            detail="query must not be empty after removing unsafe delimiters.",
        )

    was_redacted = redacted_query != sanitized_query
    tags_stripped = sanitized_query != raw_query
    requested_types: list[MemoryFactType] = (
        list(dict.fromkeys(payload.fact_types))
        if payload.fact_types
        else ["world", "experience", "observation"]
    )
    sdk_types: list[str] | None = (
        list(dict.fromkeys(payload.fact_types)) if payload.fact_types else None
    )
    type_labels = [_FACT_TYPE_LABELS[ft] for ft in requested_types]

    prepare_notes: list[str] = []
    if was_redacted:
        prepare_notes.append("Sensitive values were redacted before contacting Hindsight.")
    else:
        prepare_notes.append("No secrets detected in your query.")
    if tags_stripped:
        prepare_notes.append("Unsafe delimiter tags were removed.")
    if payload.service:
        prepare_notes.append(f"Scoped to service '{payload.service}'.")
    step_prepare = MemoryRecallStep(
        stage="prepare",
        label="Query prepared & scrubbed",
        detail=" ".join(prepare_notes),
    )

    search_detail = (
        f"Searched Hindsight (budget='{payload.budget}', max_tokens={payload.max_tokens}) "
        f"across: {', '.join(type_labels)}."
    )
    has_observation = "observation" in requested_types
    has_raw = "world" in requested_types or "experience" in requested_types
    if has_observation and has_raw:
        if payload.prefer_observations is True:
            search_detail += " Prioritizing consolidated observations."
        elif payload.prefer_observations is False:
            search_detail += " Prioritizing raw world and experience facts over observations."

    settings = get_settings()
    try:
        traced = memory.recall_with_trace(
            query=redacted_query,
            tags=[payload.service] if payload.service else None,
            types=sdk_types,
            budget=payload.budget,
            max_tokens=payload.max_tokens,
            prefer_observations=payload.prefer_observations,
            min_semantic=settings.min_semantic_score,
            min_keyword=settings.min_keyword_score,
        )
    except HindsightUnavailableError as exc:
        logger.warning("Hindsight recall_with_trace failed: %s", exc)
        return MemoryRecallResponse(
            query=redacted_query,
            redacted_query=redacted_query,
            fact_types_requested=requested_types,
            total_raw=0,
            total_kept=0,
            filtered_out=0,
            results=[],
            steps=[
                step_prepare,
                MemoryRecallStep(
                    stage="search",
                    label="Parallel memory search",
                    detail="Hindsight could not be reached, so no memories were searched.",
                ),
            ],
            trace_available=False,
            used_memory=False,
            warning="Hindsight unavailable. Recall trace could not be completed without memory.",
        )

    kept_results = traced["results"]
    total_raw = traced["total_raw"]
    total_kept = traced["total_kept"]
    filtered_out = traced["filtered_out"]
    trace_available = bool(traced["trace_available"])

    type_counts: dict[str, int] = {}
    for mem in kept_results:
        ft = mem.fact_type or "unknown"
        type_counts[ft] = type_counts.get(ft, 0) + 1
    if total_kept > 0:
        breakdown = ", ".join(
            f"{count} {_FACT_TYPE_LABELS.get(ft, ft)}"
            for ft, count in type_counts.items()
        )
        results_detail = f"Returned {total_kept} ranked match(es): {breakdown}."
    else:
        results_detail = "No memories met the relevance threshold for this query."

    steps = [
        step_prepare,
        MemoryRecallStep(
            stage="search",
            label="Parallel memory search",
            detail=search_detail,
        ),
        MemoryRecallStep(
            stage="filter",
            label="Relevance noise filter",
            detail=(
                f"Hindsight returned {total_raw} candidate(s). Kept {total_kept} meeting "
                f"semantic >= {settings.min_semantic_score} or keyword >= "
                f"{settings.min_keyword_score} (or sharing a matched incident ID); "
                f"filtered out {filtered_out}."
            ),
        ),
        MemoryRecallStep(
            stage="results",
            label="Ranked matches returned",
            detail=results_detail,
        ),
    ]

    return MemoryRecallResponse(
        query=redacted_query,
        redacted_query=redacted_query,
        fact_types_requested=requested_types,
        total_raw=total_raw,
        total_kept=total_kept,
        filtered_out=filtered_out,
        results=kept_results,
        steps=steps,
        trace_available=trace_available,
        used_memory=True,
        warning=None,
    )

