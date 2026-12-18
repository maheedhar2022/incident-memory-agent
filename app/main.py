"""FastAPI entrypoint for the Incident Memory Agent."""

from fastapi import FastAPI

from app.config import get_settings
from app.llm import GroqLLM
from app.memory import HindsightMemory
from app.schemas import HealthResponse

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
