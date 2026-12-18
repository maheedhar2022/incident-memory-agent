"""Phase 1 smoke test for Hindsight Cloud and Groq connectivity."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.llm import GroqLLM
from app.memory import HindsightMemory


def main() -> int:
    settings = get_settings()
    print(f"HINDSIGHT_URL={settings.hindsight_url}")
    print(f"BANK_ID={settings.bank_id}")
    print(f"LLM_BASE_URL={settings.llm_base_url}")
    print(f"LLM_MODEL={settings.llm_model}")

    if not settings.hindsight_api_key.get_secret_value() and "vectorize.io" in settings.hindsight_url:
        print("SKIP: HINDSIGHT_API_KEY not set in .env")
        return 1
    if not settings.llm_api_key.get_secret_value():
        print("SKIP: LLM_API_KEY not set in .env")
        return 1

    memory = HindsightMemory(settings=settings)
    try:
        ok, version, warning = memory.health_check()
        print(f"Hindsight health: ok={ok}, version={version}, warning={warning}")
        if not ok:
            return 1

        memory.ensure_bank()
        retained = memory.retain_incident(
            document_id="smoke-test-incident-001",
            content=(
                "Incident smoke-test-incident-001 on checkout-api: "
                "DB connection pool exhausted caused 500 errors. "
                "Restarting pods helped briefly; increasing max_connections fixed it."
            ),
            context="phase-1-smoke-test",
            tags=["smoke-test", "checkout-api"],
        )
        print(f"Hindsight retain: success={retained}")

        recalled = memory.recall_incidents(query="checkout-api 500 DB connection pool")
        print(f"Hindsight recall count: {len(recalled)}")
        for item in recalled[:3]:
            print(f"  - id={item.id} doc={item.document_id} text={item.text[:100]}")
    finally:
        memory.close()

    llm = GroqLLM(settings=settings)
    reply = llm.smoke_test()
    print(f"Groq smoke reply: {reply}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
