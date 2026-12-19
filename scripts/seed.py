"""Seed synthetic incidents from data/incidents.json into Hindsight Cloud idempotently."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings, get_settings
from app.ledger import OutcomeLedger
from app.memory import HindsightMemory
from app.redact import redact_text

DEFAULT_INCIDENTS_PATH = ROOT / "data" / "incidents.json"


def format_incident_memory(incident: dict[str, Any]) -> str:
    """Format an incident record into redacted text for Hindsight retention."""
    failed = incident.get("failed_fixes", [])
    failed_block = "; ".join(failed) if failed else "None recorded"
    raw = (
        f"Incident ID: {incident['id']}\n"
        f"Date: {incident['date']}\n"
        f"Service: {incident['service']}\n"
        f"Symptom: {incident['symptom']}\n"
        f"Log excerpt: {incident['log_excerpt']}\n"
        f"Root cause: {incident['cause']}\n"
        f"Failed fixes (avoid): {failed_block}\n"
        f"Successful fix: {incident['successful_fix']}"
    )
    return redact_text(raw)


def load_incidents(path: Path = DEFAULT_INCIDENTS_PATH) -> list[dict[str, Any]]:
    """Load synthetic incidents JSON from disk."""
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("incidents.json must contain a list of incidents")
    return data


def seed_incidents(
    incidents: list[dict[str, Any]],
    memory: HindsightMemory,
) -> int:
    """Retain all incidents into Hindsight with stable document IDs."""
    memory.ensure_bank()
    retained_count = 0
    for inc in incidents:
        doc_id = str(inc["id"])
        service = str(inc["service"])
        content = format_incident_memory(inc)
        ok = memory.retain_incident(
            document_id=doc_id,
            content=content,
            context=f"historical-incident:{service}",
            timestamp=str(inc["date"]),
            metadata={
                "incident_id": doc_id,
                "service": service,
                "date": str(inc["date"]),
            },
            tags=[service, doc_id, "historical-incident"],
        )
        if ok:
            retained_count += 1
    return retained_count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed synthetic incidents into Hindsight and/or SQLite ledger.")
    parser.add_argument(
        "--ledger-only",
        action="store_true",
        help="Seed only the local SQLite outcome ledger without calling Hindsight.",
    )
    args = parser.parse_args(argv)

    settings: Settings = get_settings()
    incidents = load_incidents()
    print(f"Loaded {len(incidents)} incidents from {DEFAULT_INCIDENTS_PATH}")

    ledger = OutcomeLedger(db_path=settings.ledger_db_path)
    if args.ledger_only:
        ledger_rows = ledger.seed_from_incidents(incidents)
        print(f"Seeded {ledger_rows} outcome rows into ledger '{settings.ledger_db_path}'")
        return 0

    if not settings.hindsight_api_key.get_secret_value() and "vectorize.io" in settings.hindsight_url:
        print("ERROR: HINDSIGHT_API_KEY is not set in .env (use --ledger-only to seed SQLite only)")
        return 1

    memory = HindsightMemory(settings=settings)
    try:
        count = seed_incidents(incidents, memory)
        ledger_rows = ledger.seed_from_incidents(incidents)
        print(f"Seeded {count}/{len(incidents)} incidents into bank '{settings.bank_id}'")
        print(f"Seeded {ledger_rows} outcome rows into ledger '{settings.ledger_db_path}'")
    finally:
        memory.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
