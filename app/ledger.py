"""SQLite outcome ledger for exact worked/failed fix counts."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from pathlib import Path
from typing import Any

from app.schemas import RecalledMemory, ScoreboardEntry

_PAREN_NOTE_RE = re.compile(r"\s*\([^)]*\)\s*$")


def normalize_fix(action: str) -> tuple[str, str]:
    """Return (canonical_key, display_label) for a remediation action."""
    cleaned = " ".join(_PAREN_NOTE_RE.sub("", action).strip().split())
    if not cleaned:
        cleaned = " ".join(action.strip().split())
    key = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
    return key, cleaned


class OutcomeLedger:
    """SQLite-backed outcome counter for incident remediations."""

    def __init__(self, db_path: str | Path = "data/ledger.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS outcomes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_key TEXT UNIQUE NOT NULL,
                    incident_id TEXT NOT NULL,
                    service TEXT NOT NULL,
                    fix_key TEXT NOT NULL,
                    fix_label TEXT NOT NULL,
                    worked INTEGER NOT NULL CHECK (worked IN (0, 1)),
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_outcomes_incident ON outcomes(incident_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_outcomes_fix_key ON outcomes(fix_key)"
            )

    def record_outcome(
        self,
        *,
        doc_key: str,
        incident_id: str,
        service: str,
        action: str,
        worked: bool,
        notes: str = "",
    ) -> None:
        """Record an outcome idempotently by doc_key."""
        fix_key, fix_label = normalize_fix(action)
        if not fix_key:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO outcomes (doc_key, incident_id, service, fix_key, fix_label, worked, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_key) DO UPDATE SET
                    incident_id = excluded.incident_id,
                    service = excluded.service,
                    fix_key = excluded.fix_key,
                    fix_label = excluded.fix_label,
                    worked = excluded.worked,
                    notes = excluded.notes
                """,
                (doc_key, incident_id, service, fix_key, fix_label, 1 if worked else 0, notes),
            )

    def seed_from_incidents(self, incidents: list[dict[str, Any]]) -> int:
        """Idempotently populate outcomes from historical incidents JSON."""
        count = 0
        for inc in incidents:
            inc_id = str(inc["id"])
            service = str(inc["service"])
            for idx, failed in enumerate(inc.get("failed_fixes", [])):
                self.record_outcome(
                    doc_key=f"{inc_id}:fail:{idx}",
                    incident_id=inc_id,
                    service=service,
                    action=str(failed),
                    worked=False,
                    notes=str(failed),
                )
                count += 1
            success = inc.get("successful_fix")
            if success:
                self.record_outcome(
                    doc_key=f"{inc_id}:win",
                    incident_id=inc_id,
                    service=service,
                    action=str(success),
                    worked=True,
                )
                count += 1
        return count

    @staticmethod
    def make_feedback_doc_id(service: str, alert: str, action: str, worked: bool) -> str:
        """Create a deterministic document ID for engineer feedback."""
        digest = hashlib.sha256(
            f"{service}|{alert.strip()[:200]}|{action.strip()}|{int(worked)}".encode("utf-8")
        ).hexdigest()[:12]
        return f"FB-{digest}"

    def get_scoreboard(
        self,
        incident_ids: list[str] | None = None,
        memories: list[RecalledMemory] | None = None,
        limit: int = 10,
    ) -> list[ScoreboardEntry]:
        """Return exact worked/failed counts from SQLite for recalled/cited incidents."""
        target_ids: set[str] = set(incident_ids or [])
        for mem in memories or []:
            if mem.incident_id:
                target_ids.add(mem.incident_id)
            elif mem.document_id:
                target_ids.add(mem.document_id)

        if not target_ids:
            return []

        placeholders = ",".join("?" for _ in target_ids)
        id_list = sorted(target_ids)
        with self._connect() as conn:
            # First find all fix_keys associated with the matched incidents,
            # then aggregate all historical outcomes for those fix_keys.
            rows = conn.execute(
                f"""
                WITH matched_keys AS (
                    SELECT DISTINCT fix_key
                    FROM outcomes
                    WHERE incident_id IN ({placeholders})
                )
                SELECT
                    MIN(o.fix_label) AS fix,
                    SUM(CASE WHEN o.worked = 1 THEN 1 ELSE 0 END) AS worked,
                    SUM(CASE WHEN o.worked = 0 THEN 1 ELSE 0 END) AS failed
                FROM outcomes o
                INNER JOIN matched_keys mk ON o.fix_key = mk.fix_key
                GROUP BY o.fix_key
                ORDER BY (worked + failed) DESC, worked DESC, fix ASC
                LIMIT ?
                """,
                (*id_list, limit),
            ).fetchall()

        return [
            ScoreboardEntry(fix=row["fix"], worked=int(row["worked"]), failed=int(row["failed"]))
            for row in rows
        ]
