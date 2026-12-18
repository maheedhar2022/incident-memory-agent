"""SQLite outcome ledger for exact worked/failed fix counts."""

from __future__ import annotations

from contextlib import closing
import hashlib
import re
import sqlite3
from pathlib import Path
from typing import Any

from app.schemas import RecalledMemory, ScoreboardEntry

_PAREN_NOTE_RE = re.compile(r"\s*\([^)]*\)\s*$")
_FILLER_WORDS = frozenset({"the", "a", "an"})
_PHRASE_REPLACEMENTS = (
    (re.compile(r"\b(?:rolling|rolled|roll)\s+back\b"), "rollback"),
)
_TOKEN_CANON: dict[str, str] = {
    "restarted": "restart",
    "restarting": "restart",
    "restarts": "restart",
    "cleared": "clear",
    "clearing": "clear",
    "clears": "clear",
    "flushed": "flush",
    "flushing": "flush",
    "flushes": "flush",
    "rollbacks": "rollback",
    "scaled": "scale",
    "scaling": "scale",
    "scales": "scale",
    "increased": "increase",
    "increasing": "increase",
    "increases": "increase",
    "raised": "raise",
    "raising": "raise",
    "raises": "raise",
    "reduced": "reduce",
    "reducing": "reduce",
    "reduces": "reduce",
    "lowered": "lower",
    "lowering": "lower",
    "lowers": "lower",
    "bumped": "bump",
    "bumping": "bump",
    "bumps": "bump",
    "disabled": "disable",
    "disabling": "disable",
    "disables": "disable",
    "enabled": "enable",
    "enabling": "enable",
    "enables": "enable",
    "retried": "retry",
    "retrying": "retry",
    "retries": "retry",
    "rotated": "rotate",
    "rotating": "rotate",
    "rotates": "rotate",
    "purged": "purge",
    "purging": "purge",
    "purges": "purge",
    "reloaded": "reload",
    "reloading": "reload",
    "reloads": "reload",
    "redeployed": "redeploy",
    "redeploying": "redeploy",
    "redeploys": "redeploy",
    "updated": "update",
    "updating": "update",
    "updates": "update",
    "patched": "patch",
    "patching": "patch",
    "patches": "patch",
    "reverted": "revert",
    "reverting": "revert",
    "reverts": "revert",
    "added": "add",
    "adding": "add",
    "adds": "add",
    "deleted": "delete",
    "deleting": "delete",
    "deletes": "delete",
    "removed": "remove",
    "removing": "remove",
    "removes": "remove",
    "moved": "move",
    "moving": "move",
    "moves": "move",
    "switched": "switch",
    "switching": "switch",
    "switches": "switch",
    "blocked": "block",
    "blocking": "block",
    "blocks": "block",
    "rejected": "reject",
    "rejecting": "reject",
    "rejects": "reject",
    "resynced": "resync",
    "resyncing": "resync",
    "resyncs": "resync",
    "regenerated": "regenerate",
    "regenerating": "regenerate",
    "regenerates": "regenerate",
    "asked": "ask",
    "asking": "ask",
    "asks": "ask",
    "wrapped": "wrap",
    "wrapping": "wrap",
    "wraps": "wrap",
    "restored": "restore",
    "restoring": "restore",
    "restores": "restore",
    "rebooted": "reboot",
    "rebooting": "reboot",
    "reboots": "reboot",
    "drained": "drain",
    "draining": "drain",
    "drains": "drain",
    "killed": "kill",
    "killing": "kill",
    "kills": "kill",
    "bounced": "bounce",
    "bouncing": "bounce",
    "bounces": "bounce",
    "capped": "cap",
    "capping": "cap",
    "caps": "cap",
}


def normalize_fix_tokens(text: str) -> list[str]:
    """Normalize text into canonical tokens for fix matching and deduplication."""
    raw = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    if not raw:
        return []
    for pattern, replacement in _PHRASE_REPLACEMENTS:
        raw = pattern.sub(replacement, raw)
    tokens: list[str] = []
    for tok in raw.split():
        if tok in _FILLER_WORDS:
            continue
        tokens.append(_TOKEN_CANON.get(tok, tok))
    return tokens


def normalize_fix(action: str) -> tuple[str, str]:
    """Return (canonical_key, display_label) for a remediation action."""
    cleaned = " ".join(_PAREN_NOTE_RE.sub("", action).strip().split())
    if not cleaned:
        cleaned = " ".join(action.strip().split())
    key = " ".join(normalize_fix_tokens(cleaned))
    return key, cleaned


class OutcomeLedger:
    """SQLite-backed outcome counter for incident remediations."""

    def __init__(self, db_path: str | Path = "data/ledger.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.execute("PRAGMA journal_mode=WAL;")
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
                        synced INTEGER NOT NULL DEFAULT 1,
                        payload_json TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                cols = {row["name"] for row in conn.execute("PRAGMA table_info(outcomes)").fetchall()}
                if "synced" not in cols:
                    conn.execute("ALTER TABLE outcomes ADD COLUMN synced INTEGER NOT NULL DEFAULT 1")
                if "payload_json" not in cols:
                    conn.execute("ALTER TABLE outcomes ADD COLUMN payload_json TEXT NOT NULL DEFAULT ''")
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
        synced: bool = True,
        payload_json: str = "",
    ) -> None:
        """Record an outcome idempotently by doc_key."""
        fix_key, fix_label = normalize_fix(action)
        if not fix_key:
            raise ValueError("action must contain alphanumeric characters to derive a fix_key.")
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO outcomes (doc_key, incident_id, service, fix_key, fix_label, worked, notes, synced, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(doc_key) DO UPDATE SET
                        incident_id = excluded.incident_id,
                        service = excluded.service,
                        fix_key = excluded.fix_key,
                        fix_label = excluded.fix_label,
                        worked = excluded.worked,
                        notes = excluded.notes,
                        synced = excluded.synced,
                        payload_json = excluded.payload_json
                    """,
                    (
                        doc_key,
                        incident_id,
                        service,
                        fix_key,
                        fix_label,
                        1 if worked else 0,
                        notes,
                        1 if synced else 0,
                        payload_json,
                    ),
                )

    def mark_synced(self, doc_key: str) -> None:
        """Mark an outcome row as synced to Hindsight."""
        with closing(self._connect()) as conn:
            with conn:
                conn.execute("UPDATE outcomes SET synced = 1 WHERE doc_key = ?", (doc_key,))

    def get_unsynced_outcomes(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return outcome rows not yet synced to Hindsight."""
        with closing(self._connect()) as conn:
            with conn:
                rows = conn.execute(
                    """
                    SELECT doc_key, incident_id, service, fix_key, fix_label, worked, notes, payload_json, created_at
                    FROM outcomes
                    WHERE synced = 0
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(row) for row in rows]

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
    def make_feedback_doc_id(
        service: str,
        alert: str,
        action: str,
        worked: bool,
        submitter: str = "",
    ) -> str:
        """Create a deterministic document ID for engineer feedback."""
        parts = f"{service}|{alert.strip()[:200]}|{action.strip()}|{int(worked)}"
        cleaned_submitter = submitter.strip().lower()
        if cleaned_submitter:
            parts = f"{parts}|{cleaned_submitter}"
        digest = hashlib.sha256(parts.encode("utf-8")).hexdigest()[:12]
        return f"FB-{digest}"

    def get_scoreboard(
        self,
        incident_ids: list[str] | None = None,
        memories: list[RecalledMemory] | None = None,
        limit: int = 10,
        service: str | None = None,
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
        if service:
            sql = f"""
                WITH matched_keys AS (
                    SELECT DISTINCT fix_key
                    FROM outcomes
                    WHERE incident_id IN ({placeholders}) AND service = ?
                )
                SELECT
                    MIN(o.fix_label) AS fix,
                    SUM(CASE WHEN o.worked = 1 THEN 1 ELSE 0 END) AS worked,
                    SUM(CASE WHEN o.worked = 0 THEN 1 ELSE 0 END) AS failed
                FROM outcomes o
                INNER JOIN matched_keys mk ON o.fix_key = mk.fix_key
                WHERE o.service = ?
                GROUP BY o.fix_key
                ORDER BY (worked + failed) DESC, worked DESC, fix ASC
                LIMIT ?
            """
            params: tuple[Any, ...] = (*id_list, service, service, limit)
        else:
            sql = f"""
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
            """
            params = (*id_list, limit)

        with closing(self._connect()) as conn:
            with conn:
                rows = conn.execute(sql, params).fetchall()

        return [
            ScoreboardEntry(fix=row["fix"], worked=int(row["worked"]), failed=int(row["failed"]))
            for row in rows
        ]
