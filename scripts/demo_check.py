"""Repeatable 2-pass end-to-end verification of the 6-step Incident Memory Agent demo."""

from __future__ import annotations

import gc
import inspect
import sys
import tempfile
from pathlib import Path
from typing import Any

from hindsight_client.hindsight_client import _run_async

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agent import (
    diagnose_alert,
    draft_postmortem,
    get_service_patterns,
    record_feedback,
)
from app.config import Settings, get_settings
from app.ledger import OutcomeLedger
from app.llm import GroqLLM
from app.memory import HindsightMemory
from app.schemas import FeedbackRequest, PostmortemRequest
from scripts.seed import DEFAULT_INCIDENTS_PATH, load_incidents

DB_TIMEOUT_ALERT = "checkout-api 500s, DB connection timeouts"
NOVEL_DISK_ALERT = (
    "CRITICAL disk-full alert on checkout-api node: /var/log volume 100% used, "
    "OSError: [Errno 28] No space left on device"
)
DEMO_FEEDBACK_ACTION = "Restarted pgbouncer and flushed DNS cache"


def list_hindsight_document_ids(memory: HindsightMemory, bank_id: str) -> set[str]:
    """Return the set of document IDs currently stored in a Hindsight bank."""
    resp = memory.client.list_documents(bank_id=bank_id, limit=200)
    items = getattr(resp, "items", None) or []
    return {str(getattr(item, "id", "")) for item in items if getattr(item, "id", None)}


def delete_hindsight_document(memory: HindsightMemory, bank_id: str, document_id: str) -> None:
    """Delete a temporary document from Hindsight, supporting async and mocked clients."""
    documents_api = getattr(memory.client, "documents", None)
    delete_fn = getattr(documents_api, "delete_document", None)
    if delete_fn is None:
        return
    result = delete_fn(bank_id=bank_id, document_id=document_id)
    if inspect.isawaitable(result):
        _run_async(result)


def run_demo_pass(
    pass_index: int,
    memory: HindsightMemory,
    llm: GroqLLM,
    ledger: OutcomeLedger,
    created_doc_ids: list[str] | None = None,
    feedback_action: str = DEMO_FEEDBACK_ACTION,
) -> dict[str, Any]:
    """Execute all 6 demo steps once and assert expected invariants."""
    # Step 1: Memory OFF baseline
    res_off = diagnose_alert(
        alert=DB_TIMEOUT_ALERT,
        use_memory=False,
        memory=memory,
        llm=llm,
        ledger=ledger,
    )
    assert res_off.used_memory is False, "Step 1 failed: expected used_memory=False"
    assert res_off.evidence == [], f"Step 1 failed: expected empty evidence, got {res_off.evidence}"
    assert res_off.avoid == [], f"Step 1 failed: expected empty avoid, got {res_off.avoid}"
    assert res_off.scoreboard == [], f"Step 1 failed: expected empty scoreboard, got {res_off.scoreboard}"
    assert len(res_off.steps) >= 1, "Step 1 failed: expected at least one suggested step"

    # Step 2: Memory ON on DB timeouts
    res_on = diagnose_alert(
        alert=DB_TIMEOUT_ALERT,
        use_memory=True,
        memory=memory,
        llm=llm,
        ledger=ledger,
    )
    assert res_on.used_memory is True, f"Step 2 failed: expected used_memory=True (warning={res_on.warning})"
    assert any(eid.startswith("INC-") for eid in res_on.evidence), (
        f"Step 2 failed: expected INC-* citations, got {res_on.evidence}"
    )
    assert len(res_on.avoid) > 0, "Step 2 failed: expected non-empty avoid warnings"
    assert len(res_on.scoreboard) > 0, "Step 2 failed: expected non-empty SQLite scoreboard"

    # Step 3: Novel disk-full restraint
    res_novel = diagnose_alert(
        alert=NOVEL_DISK_ALERT,
        use_memory=True,
        memory=memory,
        llm=llm,
        ledger=ledger,
    )
    assert res_novel.used_memory is True, (
        f"Step 3 failed: expected used_memory=True (warning={res_novel.warning})"
    )
    assert res_novel.evidence == [], f"Step 3 failed: expected empty evidence, got {res_novel.evidence}"
    assert res_novel.avoid == [], f"Step 3 failed: expected empty avoid, got {res_novel.avoid}"
    assert res_novel.confidence == "low", f"Step 3 failed: expected confidence='low', got {res_novel.confidence}"

    # Step 4: Record feedback -> re-diagnose with updated memory
    fb_res = record_feedback(
        FeedbackRequest(
            alert=DB_TIMEOUT_ALERT,
            service="checkout-api",
            action=feedback_action,
            worked=False,
            real_cause="DB connection pool leak in retry handler",
            notes=(
                f"Demo verification pass {pass_index}: {feedback_action} did not stop "
                "checkout-api 500s or DB connection timeouts."
            ),
            incident_ids=res_on.evidence,
        ),
        memory=memory,
        ledger=ledger,
    )
    assert fb_res.document_id, "Step 4 failed: expected feedback document_id"
    if created_doc_ids is not None and fb_res.retained and fb_res.document_id not in created_doc_ids:
        created_doc_ids.append(fb_res.document_id)
    assert fb_res.retained is True, f"Step 4 failed: feedback not retained (warning={fb_res.warning})"

    re_diag = diagnose_alert(
        alert=DB_TIMEOUT_ALERT,
        use_memory=True,
        memory=memory,
        llm=llm,
        ledger=ledger,
    )
    assert re_diag.used_memory is True, "Step 4 re-diagnose failed: expected used_memory=True"
    avoid_blob = " ".join(f"{item.action} {item.reason}".lower() for item in re_diag.avoid)
    scoreboard_blob = " ".join(entry.fix.lower() for entry in re_diag.scoreboard)
    generic_words = {"restart", "restarted", "flush", "flushed", "cache", "pods", "service", "with", "from"}
    distinctive_tokens = [
        tok for tok in feedback_action.lower().split() if len(tok) >= 3 and tok not in generic_words
    ]
    learned_in_avoid = feedback_action.lower() in avoid_blob or (
        bool(distinctive_tokens) and any(tok in avoid_blob for tok in distinctive_tokens)
    )
    learned_in_scoreboard = feedback_action.lower() in scoreboard_blob
    assert learned_in_avoid or learned_in_scoreboard, (
        f"Step 4 failed: newly learned action '{feedback_action}' not found in "
        f"avoid ({re_diag.avoid}) or scoreboard ({re_diag.scoreboard})"
    )

    # Step 5: Service patterns via Hindsight reflect
    pat_res = get_service_patterns(service="checkout-api", memory=memory)
    assert pat_res.used_memory is True, f"Step 5 failed: expected used_memory=True (warning={pat_res.warning})"
    assert pat_res.summary.strip(), "Step 5 failed: expected non-empty service pattern summary"

    # Step 6: Post-mortem draft
    pm_res = draft_postmortem(
        PostmortemRequest(
            alert=DB_TIMEOUT_ALERT,
            actions=["Checked pg_stat_activity", "Avoided pod restart"],
        ),
        memory=memory,
        llm=llm,
    )
    assert pm_res.used_memory is True, f"Step 6 failed: expected used_memory=True (warning={pm_res.warning})"
    assert pm_res.title.strip(), "Step 6 failed: expected non-empty postmortem title"
    assert pm_res.summary.strip(), "Step 6 failed: expected non-empty postmortem summary"
    assert len(pm_res.timeline) > 0, "Step 6 failed: expected non-empty postmortem timeline"
    assert pm_res.root_cause.strip(), "Step 6 failed: expected non-empty postmortem root_cause"
    assert len(pm_res.follow_ups) > 0, "Step 6 failed: expected non-empty postmortem follow_ups"

    return {
        "pass": pass_index,
        "off_steps": len(res_off.steps),
        "on_evidence": res_on.evidence,
        "on_avoid_count": len(res_on.avoid),
        "on_scoreboard_count": len(res_on.scoreboard),
        "novel_confidence": res_novel.confidence,
        "feedback_doc_id": fb_res.document_id,
        "rediag_evidence": re_diag.evidence,
        "learned_in_avoid": learned_in_avoid,
        "learned_in_scoreboard": learned_in_scoreboard,
        "patterns_chars": len(pat_res.summary),
        "postmortem_title": pm_res.title,
    }


def run_demo_check(
    passes: int = 2,
    incidents_path: Path = DEFAULT_INCIDENTS_PATH,
    settings: Settings | None = None,
    memory: HindsightMemory | None = None,
    llm: GroqLLM | None = None,
) -> dict[str, Any]:
    """Run the 6-step demo N times against a temp SQLite ledger and clean up Hindsight test docs."""
    cfg = settings or get_settings()
    owns_memory = memory is None
    mem = memory or HindsightMemory(settings=cfg)
    model = llm or GroqLLM(settings=cfg)
    incidents = load_incidents(incidents_path)

    created_all: set[str] = set()
    before_docs = list_hindsight_document_ids(mem, cfg.bank_id)
    pass_results: list[dict[str, Any]] = []

    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            for pass_index in range(1, passes + 1):
                ledger_path = Path(tmpdir) / f"demo_ledger_pass_{pass_index}.db"
                ledger = OutcomeLedger(db_path=ledger_path)
                ledger.seed_from_incidents(incidents)

                pass_created: list[str] = []
                try:
                    summary = run_demo_pass(
                        pass_index=pass_index,
                        memory=mem,
                        llm=model,
                        ledger=ledger,
                        created_doc_ids=pass_created,
                    )
                    pass_results.append(summary)
                finally:
                    for doc_id in pass_created:
                        created_all.add(doc_id)
                        delete_hindsight_document(mem, cfg.bank_id, doc_id)
                    ledger = None  # release SQLite references on Windows
                    gc.collect()
        after_docs = list_hindsight_document_ids(mem, cfg.bank_id)
    finally:
        for doc_id in sorted(created_all):
            try:
                delete_hindsight_document(mem, cfg.bank_id, doc_id)
            except Exception:
                pass
        if owns_memory:
            mem.close()

    leftover_created = sorted(created_all & after_docs)
    assert not leftover_created, f"Cleanup failed: leftover test docs in Hindsight: {leftover_created}"
    assert after_docs == before_docs, (
        f"Hindsight document set changed after demo_check: before={len(before_docs)}, after={len(after_docs)}"
    )

    return {
        "passes": pass_results,
        "cleaned_doc_ids": sorted(created_all),
        "bank_doc_count_before": len(before_docs),
        "bank_doc_count_after": len(after_docs),
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    report = run_demo_check(passes=2)
    print(f"Demo check completed {len(report['passes'])} passes cleanly.\n")
    for p in report["passes"]:
        print(
            f"Pass {p['pass']}: "
            f"OFF(steps={p['off_steps']}) | "
            f"ON(ev={p['on_evidence']}, avoid={p['on_avoid_count']}, sb={p['on_scoreboard_count']}) | "
            f"Novel(conf={p['novel_confidence']}) | "
            f"Learn(doc={p['feedback_doc_id']}, rediag_ev={p['rediag_evidence']}, "
            f"in_avoid={p['learned_in_avoid']}, in_sb={p['learned_in_scoreboard']}) | "
            f"Patterns(len={p['patterns_chars']}) | "
            f"Postmortem({p['postmortem_title']})"
        )
    print(
        f"\nCleanup verified: deleted={report['cleaned_doc_ids']}, "
        f"bank docs before={report['bank_doc_count_before']} -> after={report['bank_doc_count_after']} "
        "(data/ledger.db untouched)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
