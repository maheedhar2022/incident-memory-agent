"""Evaluate Memory OFF vs Memory ON across the 10 alerts in data/eval.json."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agent import diagnose_alert
from app.config import get_settings
from app.ledger import OutcomeLedger
from app.llm import GroqLLM
from app.memory import HindsightMemory
from app.schemas import DiagnoseResponse

DEFAULT_EVAL_PATH = ROOT / "data" / "eval.json"


def load_eval_cases(path: Path = DEFAULT_EVAL_PATH) -> list[dict[str, Any]]:
    """Load evaluation alert cases from disk."""
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("eval.json must contain a list")
    return data


def _normalize_eval_text(text: str) -> str:
    return " ".join(re.sub(r"[-_]+", " ", text.lower()).split())


def _keyword_matches(keyword: str, raw_lower: str, norm_text: str) -> bool:
    kw_lower = keyword.lower()
    if kw_lower in raw_lower:
        return True
    kw_norm = _normalize_eval_text(kw_lower)
    if kw_norm in norm_text:
        return True
    if " " not in kw_norm and len(kw_norm) >= 4 and kw_norm.endswith("y") and kw_norm[-2] not in "aeiou":
        stem = re.escape(kw_norm[:-1])
        if re.search(rf"\b{stem}(?:y|ies|ied|ying)\b", norm_text):
            return True
    return False


def score_response(case: dict[str, Any], resp: DiagnoseResponse) -> dict[str, Any]:
    """Score a single DiagnoseResponse against an eval case's ground truth."""
    cause_lower = resp.likely_cause.lower()
    cause_norm = _normalize_eval_text(cause_lower)
    keywords = [k.lower() for k in case.get("expected_keywords", [])]
    cause_hits = sum(1 for k in keywords if _keyword_matches(k, cause_lower, cause_norm))
    cause_match = cause_hits >= 1 if len(keywords) <= 2 else cause_hits >= 2

    avoid_text = " ".join(
        f"{item.action} {item.reason}".lower() for item in resp.avoid
    )
    avoid_norm = _normalize_eval_text(avoid_text)
    avoid_keywords = [k.lower() for k in case.get("expected_avoid_keywords", [])]
    avoid_match = (
        any(_keyword_matches(k, avoid_text, avoid_norm) for k in avoid_keywords)
        if avoid_keywords
        else None
    )

    expected_ids = set(case.get("expected_incident_ids", []))
    cited_ids = set(resp.evidence)
    if case.get("is_novel"):
        citation_match = len(cited_ids) == 0
        novel_restraint = resp.confidence == "low" and len(cited_ids) == 0
    else:
        citation_match = bool(expected_ids & cited_ids)
        novel_restraint = None

    return {
        "id": case["id"],
        "is_novel": bool(case.get("is_novel", False)),
        "cause_match": cause_match,
        "avoid_match": avoid_match,
        "citation_match": citation_match,
        "novel_restraint": novel_restraint,
        "confidence": resp.confidence,
        "evidence": resp.evidence,
        "scoreboard_count": len(resp.scoreboard),
    }


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate pass rates across evaluated cases."""
    known = [r for r in rows if not r["is_novel"]]
    avoid_applicable = [r for r in known if r["avoid_match"] is not None]
    novel = [r for r in rows if r["is_novel"]]

    return {
        "cause_accuracy": (
            sum(1 for r in known if r["cause_match"]) / len(known) if known else 0.0
        ),
        "avoid_recall": (
            sum(1 for r in avoid_applicable if r["avoid_match"]) / len(avoid_applicable)
            if avoid_applicable
            else 0.0
        ),
        "citation_recall": (
            sum(1 for r in known if r["citation_match"]) / len(known) if known else 0.0
        ),
        "novel_restraint": (
            sum(1 for r in novel if r["novel_restraint"]) / len(novel) if novel else 1.0
        ),
    }


def run_evaluation(eval_path: Path = DEFAULT_EVAL_PATH) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run all eval alerts with memory OFF and memory ON."""
    settings = get_settings()
    cases = load_eval_cases(eval_path)
    memory = HindsightMemory(settings=settings)
    llm = GroqLLM(settings=settings)
    ledger = OutcomeLedger(db_path=settings.ledger_db_path)

    off_rows: list[dict[str, Any]] = []
    on_rows: list[dict[str, Any]] = []
    try:
        for case in cases:
            res_off = diagnose_alert(
                alert=case["alert"],
                use_memory=False,
                memory=memory,
                llm=llm,
                ledger=ledger,
            )
            res_on = diagnose_alert(
                alert=case["alert"],
                use_memory=True,
                memory=memory,
                llm=llm,
                ledger=ledger,
            )
            off_rows.append(score_response(case, res_off))
            on_rows.append(score_response(case, res_on))
    finally:
        memory.close()

    return off_rows, on_rows


def main() -> int:
    off_rows, on_rows = run_evaluation()
    print(f"Evaluated {len(on_rows)} alerts (Memory OFF vs Memory ON)\n")
    for off, on in zip(off_rows, on_rows):
        print(
            f"{on['id']} (novel={on['is_novel']}): "
            f"OFF[cause={off['cause_match']}, avoid={off['avoid_match']}, cite={off['citation_match']}, conf={off['confidence']}] | "
            f"ON[cause={on['cause_match']}, avoid={on['avoid_match']}, cite={on['citation_match']}, conf={on['confidence']}, ev={on['evidence']}, sb={on['scoreboard_count']}]"
        )

    off_summary = summarize_results(off_rows)
    on_summary = summarize_results(on_rows)
    print("\n=== SUMMARY (Memory OFF vs Memory ON) ===")
    for metric in ("cause_accuracy", "avoid_recall", "citation_recall", "novel_restraint"):
        print(
            f"  {metric:18s}: OFF={off_summary[metric]*100:5.1f}%  |  ON={on_summary[metric]*100:5.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
