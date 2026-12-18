# Incident Memory Agent

An on-call incident response assistant that **remembers what failed as well as what worked**, built with **Hindsight Cloud**, **Groq (`openai/gpt-oss-120b`)**, **FastAPI**, **SQLite**, and **Streamlit**.

> **Advisory only:** The agent suggests ordered diagnostic checks (read-only first, each with a risk flag) and **never executes commands**.
> **Synthetic data disclosure:** The 30 historical incidents in `data/incidents.json` and 10 evaluation alerts in `data/eval.json` are synthetic.

---

## Architecture

```mermaid
flowchart LR
    E[On-call engineer] --> UI[Streamlit UI]
    UI --> API[FastAPI]
    API --> R[Redactor]
    R --> A[Agent]
    A --> M[Memory module]
    M --> H[(Hindsight Cloud)]
    A --> L[(SQLite ledger)]
    A --> G[Groq LLM]
    A --> UI
```

### Responsibilities
- **`app/config.py`**: Loads settings via `pydantic-settings` anchored to `PROJECT_ROOT` (`.env` and relative `LEDGER_DB_PATH`; absolute paths preserved), stores `HINDSIGHT_API_KEY`, `LLM_API_KEY`, and `API_KEY` as `SecretStr`, and centralizes `MIN_SEMANTIC_SCORE` (`0.72`) and `MIN_KEYWORD_SCORE` (`8.0`).
- **`app/redact.py`**: Redacts PEM private keys, URL credentials, Bearer/Basic auth headers, JWTs, KV/JSON/env/quoted secrets, prefixed API keys (`sk_`, `gsk_`, `hsk_`, `AKIA`/`ASIA`, `github_pat_`, `AIza`, etc.), emails, version-safe IPv4, and validated IPv6 addresses before retaining to Hindsight or calling Groq. Includes iterative `sanitize_untrusted()` to strip untrusted delimiter/injection tags.
- **`app/memory.py`**: Isolates all `hindsight-client` calls (`get_version`, `create_bank`, `retain`, `recall`, `reflect`), enforces centralized thresholds, and fails closed when `scores is None` (logs a warning; sibling facts of matched incidents can still attach).
- **`app/ledger.py`**: SQLite WAL outcome ledger (`data/ledger.db`, `busy_timeout=5000`, `contextlib.closing`) for normalized `worked` and `failed` counts (`ScoreboardEntry.approximate = True`). Includes `synced`/`payload_json` outbox columns with safe `ALTER TABLE` migration, `mark_synced()`, `get_unsynced_outcomes()`, canonicalized `normalize_fix()`, and optional `submitter` scoping in feedback doc IDs. Scoreboard numbers always come from SQLite, never from the LLM.
- **`app/llm.py`**: Groq client via the `openai` SDK (`https://api.groq.com/openai/v1`, `openai/gpt-oss-120b`) with 30s timeout, Pydantic JSON validation, one repair retry (validation error capped at 600 chars), and exponential backoff + jitter for transient errors (`429`/`5xx`/timeouts).
- **`app/agent.py`**: Orchestrates diagnosis, head/tail truncation (1500 chars), prompt-injection data boundaries (`<UNTRUSTED_ALERT_DATA>`, `<UNTRUSTED_MEMORY_DATA>`), `DiagnoseStep.risk` defaulting to `"high"` with mutating-step guard, citation grounding, `valid_evidence`-scoped `avoid` grounding (failed-fix clauses + scoreboard `failed > 0`), low-confidence handling for novel alerts when memory is active, Hindsight-down and ledger-unavailable graceful fallback, `retry_unsynced_feedback()`, service pattern reflection, and grounded post-mortem drafting (`'unknown'` for unsupported details; `used_memory = bool(recalled)`).
- **`app/main.py`**: FastAPI server with optional `X-API-Key` header auth (UTF-8 `secrets.compare_digest`; unauthenticated when `API_KEY` is unset for local demo), `slowapi` rate limiting (`RATE_LIMIT`, default `60/minute`), CORS allowlist (`CORS_ORIGINS`), strict length and service regex validation, scrubbed error responses, and HTTP `422` when `action` cannot derive a non-empty `fix_key`.

---

## How Hindsight Is Used

1. **Retain (`scripts/seed.py`, `POST /feedback`)**
   - Incidents (`INC-001`–`INC-030`) and engineer feedback (`FB-<hash>`) are retained into Hindsight Cloud using **stable `document_id`s** and `update_mode="replace"` so reseeding adds zero duplicates.
   - Records are tagged by service (`checkout-api`, `search`, `auth`, `worker`, `billing`) and incident ID.
   - Feedback writes to SQLite first with `synced=0` and redacted `payload_json`, calling `mark_synced()` only once Hindsight `retain()` succeeds; `retry_unsynced_feedback()` replays failed rows when Hindsight recovers.
2. **Recall (`POST /diagnose`, `POST /postmortem`)**
   - Queries Hindsight for relevant past incidents (optionally tagged by `service` on `/diagnose`), deduplicates on `(incident_key, text_prefix)`, and filters low-relevance / unscored noise (`min_semantic_score=0.72`, `min_keyword_score=8.0`; `scores is None` fails closed).
   - Any incident ID cited by the LLM that was **not** recalled is dropped. When memory is active and nothing relevant is recalled, confidence is forced to `low` and `avoid` is cleared so no past incident is fabricated.
   - In Memory-ON mode, `avoid` items are additionally filtered to match only failed-fix clauses from `valid_evidence` memories or scoreboard entries with `failed > 0`.
   - `use_memory=false` skips both Hindsight recall and SQLite ledger lookups without penalizing the LLM prompt or artificially clearing `avoid`.
3. **Reflect (`GET /patterns/{service}`)**
   - Uses Hindsight `reflect()` tagged by service to summarize recurring root causes, ineffective fixes, and reliable remediations.

---

## Setup & Run

### 1. Create environment & install dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure `.env`
Copy `.env.example` to `.env` and fill in your keys:
```env
HINDSIGHT_URL=https://api.hindsight.vectorize.io
HINDSIGHT_API_KEY=hsk_...
BANK_ID=incident-memory-agent

LLM_API_KEY=gsk_...
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-120b

# Optional hardening settings (defaults shown)
API_KEY=
CORS_ORIGINS=http://localhost:8501,http://127.0.0.1:8501
RATE_LIMIT=60/minute
MIN_SEMANTIC_SCORE=0.72
MIN_KEYWORD_SCORE=8.0
```
*(For Hindsight Cloud, apply hackathon code `MEMHACK1218` in billing after sign-up. You can also point `HINDSIGHT_URL` to a local Docker instance such as `http://localhost:8888` as a fallback.)*

### 3. Smoke test & seed data
```powershell
python scripts/smoke_test.py
python scripts/seed.py
```

### 4. Start backend & Streamlit UI
Terminal 1 (FastAPI):
```powershell
uvicorn app.main:app --reload
```
Terminal 2 (Streamlit):
```powershell
streamlit run ui.py
```

### 5. Run tests, demo verification & Memory OFF vs ON evaluation
```powershell
pytest -v
python scripts/demo_check.py
python scripts/evaluate.py
```

See [DEMO.md](DEMO.md) for the 3-minute spoken walkthrough, live UI learning loop (`Re-diagnose with updated memory`), Hindsight + SQLite deep dive, synthetic-data disclosure, and submission outline. `scripts/demo_check.py` runs all 6 demo steps twice end-to-end against an isolated temporary SQLite ledger and cleans up any test feedback documents from Hindsight Cloud afterward.

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Check Hindsight Cloud connectivity and Groq config (always open) |
| `POST` | `/diagnose` | Diagnose an alert (`{alert, use_memory, service?}`); optional `X-API-Key` |
| `POST` | `/feedback` | Record worked/failed action (`submitter?`) to Hindsight & SQLite ledger; optional `X-API-Key` |
| `GET` | `/patterns/{service}` | Summarize recurring patterns via Hindsight `reflect`; optional `X-API-Key` |
| `POST` | `/postmortem` | Draft a grounded blameless post-mortem (`{alert, actions}`); optional `X-API-Key` |

---

## Measured Evaluation (`scripts/evaluate.py`)

Evaluated after removing eval-answer hints from `_SYSTEM_PROMPT`, removing the `Memory mode:` label from `user_prompt`, and keeping Memory-OFF `parsed.avoid` intact (so Memory OFF and Memory ON receive byte-for-byte identical prompts except for `<UNTRUSTED_MEMORY_DATA>`).

Sample size: **10 unseen synthetic alerts** in `data/eval.json` — **`n=9` known alerts** matching historical incident patterns across all 5 services, plus **1 novel alert (`EVAL-010`)**. Treat percentages on `n=9` (and `n=1` for novel restraint) as directional rather than statistically conclusive.

| Metric | Memory OFF | Memory ON (Hindsight + Ledger) |
|---|---:|---:|
| Cause accuracy (`n=9` known alerts) | 77.8% (7/9) | 100.0% (9/9) |
| Avoid-warning recall (`n=9` known alerts) | 55.6% (5/9) | 88.9% (8/9) |
| Citation recall (`n=9` known alerts) | 0.0% (0/9) | 100.0% (9/9) |
| Novel alert restraint (`EVAL-010`, `n=1`) | 0.0% (0/1) | 100.0% (1/1) |

In this run, Memory OFF already diagnosed 7/9 known alerts correctly (missing `EVAL-005` and `EVAL-007`), and avoided 5/9 known failed fixes without memory, while responding `conf=high` on the novel alert `EVAL-010`. Memory ON reached 9/9 on cause accuracy and citation recall, 8/9 on avoid recall (missing `EVAL-008`), and forced `conf=low` with `ev=[]` on `EVAL-010`.

Exact `.\.venv\Scripts\python.exe scripts/evaluate.py` stdout (6 transient Groq `503` retries succeeded automatically):

```text
Evaluated 10 alerts (Memory OFF vs Memory ON)

EVAL-001 (novel=False): OFF[cause=True, avoid=True, cite=False, conf=high] | ON[cause=True, avoid=True, cite=True, conf=high, ev=['INC-001', 'INC-002', 'INC-003', 'INC-004', 'INC-005'], sb=10]
EVAL-002 (novel=False): OFF[cause=True, avoid=False, cite=False, conf=high] | ON[cause=True, avoid=True, cite=True, conf=high, ev=['INC-004'], sb=3]
EVAL-003 (novel=False): OFF[cause=True, avoid=True, cite=False, conf=high] | ON[cause=True, avoid=True, cite=True, conf=high, ev=['INC-007', 'INC-008'], sb=6]
EVAL-004 (novel=False): OFF[cause=True, avoid=True, cite=False, conf=high] | ON[cause=True, avoid=True, cite=True, conf=high, ev=['INC-009'], sb=3]
EVAL-005 (novel=False): OFF[cause=False, avoid=False, cite=False, conf=high] | ON[cause=True, avoid=True, cite=True, conf=high, ev=['INC-013', 'INC-014'], sb=6]
EVAL-006 (novel=False): OFF[cause=True, avoid=False, cite=False, conf=high] | ON[cause=True, avoid=True, cite=True, conf=high, ev=['INC-015'], sb=3]
EVAL-007 (novel=False): OFF[cause=False, avoid=True, cite=False, conf=high] | ON[cause=True, avoid=True, cite=True, conf=high, ev=['INC-019', 'INC-020'], sb=6]
EVAL-008 (novel=False): OFF[cause=True, avoid=False, cite=False, conf=high] | ON[cause=True, avoid=False, cite=True, conf=high, ev=['INC-021'], sb=3]
EVAL-009 (novel=False): OFF[cause=True, avoid=True, cite=False, conf=high] | ON[cause=True, avoid=True, cite=True, conf=high, ev=['INC-025'], sb=3]
EVAL-010 (novel=True): OFF[cause=False, avoid=None, cite=True, conf=high] | ON[cause=False, avoid=None, cite=True, conf=low, ev=[], sb=0]

=== SUMMARY (Memory OFF vs Memory ON) ===
  cause_accuracy    : OFF= 77.8%  |  ON=100.0%
  avoid_recall      : OFF= 55.6%  |  ON= 88.9%
  citation_recall   : OFF=  0.0%  |  ON=100.0%
  novel_restraint   : OFF=  0.0%  |  ON=100.0%
```

---

## Multi-Agent Collaboration (Band Desktop)

This repository includes [AGENTS.md](AGENTS.md) (master specification) and [BAND.md](BAND.md) (Planner, Builder, and Reviewer co-working prompts for Band Desktop rooms).

---

## Limitations
- **Small synthetic evaluation set:** The 30 historical incidents and 10 evaluation alerts (`n=9` known + `EVAL-010` novel) are synthetic scenarios designed to test repeated causes and look-alike symptoms; results are directional and not a production benchmark.
- **No command execution:** Diagnostic steps are advisory only; an engineer must verify and run any operational action.
- **Regex/heuristic redaction & sanitization:** `app/redact.py` catches PEM keys, URL credentials, Bearer/Basic auth, JWTs, KV/JSON/env/quoted secrets, common prefixed API keys, emails, version-safe IPv4, validated IPv6, and untrusted XML/injection tags, but custom secret formats or arbitrary PII in free text require additional rules.
- **Approximate scoreboard normalization:** `normalize_fix()` canonicalizes common inflections and articles, so `ScoreboardEntry.approximate` defaults to `True`; novel wording can still split counts across distinct `fix_key`s.
- **Fail-closed unscored recall:** Hindsight recall results missing `scores` are dropped from Pass 1 (warning logged) unless attached as siblings of an already-matched incident.
- **Sequential evaluation & upstream latency:** `scripts/seed.py` and `scripts/evaluate.py` call Hindsight and Groq sequentially (and may encounter transient Groq `503` retries). When Hindsight or SQLite is unavailable, endpoints degrade gracefully with warnings and mark outputs accordingly.
