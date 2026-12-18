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
- **`app/redact.py`**: Redacts API keys (`sk_`, `gsk_`, `hsk_`, `AKIA...`), bearer tokens, `key=value` secrets, email addresses, and IPv4 addresses before retaining to Hindsight or calling Groq.
- **`app/memory.py`**: Isolates all `hindsight-client` calls (`get_version`, `create_bank`, `retain`, `recall`, `reflect`).
- **`app/ledger.py`**: SQLite outcome ledger (`data/ledger.db`) for exact `worked` and `failed` counts per remediation action. Scoreboard numbers always come from SQLite, never from the LLM.
- **`app/llm.py`**: Groq client via the `openai` SDK (`https://api.groq.com/openai/v1`, `openai/gpt-oss-120b`) with Pydantic JSON validation, one repair retry on invalid output, and rate-limit backoff.
- **`app/agent.py`**: Orchestrates diagnosis, prompt-injection data boundaries (`<UNTRUSTED_ALERT_DATA>`, `<UNTRUSTED_MEMORY_DATA>`), citation grounding, low-confidence handling for novel alerts, Hindsight-down graceful fallback, feedback recording, service pattern reflection, and post-mortem drafting.

---

## How Hindsight Is Used

1. **Retain (`scripts/seed.py`, `POST /feedback`)**
   - Incidents (`INC-001`–`INC-030`) and engineer feedback (`FB-<hash>`) are retained into Hindsight Cloud using **stable `document_id`s** and `update_mode="replace"` so reseeding adds zero duplicates.
   - Records are tagged by service (`checkout-api`, `search`, `auth`, `worker`, `billing`) and incident ID.
2. **Recall (`POST /diagnose`, `POST /postmortem`)**
   - Queries Hindsight for relevant past incidents and filters low-relevance / unscored graph-tail noise (`min_semantic=0.72`, `min_keyword=8.0`).
   - Any incident ID cited by the LLM that was **not** recalled is dropped. If nothing relevant is recalled (e.g., a novel disk-full `ENOSPC` alert), confidence is forced to `low` and `avoid` is cleared so no history is invented.
   - `use_memory=false` skips both Hindsight recall and SQLite ledger lookups.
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
| `GET` | `/health` | Check Hindsight Cloud connectivity and Groq config |
| `POST` | `/diagnose` | Diagnose an alert (`{alert, use_memory}`) |
| `POST` | `/feedback` | Record worked/failed action to Hindsight & SQLite ledger |
| `GET` | `/patterns/{service}` | Summarize recurring patterns via Hindsight `reflect` |
| `POST` | `/postmortem` | Draft a blameless post-mortem (`{alert, actions}`) |

---

## Measured Evaluation (`scripts/evaluate.py`)

Evaluated across 10 unseen synthetic alerts in `data/eval.json` (9 matching historical incident patterns across all 5 services + 1 novel disk-full alert `EVAL-010`):

| Metric | Memory OFF | Memory ON (Hindsight + Ledger) |
|---|---:|---:|
| Cause accuracy (9 known alerts) | 88.9% | 100.0% |
| Avoid-warning recall (failed fixes) | 0.0% | 100.0% |
| Citation recall (recalled incident IDs) | 0.0% | 100.0% |
| Novel alert restraint (`EVAL-010` disk-full) | 100.0% | 100.0% |

---

## Multi-Agent Collaboration (Band Desktop)

This repository includes [AGENTS.md](AGENTS.md) (master specification) and [BAND.md](BAND.md) (Planner, Builder, and Reviewer co-working prompts for Band Desktop rooms).

---

## Limitations
- **Synthetic dataset:** The 30 historical incidents and 10 evaluation alerts are synthetic scenarios designed to test repeated causes and look-alike symptoms.
- **No command execution:** Diagnostic steps are advisory only; an engineer must verify and run any operational action.
- **Regex-based redaction:** `app/redact.py` catches standard prefixed keys, bearer tokens, `key=value` secrets, emails, and IPv4 addresses, but custom secret formats or arbitrary PII in free text require additional rules.
- **Sequential evaluation & Hindsight latency:** `scripts/seed.py` and `scripts/evaluate.py` call Hindsight and Groq sequentially; when Hindsight is unreachable, endpoints degrade gracefully with a warning and mark outputs as made without memory.
