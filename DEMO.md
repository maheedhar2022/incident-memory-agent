# Incident Memory Agent — 3-Minute Demo & Submission Guide

> **Synthetic Data Disclosure:** The 30 historical incidents (`INC-001`–`INC-030` across `checkout-api`, `search`, `auth`, `worker`, and `billing`) in `data/incidents.json` and the 10 unseen evaluation alerts (`EVAL-001`–`EVAL-010`) in `data/eval.json` are synthetic scenarios created for evaluation and live demonstration. All diagnostic steps are **advisory only**—the agent never executes operational commands.

---

## Pre-Demo Preflight

Run the automated 2-pass verification before going live (uses an isolated temporary SQLite ledger and cleans up any test feedback documents from Hindsight Cloud):

```powershell
.\.venv\Scripts\python.exe scripts\demo_check.py
```

Start the FastAPI backend and Streamlit UI in two terminals:

```powershell
# Terminal 1
uvicorn app.main:app --reload

# Terminal 2
streamlit run ui.py
```

---

## 3-Minute Spoken Demo Script (6 Steps)

### 0:00 – 0:25 | Setup & Problem Statement (UI Overview)
- **Show:** Top health banner (`Hindsight connected`) and the single-screen **Incident Triage** tab.
- **Say:**
  > "During a 3 a.m. outage, teams repeat the same failed fixes—restarting pods or scaling replicas—because runbooks tell you what *might* work, not what *failed last time*. Incident Memory Agent pairs **Hindsight Cloud** with a **SQLite outcome ledger** and **Groq (`openai/gpt-oss-120b`)** so an on-call engineer sees past root causes, a red **Do Not Try** box of failed fixes, and exact worked/failed counts. It is strictly advisory and never runs commands."

### 0:25 – 0:55 | Step 1 & Step 2: Memory OFF vs Memory ON Side-by-Side (`checkout-api` DB Timeouts)
- **Click:** `"Sample 1: checkout-api DB timeouts"` -> `"Compare: Memory OFF vs ON"`.
- **Show:** Left column (`Memory OFF (Generic Baseline)` — `Made Without Memory`, `Cited IDs: None`, empty `Do Not Try` and scoreboard) vs. right column (`Memory ON (Hindsight + Ledger)` — cites `INC-001`, `INC-002`, `INC-003`, red `"DO NOT TRY (Failed Previously)"` warning against restarting pods/scaling replicas, read-only `pg_stat_activity` check first, and the SQLite **Fix Scoreboard**).
- **Say:**
  > "With Memory OFF, the LLM gives generic advice and zero history. With Memory ON, Hindsight recalls `INC-001`, `INC-002`, and `INC-003`—pointing straight to an unclosed-session DB pool leak, flagging pod restarts in the red **Do Not Try** box, and backing it up with exact SQLite worked/failed counts."

### 0:55 – 1:25 | Step 3: Honest Restraint on a Novel Incident (`ENOSPC` Disk Full)
- **Click:** `"Sample 3: novel disk-full alert"` -> `"Diagnose Alert"` (with `"Use Hindsight Memory"` ON).
- **Show:** `Confidence: LOW`, `Cited IDs: None`, `"No prior failed fixes flagged"`, and `likely_cause` explicitly stating no relevant past incident was recalled.
- **Say:**
  > "An agent that hallucinates history is worse than one with no memory. For a novel disk-full `ENOSPC` alert that has never occurred in our 30 incidents, Hindsight filters out low-relevance graph noise and our grounding check forces `confidence=low` and drops any unverified citations."

### 1:25 – 2:10 | Step 4: Live Learning Loop (`Record Outcome & Learn` -> `Re-diagnose with updated memory`)
- **Click:** `"Sample 1: checkout-api DB timeouts"` -> `"Diagnose Alert"`.
- **Fill `"Record Outcome & Learn"`:** Action taken (e.g., `"Flushed Redis session cache"`), Outcome `Failed`, Real root cause `"Unclosed DB sessions in retry handler"`, Notes `"Flushing Redis had no effect on Postgres QueuePool timeouts"`. Click `"Save Outcome to Hindsight & Ledger"`.
- **Click:** `"Re-diagnose with updated memory"` (right below the confirmation banner).
- **Show:** The refreshed diagnosis at the top now reflects the newly retained `FB-...` memory and updated SQLite **Fix Scoreboard** / **Do Not Try** warning.
- **Say:**
  > "When the engineer records that an action failed, it is written idempotently to SQLite and retained into Hindsight with a deterministic `FB-...` document ID. One click on **Re-diagnose with updated memory** immediately surfaces that new failure so the next responder doesn't repeat it."

### 2:10 – 2:40 | Step 5 & Step 6: Service Patterns (`Reflect`) & Blameless Post-Mortem
- **Switch to tab:** `"Service Patterns & Post-Mortem"`.
- **Click:** `"Reflect on Service Patterns"` for `checkout-api` (`GET /patterns/checkout-api`).
- **Enter actions & click:** `"Draft Post-Mortem"` (`POST /postmortem`).
- **Say:**
  > "Across incidents, Hindsight `reflect()` synthesizes recurring failure modes and ineffective fixes for `checkout-api`, and `/postmortem` drafts a blameless post-mortem from redacted alert data, operator actions, and recalled memories—degrading cleanly with a `Made Without Memory` warning if Hindsight is unreachable."

### 2:40 – 3:00 | Measured Impact (`scripts/evaluate.py`)
- **Mention:** Across the 10 unseen alerts in `data/eval.json`:
  - **Cause accuracy:** `88.9%` (Memory OFF) -> **`100.0%`** (Memory ON)
  - **Avoid-warning recall:** `0.0%` (Memory OFF) -> **`100.0%`** (Memory ON)
  - **Citation recall:** `0.0%` (Memory OFF) -> **`100.0%`** (Memory ON)
  - **Novel alert restraint:** `100.0%` (both OFF and ON)

---

## How Hindsight + SQLite Work Together

1. **Redaction & Untrusted-Data Boundaries (`app/redact.py`, `app/agent.py`):** API keys (`sk_`, `gsk_`, `hsk_`, `AKIA...`, `x-api-key`, Basic auth), bearer tokens, `key=value` secrets, emails, and IPv4 addresses are redacted *before* calling Hindsight or Groq. Alert text, operator actions, and recalled memories are wrapped in `<UNTRUSTED_*_DATA>` tags so injected instructions are treated strictly as data.
2. **Retain with Stable Document IDs (`scripts/seed.py`, `POST /feedback`):** Historical incidents (`INC-001`–`INC-030`) and engineer outcomes (`FB-<sha256[:12]>`) use deterministic `document_id`s with `update_mode="replace"` so reseeding or retrying never creates duplicate memories.
3. **Two-Pass Recall + Incident Ranking + Citation Grounding (`app/memory.py`, `app/agent.py`):**
   - Pass 1 filters `recall()` results by relevance (`min_semantic=0.72` or `min_keyword=8.0`) to eliminate unscored/low-score graph-tail noise and collects matched `incident_id`s.
   - Pass 2 preserves sibling facts (such as failed-fix and resolution facts) belonging to those already-matched `incident_id`s, while still returning `[]` for unrelated novel alerts.
   - `_select_diverse_memories()` ranks matched incidents by qualifying hit count and match strength and prioritizes failed-fix, root-cause, and resolution facts before symptom lines.
   - Any incident ID cited by the LLM that was not in the recalled set is stripped; if nothing relevant was recalled, `avoid` is cleared and `confidence` is forced to `low`.
4. **SQLite Outcome Ledger (`app/ledger.py`):** Exact `worked` and `failed` counts per normalized remediation action live in SQLite (`data/ledger.db`), never estimated by the LLM.
5. **Reflect (`GET /patterns/{service}`):** Hindsight `reflect()` tagged by service summarizes recurring root causes, failed fixes, and reliable remediations.

---

## Draft Submission Article / Social Post Outline

### Title Ideas
- *Why On-Call Agents Should Remember What Failed, Not Just What Worked*
- *Building an Incident Memory Agent with Hindsight Cloud, SQLite, and Groq*

### Article Outline
1. **Hook — The 3 a.m. Trap:** Why generic LLM triage suggests restarting pods or scaling workers even when three past post-mortems proved it fails (e.g., poison-pill OOMKill loops or unclosed DB sessions).
2. **Architecture — Separating Semantic Memory from Exact Counts:**
   - Hindsight Cloud (`retain`, `recall`, `reflect`) for semantic incident memory and cross-incident pattern synthesis.
   - SQLite Outcome Ledger for deterministic `worked` / `failed` scoreboard math (zero LLM hallucinated stats).
   - Redaction + `<UNTRUSTED_*_DATA>` isolation + read-only-first advisory guardrails.
3. **Key Engineering Lessons:**
   - *Sibling-fact recall:* Why per-fact score thresholds drop failed-fix lines (`INC-015` clock skew) and how two-pass incident-level recall fixes it without letting noise back in.
   - *Citation grounding & honest restraint:* Stripping unrecalled `INC-*` IDs and forcing `confidence=low` on novel `ENOSPC` alerts.
   - *Live feedback loop:* Recording `FB-*` outcomes so the very next diagnosis warns future responders.
4. **Results (10 Unseen Eval Alerts, Synthetic Dataset):**
   - Memory OFF vs Memory ON: Cause accuracy `88.9% -> 100.0%`, Avoid-warning recall `0.0% -> 100.0%`, Citation recall `0.0% -> 100.0%`, Novel restraint `100.0%`.
5. **Call to Action:** Link to repo, `DEMO.md`, and `scripts/demo_check.py`.

### Short Social Post Draft
> Generic on-call AI assistants forget what failed 20 minutes ago.
>
> We built **Incident Memory Agent** using **Hindsight Cloud** + **Groq (`openai/gpt-oss-120b`)** + **SQLite**:
> - Recalls similar past incidents & highlights failed fixes in a red **Do Not Try** box
> - Tracks exact `worked`/`failed` fix counts in SQLite (never LLM-invented)
> - Stays honest (`confidence=low`, 0 citations) on novel alerts like disk-full `ENOSPC`
> - Learns live from engineer feedback in one click
>
> On 10 unseen synthetic eval alerts: Memory OFF vs ON jumped Avoid Recall `0% -> 100%`, Citation Recall `0% -> 100%`, and Cause Accuracy `88.9% -> 100%`.
