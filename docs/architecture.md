# ServiceMate Architecture & Design (Task 1)

## 1(a) Service Description
- **Domain:** Appliance Repair Service Desk (**Group 115, Variant V08**)
- **Users:** Multi-member households sharing one family service account (e.g., `FAM-1001` with members Aarav and Meera), plus individual service requests across registered home appliances (Washing Machine, Split AC, Microwave Oven, Refrigerator, Dishwasher).
- **3 Core Capabilities:**
  1. Check appliance warranty coverage and calculate applicable service-plan visit fees (`check_warranty`).
  2. Check technician availability and book, reschedule, or cancel repair visits with explicit user confirmation (`check_technician_slots`, `book_technician_visit`, `reschedule_visit`, `cancel_visit`).
  3. Maintain persistent cross-session memory with **V08 Shared Family Account isolation** — sharing household address, plan, and bookings while keeping each member's personal preferences and history private (`MemoryStore`, `src/privacy.py`).
- **Hard Guardrails (What ServiceMate Must Never Do):**
  - Never claim a booking, cancellation, or update succeeded unless the corresponding tool returned `success=True` and `mutated_db=True`.
  - Never mutate the database without explicit user confirmation or create duplicate changes on repeated requests (`idempotency_keys`).
  - Never reveal or delete another family member's private preferences/history, never store personal preferences without asking consent, and never log PII in `logs/servicemate_runs.jsonl`.

## 1(b) Labeled System Architecture

```mermaid
flowchart TB
    UI["app_cli.py / app_ui.py<br/>(CLI & Streamlit UI)"] --> AG["src/react_agent.py<br/>ServiceMateAgent.handle_turn()"]
    AG --> PG["src/privacy.py<br/>detect_cross_member_probe()"]
    AG --> RT["src/router.py<br/>classify_pattern() / try_static_faq()"]
    AG --> ST["src/state.py<br/>StateStore (load_or_create / save)"]
    AG --> MEM["src/memory.py<br/>MemoryStore & apply_short_term_strategy()"]
    AG --> TB["src/token_budget.py<br/>fit_to_token_budget()"]
    TB --> LLM["src/llm_client.py<br/>LLMClient.generate() (Gemini / Groq / Mock)"]
    LLM --> VAL["src/validator.py<br/>validate_and_recover()"]
    VAL --> AG
    AG --> TL["src/tools.py<br/>ToolExecutor.execute()"]
    TL --> DB[("src/db.py -> data/servicemate.db<br/>SQLite: accounts, members, appliances,<br/>slots, visits, memories, checkpoints")]
    ST --> DB
    MEM --> DB
    LLM --> LOG["src/logger.py<br/>RunLogger (PII-scrubbed JSONL)"]
    TL --> LOG
    VAL --> LOG
```

### Design Choices & Rejected Alternatives
| Component | Chosen Design | Alternative Rejected | Rationale |
|---|---|---|---|
| **Orchestration** | Custom ReAct loop (`ServiceMateAgent._run_react_loop`) + static FAQ router | Heavy framework (LangGraph/CrewAI) or pure single-shot prompt | Full visibility into every `think -> act -> observe` step, deterministic confirmation gating, and custom checkpoint restart recovery. |
| **Database & Persistence** | Local `SQLite` (`data/servicemate.db`) | In-memory dicts or flat JSON files | ACID transactions, foreign keys, idempotency table, and atomic slot locking across program restarts. |
| **LLM Integration** | Direct REST client (`src/llm_client.py`) for Gemini + Groq + Mock | Vendor-locked single SDK | Zero dependency drift between Windows PC and BITS Prayogshala; clean multi-provider comparison (Task 5) and offline `pytest` verification. |
| **Memory Isolation (V08)** | Dual-scope SQL (`scope='shared'` vs `scope='private'` + `member_id`) | Single flat vector/text store per `account_id` | Prevents accidental private leakage between family members while keeping household address/plan shared. |

## 1(c) Pattern Selection by Request Type
| Customer Request Example | Chosen Pattern | Why This Pattern Fits |
|---|---|---|
| *"What are your technician working hours?"* | **Deterministic Router / Static FAQ** (`try_static_faq`) | Fixed policy text in DB; needs **no LLM agent loop** (0 LLM tokens, <5 ms). |
| *"Book a table at an Italian restaurant"* | **Lightweight Classifier / Refusal** | Single classification turn on fast tier cleanly refuses out-of-scope asks. |
| *"Check warranty on APP-102 and book a slot on 2026-11-16"* | **ReAct Agent Loop** | Multi-step dependent actions (`check_warranty -> check_technician_slots -> book_technician_visit` preview -> confirmation) + error adaptation if a slot is taken. |
| *"Cancel visit VIS-5002"* | **Router + Confirmation Gate** | Deterministic lookup + ownership check + mandatory human confirmation before DB mutation. |
