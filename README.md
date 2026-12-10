# ServiceMate — Appliance Repair Conversational Agent (Group 115 • Variant V08)

**Course:** AIMLCZG521 Conversational AI — Group Assignment 1  
**Variant:** `V08` — **Domain:** Appliance Repair Service | **Special Challenge:** Shared Family Account  

ServiceMate is a tool-using, ReAct-driven conversational service desk agent backed by SQLite, strict code-level validation, idempotent mutations, cross-session persistent memory, PII-scrubbed logging, and strict shared-vs-private family account isolation.

## Project Structure
```text
AIMLConvAIGroup115-ServiceMateV08/
├── app_cli.py                      # Interactive CLI (supports --account, --member, --date, --show-trace)
├── app_ui.py                       # Streamlit demo UI for live walkthroughs & screenshots
├── requirements.txt                # Python dependencies
├── .env.example                    # Placeholder API key config (copy to .env)
├── prompts/
│   ├── system_v1.txt               # Baseline system prompt (Task 2a)
│   ├── system_v2.txt               # Improved system prompt with strict schema & safety rules (Task 2a)
│   ├── few_shot_examples.txt       # Few-shot + CoT examples (Task 2b)
│   └── react_prompt.txt            # ReAct loop reasoning prompt (Task 3b)
├── data/
│   └── test_cases.json             # 36 synthetic test cases across all required categories
├── src/
│   ├── config.py                   # Settings & model pricing metadata
│   ├── schemas.py                  # Pydantic schemas (ParsedTurn, ReActStepOutput, MemoryItem, State)
│   ├── db.py                       # SQLite schema & synthetic seed data
│   ├── privacy.py                  # V08 shared vs private family isolation & truthful recall
│   ├── tools.py                    # Validated read/write/memory tools + idempotency + confirmation gate
│   ├── state.py                    # External ConversationState persistence across restarts
│   ├── memory.py                   # Short-term strategies + ranked long-term & episodic memory
│   ├── token_budget.py             # Context budget allocation & FIFO vs priority-weighted trimming
│   ├── llm_client.py               # Gemini, Groq, LM Studio (local GPU) & Mock client + rate limiter
│   ├── validator.py                # JSON repair, business-rule checks & reprompt recovery
│   ├── router.py                   # Pattern classifier & 0-token static FAQ cache
│   ├── react_agent.py              # Custom ReAct loop + crash/restart checkpoint recovery
│   ├── baseline_agent.py           # Linear single-step baseline for Task 3c comparison
│   └── logger.py                   # PII-scrubbed JSONL telemetry logger
├── scripts/
│   ├── run_experiments.py          # Automated evaluation runner for Tasks 1-6 (mock or live)
│   └── generate_report_tables.py   # Audits logs/servicemate_runs.jsonl -> Markdown tables
├── tests/
│   └── test_servicemate.py         # Automated pytest suite
├── logs/
│   ├── servicemate_runs.jsonl      # Unedited raw LLM & tool call log from final evaluation
│   └── experiment_summary.json     # Aggregated Task 1-6 evaluation metrics
└── docs/
    ├── architecture.md             # Labeled Mermaid diagram, design rationale, pattern selection
    └── test_plan.md                # Justification for the 36 synthetic test cases
```

## Setup & Reproduction
```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS / BITS Prayogshala:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API keys (copy placeholder file and edit .env)
cp .env.example .env
```

## Running Tests & Experiments
```bash
# Run unit & integration tests (offline, zero API cost)
python -m pytest -v

# Run full experiment suite in offline mock mode (sanity check)
python scripts/run_experiments.py --mode mock --reset-log

# Run full experiment suite using local LM Studio GPU + Gemini (or Groq) as 2nd LLM
python scripts/run_experiments.py --mode live --primary-provider lmstudio --secondary-provider gemini --reset-log

# Or run using Groq + Gemini Free APIs
python scripts/run_experiments.py --mode live --primary-provider groq --secondary-provider gemini --reset-log

# Generate Markdown audit tables directly from logs/servicemate_runs.jsonl
python scripts/generate_report_tables.py
```

## Interactive CLI & Streamlit UI
```bash
# Reset DB and start Session 1 as Aarav (FAM-1001) on 2026-11-15
python app_cli.py --reset-db --account FAM-1001 --member MEM-1001-A --date 2026-11-15 --show-trace

# Restart on a later date as Meera (same family FAM-1001) to test V08 privacy & shared facts
python app_cli.py --account FAM-1001 --member MEM-1001-B --date 2026-11-18 --session cli_meera --show-trace

# Launch Streamlit UI
streamlit run app_ui.py
```
