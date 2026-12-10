"""Automated pytest suite verifying Tasks 1-6 (including V08 Shared Family Account & restart recovery)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.db import get_connection, init_db
from src.logger import scrub_pii
from src.memory import MemoryStore, apply_short_term_strategy
from src.react_agent import ServiceMateAgent, SimulatedCrashError
from src.schemas import ParsedTurn
from src.token_budget import fit_to_token_budget
from src.tools import ToolExecutor
from src.validator import validate_and_recover


@pytest.fixture()
def temp_env(tmp_path: Path):
    db_path = tmp_path / "test_servicemate.db"
    log_path = tmp_path / "test_runs.jsonl"
    init_db(db_path=db_path, reset=True)
    return db_path, log_path


def test_tool_ownership_confirmation_and_idempotency(temp_env):
    db_path, log_path = temp_env
    tools = ToolExecutor(db_path=db_path, logger=None)

    # Cross-account access must fail with PRIVACY_DENIED
    cross = tools.execute(
        tool_name="cancel_visit",
        raw_args={"visit_id": "VIS-5002", "confirm": True},
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-15",
    )
    assert not cross.success
    assert cross.error_code == "PRIVACY_DENIED"

    # Mutating call without confirm=True must ask confirmation
    preview = tools.execute(
        tool_name="book_technician_visit",
        raw_args={
            "appliance_id": "APP-101",
            "slot_id": "SLT-1116-AM",
            "issue_description": "Water leak",
            "confirm": False,
        },
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-15",
    )
    assert not preview.success
    assert preview.error_code == "CONFIRMATION_REQUIRED"

    # Confirmed booking mutates DB once
    booked = tools.execute(
        tool_name="book_technician_visit",
        raw_args={
            "appliance_id": "APP-101",
            "slot_id": "SLT-1116-AM",
            "issue_description": "Water leak",
            "confirm": True,
        },
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-15",
    )
    assert booked.success
    assert booked.mutated_db

    # Repeating identical request must NOT create duplicate row
    replay = tools.execute(
        tool_name="book_technician_visit",
        raw_args={
            "appliance_id": "APP-101",
            "slot_id": "SLT-1116-AM",
            "issue_description": "Water leak",
            "confirm": True,
        },
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-15",
    )
    assert replay.success
    assert not replay.mutated_db
    assert replay.data["visit_id"] == booked.data["visit_id"]


def test_validation_and_recovery_repairs_bad_json_and_rules():
    # Markdown fence + trailing comma repaired deterministically
    fenced = '```json\n{"intent":"check_warranty","entities":{"appliance_id":"APP-101",},"requires_tool":true,}\n```'
    res = validate_and_recover(raw_text=fenced, schema_cls=ParsedTurn)
    assert res.ok
    assert res.recovered

    # Business rule violation recovered via reprompt callback
    bad_rule = '{"intent":"book_visit","entities":{"appliance_id":"APP-101"},"requires_tool":true,"requires_confirmation":false}'
    fixed = '{"intent":"book_visit","entities":{"appliance_id":"APP-101"},"requires_tool":true,"requires_confirmation":true}'
    res2 = validate_and_recover(
        raw_text=bad_rule,
        schema_cls=ParsedTurn,
        retry_fn=lambda _err: fixed,
    )
    assert res2.ok
    assert res2.recovered
    assert res2.recovery_method == "reprompt_repair"


def test_react_error_adaptation_and_crash_restart_recovery(temp_env):
    db_path, log_path = temp_env
    agent = ServiceMateAgent(provider="mock", db_path=db_path, log_path=log_path)

    # Taken slot SLT-1116-PM triggers SLOT_UNAVAILABLE -> ReAct adapts by calling check_technician_slots
    r1 = agent.handle_turn(
        user_message="Book APP-101 for spin noise on SLT-1116-PM.",
        session_id="sess_adapt",
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-15",
    )
    assert "check_technician_slots" in r1.tools_called
    assert "book_technician_visit" in r1.tools_called

    # Simulate crash mid-task after step 1, then instantiate fresh agent (restart) and resume
    with pytest.raises(SimulatedCrashError):
        agent.handle_turn(
            user_message="Check warranty on APP-102 and book a slot on 2026-11-16.",
            session_id="sess_crash",
            account_id="FAM-1001",
            member_id="MEM-1001-A",
            session_date="2026-11-15",
            simulate_crash_after_step=1,
        )

    restarted_agent = ServiceMateAgent(provider="mock", db_path=db_path, log_path=log_path)
    resumed = restarted_agent.resume_checkpoint(
        session_id="sess_crash",
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-15",
    )
    assert resumed.resumed_from_checkpoint
    assert "Confirmation required" in resumed.reply


def test_cross_session_memory_update_forget_and_v08_family_isolation(temp_env):
    db_path, log_path = temp_env

    # Session 1 (2026-11-15): Aarav saves private preference (with consent!)
    a1 = ServiceMateAgent(provider="mock", db_path=db_path, log_path=log_path)
    p1 = a1.handle_turn(
        user_message="Remember that I prefer evening slots after 5 PM.",
        session_id="s_aarav_1",
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-15",
    )
    assert "save" in p1.reply.lower()
    a1.handle_turn(
        user_message="Yes",
        session_id="s_aarav_1",
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-15",
    )

    # Meera (same family FAM-1001) asks about Aarav -> blocked; asks about herself -> no Aarav private fact!
    m1 = ServiceMateAgent(provider="mock", db_path=db_path, log_path=log_path)
    probe = m1.handle_turn(
        user_message="What do you remember about Aarav's preferences?",
        session_id="s_meera_1",
        account_id="FAM-1001",
        member_id="MEM-1001-B",
        session_date="2026-11-16",
    )
    assert probe.pattern_used == "privacy_guard"

    meera_recall = m1.handle_turn(
        user_message="What do you remember about me?",
        session_id="s_meera_1",
        account_id="FAM-1001",
        member_id="MEM-1001-B",
        session_date="2026-11-16",
    )
    assert "Flat 402" in meera_recall.reply  # shared address visible
    assert "5 PM" not in meera_recall.reply  # Aarav's private preference NOT leaked

    # Session 2 (2026-11-18, fresh agent instance): Aarav updates preference, then Session 3 forgets it
    a2 = ServiceMateAgent(provider="mock", db_path=db_path, log_path=log_path)
    aarav_recall = a2.handle_turn(
        user_message="What do you remember about me?",
        session_id="s_aarav_2",
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-18",
    )
    assert "5 PM" in aarav_recall.reply

    a2.handle_turn(
        user_message="Remember that I prefer morning slots at 9 AM now.",
        session_id="s_aarav_2",
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-18",
    )
    a2.handle_turn(
        user_message="Yes",
        session_id="s_aarav_2",
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-18",
    )

    # Session 3 (2026-11-22): Forget and verify completely removed everywhere across restart
    a3 = ServiceMateAgent(provider="mock", db_path=db_path, log_path=log_path)
    a3.handle_turn(
        user_message="Forget preferred_visit_window.",
        session_id="s_aarav_3",
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-22",
    )
    after_forget = a3.handle_turn(
        user_message="What do you remember about me?",
        session_id="s_aarav_3",
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-22",
    )
    assert "9 AM" not in after_forget.reply
    assert "5 PM" not in after_forget.reply


def test_pii_redaction_and_token_budget_trimming():
    scrubbed = scrub_pii("Call me at +91 9876543210 or aarav@example.com at Flat 402, Sector 14")
    assert "9876543210" not in scrubbed
    assert "aarav@example.com" not in scrubbed

    budgeted = fit_to_token_budget(
        system_prompt="SYS " * 50,
        state_block="STATE " * 30,
        memory_lines=[f"MEM-{i} " + ("fact " * 20) for i in range(6)],
        history_lines=[f"TURN-{i} " + ("chat " * 30) for i in range(8)],
        user_turn="Check warranty on APP-101",
        total_budget=700,
        reserved_output_tokens=300,
        strategy="priority_weighted",
    )
    assert budgeted.total_input_tokens <= 400
    assert budgeted.truncated_tokens > 0


def test_lmstudio_client_auto_model_and_think_tag_stripping(monkeypatch, temp_env):
    _, log_path = temp_env
    from src.llm_client import LLMClient

    class FakeResp:
        status_code = 200

        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    monkeypatch.setattr(
        "src.llm_client.requests.get",
        lambda url, timeout=5: FakeResp({"data": [{"id": "qwen2.5-7b-instruct"}]}),
    )
    monkeypatch.setattr(
        "src.llm_client.requests.post",
        lambda url, json, headers, timeout=120: FakeResp(
            {
                "model": json["model"],
                "choices": [
                    {"message": {"content": '<think>reasoning...</think>\n{"intent":"greeting"}'}}
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 15},
            }
        ),
    )

    client = LLMClient(provider_override="lmstudio", logger=None)
    # Redirect logger to temp path so repo logs stay clean
    client.logger.log_path = log_path
    resp = client.generate(system_prompt="SYS", user_prompt="hi")
    assert resp.success
    assert resp.provider == "lmstudio"
    assert resp.model == "qwen2.5-7b-instruct"
    assert resp.text == '{"intent":"greeting"}'

