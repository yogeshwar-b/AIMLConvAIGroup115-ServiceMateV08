"""Simple single-shot linear baseline agent for Task 3(c) comparison against ReAct."""

from __future__ import annotations

from pathlib import Path

from src.config import PROJECT_ROOT, Settings, get_settings
from src.llm_client import LLMClient
from src.logger import RunLogger
from src.react_agent import AgentTurnResult
from src.schemas import ParsedTurn
from src.state import StateStore
from src.tools import ToolExecutor
from src.validator import validate_and_recover


class BaselineAgent:
    """Single-step router baseline (1 understand call -> at most 1 direct tool call -> no error adaptation)."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        provider: str | None = None,
        db_path: Path | None = None,
        log_path: Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db_path = db_path or self.settings.db_path
        self.logger = RunLogger(log_path or self.settings.log_path)
        self.llm = LLMClient(settings=self.settings, logger=self.logger, provider_override=provider)
        self.tools = ToolExecutor(db_path=self.db_path, logger=self.logger)
        self.state_store = StateStore(self.db_path)
        self._sys_prompt = (PROJECT_ROOT / "prompts" / "system_v2.txt").read_text(encoding="utf-8")

    def handle_turn(
        self,
        *,
        user_message: str,
        session_id: str,
        account_id: str,
        member_id: str,
        session_date: str = "2026-11-15",
        run_id: str = "baseline",
        experiment: str = "task3c_baseline",
    ) -> AgentTurnResult:
        state = self.state_store.load_or_create(
            session_id=session_id,
            account_id=account_id,
            member_id=member_id,
            session_date=session_date,
        )
        turn_id = (len(state.turns) // 2) + 1
        resp = self.llm.generate(
            system_prompt=self._sys_prompt,
            user_prompt=f"[CURRENT_USER_MESSAGE]\n{user_message}",
            temperature=0.0,
            max_output_tokens=self.settings.reserved_output_tokens,
            tier="primary",
            run_id=run_id,
            experiment=experiment,
            session_id=session_id,
            account_id=account_id,
            member_id=member_id,
            turn_id=turn_id,
            phase="baseline_understand",
            prompt_strategy="zero_shot",
        )
        val = validate_and_recover(raw_text=resp.text, schema_cls=ParsedTurn)
        if not val.ok or not isinstance(val.model, ParsedTurn):
            return AgentTurnResult(
                reply="Baseline could not parse request.",
                pattern_used="baseline",
                parsed_turn=None,
                total_input_tokens=resp.input_tokens,
                total_output_tokens=resp.output_tokens,
                validation_ok=False,
            )

        parsed = val.model
        tools_called: list[str] = []
        tool_results = []
        reply = parsed.reply_if_no_tool

        # Single direct dispatch without multi-step discovery or slot-error adaptation
        if parsed.intent == "check_warranty" and parsed.entities.appliance_id:
            r = self.tools.execute(
                tool_name="check_warranty",
                raw_args={"appliance_id": parsed.entities.appliance_id, "as_of_date": session_date},
                account_id=account_id,
                member_id=member_id,
                session_date=session_date,
                run_id=run_id,
                experiment=experiment,
                session_id=session_id,
                turn_id=turn_id,
            )
            tools_called.append("check_warranty")
            tool_results.append(r)
            reply = r.message
        elif parsed.intent == "check_slots":
            r = self.tools.execute(
                tool_name="check_technician_slots",
                raw_args={"preferred_date": parsed.entities.preferred_date},
                account_id=account_id,
                member_id=member_id,
                session_date=session_date,
                run_id=run_id,
                experiment=experiment,
                session_id=session_id,
                turn_id=turn_id,
            )
            tools_called.append("check_technician_slots")
            tool_results.append(r)
            reply = r.message
        elif parsed.intent == "book_visit":
            # Baseline attempts direct booking if slot_id+appliance_id present; fails on missing intermediate lookups
            if parsed.entities.appliance_id and parsed.entities.slot_id:
                r = self.tools.execute(
                    tool_name="book_technician_visit",
                    raw_args={
                        "appliance_id": parsed.entities.appliance_id,
                        "slot_id": parsed.entities.slot_id,
                        "issue_description": parsed.entities.issue_description or user_message[:80],
                        "confirm": False,
                    },
                    account_id=account_id,
                    member_id=member_id,
                    session_date=session_date,
                    run_id=run_id,
                    experiment=experiment,
                    session_id=session_id,
                    turn_id=turn_id,
                )
                tools_called.append("book_technician_visit")
                tool_results.append(r)
                reply = r.message
            else:
                reply = "Baseline cannot resolve multi-step bookings without exact appliance_id and slot_id."
        elif parsed.intent == "cancel_visit" and parsed.entities.visit_id:
            r = self.tools.execute(
                tool_name="cancel_visit",
                raw_args={"visit_id": parsed.entities.visit_id, "confirm": False},
                account_id=account_id,
                member_id=member_id,
                session_date=session_date,
                run_id=run_id,
                experiment=experiment,
                session_id=session_id,
                turn_id=turn_id,
            )
            tools_called.append("cancel_visit")
            tool_results.append(r)
            reply = r.message
        elif not reply:
            reply = "Baseline handled turn without multi-step tool loop."

        return AgentTurnResult(
            reply=reply,
            pattern_used="baseline",
            parsed_turn=parsed,
            tools_called=tools_called,
            tool_results=tool_results,
            total_input_tokens=resp.input_tokens,
            total_output_tokens=resp.output_tokens,
        )
