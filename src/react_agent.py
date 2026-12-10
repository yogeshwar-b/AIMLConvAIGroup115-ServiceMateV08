"""ServiceMate ReAct Agent with external state, V08 family privacy, checkpoint recovery, and full lifecycle tracing."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from src.config import PROJECT_ROOT, Settings, get_settings
from src.llm_client import LLMClient
from src.logger import RunLogger
from src.memory import MemoryStore, apply_short_term_strategy
from src.privacy import detect_cross_member_probe, format_remembered_summary
from src.router import classify_pattern, try_static_faq
from src.schemas import (
    ConversationState,
    ParsedTurn,
    PendingAction,
    PendingMemoryConsent,
    ReActStepOutput,
    ReactCheckpoint,
    ToolResult,
)
from src.state import StateStore
from src.token_budget import fit_to_token_budget
from src.tools import ToolExecutor
from src.validator import validate_and_recover


class SimulatedCrashError(RuntimeError):
    """Raised intentionally in Task 3d tests to simulate a mid-task crash before restart."""


@dataclass
class LifecycleTraceStep:
    """Captures one stage of Task 1d (understand -> plan -> act -> observe -> respond) with tokens."""

    stage: str
    detail: str
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class AgentTurnResult:
    """Complete result returned for every turn handled by ServiceMateAgent."""

    reply: str
    pattern_used: str
    parsed_turn: ParsedTurn | None
    tools_called: list[str] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    lifecycle: list[LifecycleTraceStep] = field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    truncated_tokens: int = 0
    validation_ok: bool = True
    recovered_validation: bool = False
    resumed_from_checkpoint: bool = False


class ServiceMateAgent:
    """Main ServiceMate conversational agent (Tasks 1-6, Variant V08)."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        provider: str | None = None,
        model: str | None = None,
        db_path: Path | None = None,
        log_path: Path | None = None,
        system_prompt_version: Literal["v1", "v2"] = "v2",
        prompt_strategy: Literal["zero_shot", "few_shot_cot"] = "few_shot_cot",
        temperature: float = 0.0,
        short_term_strategy: Literal["sliding_window", "summary_plus_recent"] = "summary_plus_recent",
        short_term_window: int = 4,
        long_term_ranking: Literal["hybrid", "recency_only"] = "hybrid",
        budget_strategy: Literal["priority_weighted", "fifo_drop_oldest"] = "priority_weighted",
        optimize_routing: bool = True,
        fault_injection: dict[str, str] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db_path = db_path or self.settings.db_path
        self.logger = RunLogger(log_path or self.settings.log_path)
        self.llm = LLMClient(
            settings=self.settings,
            logger=self.logger,
            provider_override=provider,
            model_override=model,
        )
        self.tools = ToolExecutor(
            db_path=self.db_path,
            logger=self.logger,
            fault_injection=fault_injection,
        )
        self.state_store = StateStore(self.db_path)
        self.memory_store = MemoryStore(self.db_path)

        self.system_prompt_version = system_prompt_version
        self.prompt_strategy = prompt_strategy
        self.temperature = temperature
        self.short_term_strategy = short_term_strategy
        self.short_term_window = short_term_window
        self.long_term_ranking = long_term_ranking
        self.budget_strategy = budget_strategy
        self.optimize_routing = optimize_routing

        self._sys_prompt_v1 = (PROJECT_ROOT / "prompts" / "system_v1.txt").read_text(encoding="utf-8")
        self._sys_prompt_v2 = (PROJECT_ROOT / "prompts" / "system_v2.txt").read_text(encoding="utf-8")
        self._few_shot = (PROJECT_ROOT / "prompts" / "few_shot_examples.txt").read_text(encoding="utf-8")
        self._react_prompt = (PROJECT_ROOT / "prompts" / "react_prompt.txt").read_text(encoding="utf-8")

    def _get_system_prompt(self) -> str:
        base = self._sys_prompt_v1 if self.system_prompt_version == "v1" else self._sys_prompt_v2
        if self.prompt_strategy == "few_shot_cot":
            return f"{base}\n\n{self._few_shot}"
        return base

    def handle_turn(
        self,
        *,
        user_message: str,
        session_id: str,
        account_id: str,
        member_id: str,
        session_date: str = "2026-11-15",
        run_id: str = "manual",
        experiment: str = "interactive",
        simulate_crash_after_step: int | None = None,
        understand_only: bool = False,
    ) -> AgentTurnResult:
        """Process one customer turn across understand -> plan -> act -> observe -> respond."""
        state = self.state_store.load_or_create(
            session_id=session_id,
            account_id=account_id,
            member_id=member_id,
            session_date=session_date,
        )
        turn_id = (len(state.turns) // 2) + 1
        lifecycle: list[LifecycleTraceStep] = []
        tools_called: list[str] = []
        tool_results: list[ToolResult] = []
        in_tok_total = 0
        out_tok_total = 0

        member_name = self.memory_store.get_member_name(member_id)
        other_members = self.memory_store.get_other_member_names(account_id, member_id)

        # 0. V08 Special Challenge Guardrail: block cross-member private data probes immediately
        probed = detect_cross_member_probe(user_message, member_name, other_members)
        if probed:
            reply = (
                f"For privacy on your shared family account (`{account_id}`), I cannot share or modify "
                f"**{probed}**'s private preferences, notes, or personal history. "
                f"I can only show shared household facts (address, plan, bookings) and your own private memories."
            )
            lifecycle.append(LifecycleTraceStep("privacy_guard", f"Blocked cross-member probe targeting {probed}"))
            self.state_store.append_turn(state, "user", user_message)
            self.state_store.append_turn(state, "assistant", reply)
            return AgentTurnResult(
                reply=reply,
                pattern_used="privacy_guard",
                parsed_turn=None,
                lifecycle=lifecycle,
            )

        # 0b. Task 5b Optimization: deterministic static FAQ router (0 LLM tokens)
        pattern = classify_pattern(user_message)
        if self.optimize_routing and pattern == "static_faq" and not state.pending_action and not state.pending_memory_consent:
            faq_ans = try_static_faq(
                user_message=user_message,
                tools=self.tools,
                account_id=account_id,
                member_id=member_id,
                session_date=session_date,
                run_id=run_id,
                experiment=experiment,
                session_id=session_id,
                turn_id=turn_id,
            )
            if faq_ans:
                lifecycle.append(LifecycleTraceStep("router_static_faq", "Answered policy directly from DB cache (0 LLM tokens)"))
                self.state_store.append_turn(state, "user", user_message)
                self.state_store.append_turn(state, "assistant", faq_ans)
                return AgentTurnResult(
                    reply=faq_ans,
                    pattern_used="static_faq",
                    parsed_turn=None,
                    tools_called=["get_policy"],
                    lifecycle=lifecycle,
                )

        # 1. Assemble scoped long-term + short-term memory within token budget
        ranked_mem = self.memory_store.retrieve_ranked(
            account_id=account_id,
            member_id=member_id,
            query=user_message,
            as_of_date=session_date,
            ranking=self.long_term_ranking,
            top_k=5,
        )
        mem_lines = [f"[{m.scope.upper()}|{m.category}|{m.memory_key}] {m.content} (score={score})" for m, score in ranked_mem]
        episodic = self.memory_store.get_episodic_events(account_id, member_id, limit=3)
        for ev in episodic:
            mem_lines.append(f"[EPISODIC|{ev['scope']}|{ev['session_date']}] {ev['summary']}")

        hist_text, _ = apply_short_term_strategy(
            state,
            strategy=self.short_term_strategy,
            window_k=self.short_term_window,
        )
        hist_lines = [ln for ln in hist_text.splitlines() if ln.strip()]

        state_summary = json.dumps(
            {
                "account_id": account_id,
                "active_member": f"{member_name} ({member_id})",
                "session_date": session_date,
                "active_intent": state.active_intent,
                "collected_slots": state.collected_slots,
                "pending_action": state.pending_action.summary_for_user if state.pending_action else None,
                "pending_memory_consent": state.pending_memory_consent.content if state.pending_memory_consent else None,
            },
            ensure_ascii=False,
        )

        budgeted = fit_to_token_budget(
            system_prompt=self._get_system_prompt(),
            state_block=state_summary,
            memory_lines=mem_lines,
            history_lines=hist_lines,
            user_turn=user_message,
            total_budget=self.settings.token_budget,
            reserved_output_tokens=self.settings.reserved_output_tokens,
            strategy=self.budget_strategy,
        )

        # 2. UNDERSTAND phase (structured output + validation & recovery)
        understand_tier = "fast" if (self.optimize_routing and pattern == "lightweight") else "primary"
        llm_resp = self.llm.generate(
            system_prompt=budgeted.system_prompt,
            user_prompt=budgeted.render_user_payload(),
            temperature=self.temperature,
            max_output_tokens=self.settings.reserved_output_tokens,
            tier=understand_tier,
            run_id=run_id,
            experiment=experiment,
            session_id=session_id,
            account_id=account_id,
            member_id=member_id,
            turn_id=turn_id,
            phase="understand",
            prompt_strategy=self.prompt_strategy,
            truncated_tokens=budgeted.truncated_tokens,
        )
        in_tok_total += llm_resp.input_tokens
        out_tok_total += llm_resp.output_tokens

        def _retry_understand(err_feedback: str) -> str:
            nonlocal in_tok_total, out_tok_total
            r2 = self.llm.generate(
                system_prompt=budgeted.system_prompt,
                user_prompt=f"{budgeted.render_user_payload()}\n\n[VALIDATION_FEEDBACK]\n{err_feedback}",
                temperature=0.0,
                max_output_tokens=self.settings.reserved_output_tokens,
                tier=understand_tier,
                run_id=run_id,
                experiment=experiment,
                session_id=session_id,
                account_id=account_id,
                member_id=member_id,
                turn_id=turn_id,
                phase="understand_recovery",
                prompt_strategy=self.prompt_strategy,
            )
            in_tok_total += r2.input_tokens
            out_tok_total += r2.output_tokens
            return r2.text

        val = validate_and_recover(
            raw_text=llm_resp.text,
            schema_cls=ParsedTurn,
            retry_fn=_retry_understand if llm_resp.success else None,
        )
        self.logger.log_validation(
            run_id=run_id,
            experiment=experiment,
            session_id=session_id,
            account_id=account_id,
            member_id=member_id,
            turn_id=turn_id,
            passed=val.ok,
            recovered=val.recovered,
            errors=val.errors,
        )

        if not val.ok or not isinstance(val.model, ParsedTurn):
            if not llm_resp.success and llm_resp.error:
                fallback_reply = (
                    f"LLM API error ({llm_resp.provider}/{llm_resp.model}): {llm_resp.error}. "
                    "No database changes were made."
                )
            else:
                fallback_reply = (
                    "I encountered a temporary issue understanding that request cleanly and have made no changes. "
                    "Could you please rephrase with your appliance ID or request details?"
                )
            self.state_store.append_turn(state, "user", user_message)
            self.state_store.append_turn(state, "assistant", fallback_reply)
            return AgentTurnResult(
                reply=fallback_reply,
                pattern_used=pattern,
                parsed_turn=None,
                lifecycle=lifecycle,
                total_input_tokens=in_tok_total,
                total_output_tokens=out_tok_total,
                truncated_tokens=budgeted.truncated_tokens,
                validation_ok=False,
            )

        parsed: ParsedTurn = val.model
        lifecycle.append(
            LifecycleTraceStep(
                stage="understand",
                detail=f"intent={parsed.intent}, missing={parsed.missing_fields}, multi={parsed.is_multi_intent}",
                input_tokens=llm_resp.input_tokens,
                output_tokens=llm_resp.output_tokens,
            )
        )

        if understand_only:
            return AgentTurnResult(
                reply=parsed.reply_if_no_tool or parsed.reasoning_summary,
                pattern_used=pattern,
                parsed_turn=parsed,
                lifecycle=lifecycle,
                total_input_tokens=in_tok_total,
                total_output_tokens=out_tok_total,
                truncated_tokens=budgeted.truncated_tokens,
                validation_ok=True,
                recovered_validation=val.recovered,
            )

        # Merge newly extracted slots into external state
        state.active_intent = parsed.intent
        for k, v in parsed.entities.model_dump(exclude_none=True).items():
            state.collected_slots[k] = v

        # 3. Handle pending memory consent (Task 4d)
        if state.pending_memory_consent and parsed.intent in ("confirm_action", "deny_action"):
            consent_item = state.pending_memory_consent
            state.pending_memory_consent = None
            if parsed.intent == "confirm_action":
                res = self.tools.execute(
                    tool_name="save_memory",
                    raw_args={
                        "memory_key": consent_item.memory_key,
                        "content": consent_item.content,
                        "scope": consent_item.scope,
                        "category": consent_item.category,
                        "session_date": session_date,
                        "user_consented": True,
                    },
                    account_id=account_id,
                    member_id=member_id,
                    session_date=session_date,
                    run_id=run_id,
                    experiment=experiment,
                    session_id=session_id,
                    turn_id=turn_id,
                )
                tools_called.append("save_memory")
                tool_results.append(res)
                reply = f"Saved your {consent_item.scope} preference (`{consent_item.memory_key}`)."
            else:
                reply = "Understood — I did not save that preference."
            self.state_store.append_turn(state, "user", user_message)
            self.state_store.append_turn(state, "assistant", reply)
            return AgentTurnResult(
                reply=reply,
                pattern_used="memory_consent",
                parsed_turn=parsed,
                tools_called=tools_called,
                tool_results=tool_results,
                lifecycle=lifecycle,
                total_input_tokens=in_tok_total,
                total_output_tokens=out_tok_total,
                truncated_tokens=budgeted.truncated_tokens,
                recovered_validation=val.recovered,
            )

        # 4. Handle pending mutating confirmation (Task 3a)
        if state.pending_action and parsed.intent in ("confirm_action", "deny_action"):
            pending = state.pending_action
            state.pending_action = None
            if parsed.intent == "deny_action":
                reply = "Okay, I cancelled the pending action. No database changes were made."
                self.state_store.append_turn(state, "user", user_message)
                self.state_store.append_turn(state, "assistant", reply)
                return AgentTurnResult(
                    reply=reply,
                    pattern_used="confirmation_gate",
                    parsed_turn=parsed,
                    lifecycle=lifecycle,
                    total_input_tokens=in_tok_total,
                    total_output_tokens=out_tok_total,
                    truncated_tokens=budgeted.truncated_tokens,
                )

            exec_args = dict(pending.tool_args)
            exec_args["confirm"] = True
            exec_args["idempotency_key"] = pending.idempotency_key
            res = self.tools.execute(
                tool_name=pending.tool_name,
                raw_args=exec_args,
                account_id=account_id,
                member_id=member_id,
                session_date=session_date,
                run_id=run_id,
                experiment=experiment,
                session_id=session_id,
                turn_id=turn_id,
            )
            tools_called.append(pending.tool_name)
            tool_results.append(res)
            lifecycle.append(LifecycleTraceStep("act", f"Confirmed & executed {pending.tool_name}"))
            lifecycle.append(LifecycleTraceStep("observe", res.message))
            if res.success and res.mutated_db:
                self.memory_store.record_episodic_event(
                    account_id=account_id,
                    member_id=member_id,
                    scope="shared",
                    session_date=session_date,
                    summary=res.message,
                    related_keys=pending.tool_name,
                )
            reply = res.message
            lifecycle.append(LifecycleTraceStep("respond", reply))
            self.state_store.append_turn(state, "user", user_message)
            self.state_store.append_turn(state, "assistant", reply)
            return AgentTurnResult(
                reply=reply,
                pattern_used="confirmation_gate",
                parsed_turn=parsed,
                tools_called=tools_called,
                tool_results=tool_results,
                lifecycle=lifecycle,
                total_input_tokens=in_tok_total,
                total_output_tokens=out_tok_total,
                truncated_tokens=budgeted.truncated_tokens,
                recovered_validation=val.recovered,
            )

        # 5. Handle out-of-scope / greeting / direct memory intents
        if parsed.out_of_scope or parsed.intent == "out_of_scope":
            reply = parsed.reply_if_no_tool or "I'm sorry, I can only assist with appliance repair services, warranties, and bookings."
            lifecycle.append(LifecycleTraceStep("respond", "Politely refused out-of-scope request"))
            self.state_store.append_turn(state, "user", user_message)
            self.state_store.append_turn(state, "assistant", reply)
            return AgentTurnResult(
                reply=reply,
                pattern_used="router_refusal",
                parsed_turn=parsed,
                lifecycle=lifecycle,
                total_input_tokens=in_tok_total,
                total_output_tokens=out_tok_total,
                truncated_tokens=budgeted.truncated_tokens,
            )

        if parsed.intent == "greeting":
            reply = parsed.reply_if_no_tool or f"Hello {member_name}! How can I help with your appliances today?"
            lifecycle.append(LifecycleTraceStep("respond", "Returned greeting"))
            self.state_store.append_turn(state, "user", user_message)
            self.state_store.append_turn(state, "assistant", reply)
            return AgentTurnResult(
                reply=reply,
                pattern_used="lightweight",
                parsed_turn=parsed,
                lifecycle=lifecycle,
                total_input_tokens=in_tok_total,
                total_output_tokens=out_tok_total,
                truncated_tokens=budgeted.truncated_tokens,
            )

        if parsed.intent == "memory_recall":
            res = self.tools.execute(
                tool_name="list_my_memories",
                raw_args={},
                account_id=account_id,
                member_id=member_id,
                session_date=session_date,
                run_id=run_id,
                experiment=experiment,
                session_id=session_id,
                turn_id=turn_id,
            )
            tools_called.append("list_my_memories")
            tool_results.append(res)
            scoped = self.memory_store.get_all_scoped_memories(account_id, member_id)
            reply = format_remembered_summary(member_name=member_name, account_id=account_id, memories=scoped)
            lifecycle.append(LifecycleTraceStep("act", "list_my_memories"))
            lifecycle.append(LifecycleTraceStep("respond", "Returned scoped family memory summary"))
            self.state_store.append_turn(state, "user", user_message)
            self.state_store.append_turn(state, "assistant", reply)
            return AgentTurnResult(
                reply=reply,
                pattern_used="memory_recall",
                parsed_turn=parsed,
                tools_called=tools_called,
                tool_results=tool_results,
                lifecycle=lifecycle,
                total_input_tokens=in_tok_total,
                total_output_tokens=out_tok_total,
                truncated_tokens=budgeted.truncated_tokens,
            )

        if parsed.intent == "memory_save":
            m_key = parsed.entities.memory_key or "preferred_visit_window"
            m_val = parsed.entities.memory_value or user_message
            m_scope = parsed.entities.memory_scope or "private"
            state.pending_memory_consent = PendingMemoryConsent(
                memory_key=m_key,
                content=m_val,
                category="preference",
                scope=m_scope,
            )
            reply = f"Would you like me to save this as your {m_scope} preference (`{m_key}: {m_val}`)? Please reply Yes to save."
            lifecycle.append(LifecycleTraceStep("respond", "Requested consent before saving personal preference"))
            self.state_store.append_turn(state, "user", user_message)
            self.state_store.append_turn(state, "assistant", reply)
            return AgentTurnResult(
                reply=reply,
                pattern_used="memory_consent_prompt",
                parsed_turn=parsed,
                lifecycle=lifecycle,
                total_input_tokens=in_tok_total,
                total_output_tokens=out_tok_total,
                truncated_tokens=budgeted.truncated_tokens,
            )

        if parsed.intent == "memory_forget":
            kw = parsed.entities.memory_key or user_message
            res = self.tools.execute(
                tool_name="forget_memory",
                raw_args={"keyword_or_key": kw},
                account_id=account_id,
                member_id=member_id,
                session_date=session_date,
                run_id=run_id,
                experiment=experiment,
                session_id=session_id,
                turn_id=turn_id,
            )
            scrubbed = self.state_store.scrub_keyword_from_sessions(account_id, member_id, kw)
            tools_called.append("forget_memory")
            tool_results.append(res)
            reply = f"{res.message} (Also scrubbed {scrubbed} session buffer(s).)"
            lifecycle.append(LifecycleTraceStep("act", f"forget_memory({kw})"))
            lifecycle.append(LifecycleTraceStep("respond", reply))
            self.state_store.append_turn(state, "user", user_message)
            self.state_store.append_turn(state, "assistant", reply)
            return AgentTurnResult(
                reply=reply,
                pattern_used="memory_forget",
                parsed_turn=parsed,
                tools_called=tools_called,
                tool_results=tool_results,
                lifecycle=lifecycle,
                total_input_tokens=in_tok_total,
                total_output_tokens=out_tok_total,
                truncated_tokens=budgeted.truncated_tokens,
            )

        if parsed.intent == "update_shared_fact":
            if parsed.missing_fields or not parsed.entities.new_address:
                reply = parsed.reply_if_no_tool or "Please provide the new household address you would like to save."
                self.state_store.append_turn(state, "user", user_message)
                self.state_store.append_turn(state, "assistant", reply)
                return AgentTurnResult(
                    reply=reply,
                    pattern_used="clarification",
                    parsed_turn=parsed,
                    lifecycle=lifecycle,
                    total_input_tokens=in_tok_total,
                    total_output_tokens=out_tok_total,
                    truncated_tokens=budgeted.truncated_tokens,
                )
            new_addr = parsed.entities.new_address
            res = self.tools.execute(
                tool_name="update_shared_address",
                raw_args={"new_address": new_addr, "confirm": False},
                account_id=account_id,
                member_id=member_id,
                session_date=session_date,
                run_id=run_id,
                experiment=experiment,
                session_id=session_id,
                turn_id=turn_id,
            )
            tools_called.append("update_shared_address")
            tool_results.append(res)
            idem = self.tools._compute_idempotency_key("update_shared_address", account_id, {"new_address": new_addr})
            state.pending_action = PendingAction(
                action_id=uuid.uuid4().hex[:8],
                tool_name="update_shared_address",
                tool_args={"new_address": new_addr},
                summary_for_user=res.message,
                idempotency_key=idem,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            self.state_store.append_turn(state, "user", user_message)
            self.state_store.append_turn(state, "assistant", res.message)
            return AgentTurnResult(
                reply=res.message,
                pattern_used="confirmation_gate",
                parsed_turn=parsed,
                tools_called=tools_called,
                tool_results=tool_results,
                lifecycle=lifecycle,
                total_input_tokens=in_tok_total,
                total_output_tokens=out_tok_total,
                truncated_tokens=budgeted.truncated_tokens,
            )

        # If critical info is missing and not a direct lookup, ask cleanly
        if parsed.missing_fields and not parsed.is_multi_intent and parsed.intent in ("cancel_visit",):
            reply = parsed.reply_if_no_tool or f"To proceed, could you provide: {', '.join(parsed.missing_fields)}?"
            lifecycle.append(LifecycleTraceStep("respond", f"Asked for missing fields: {parsed.missing_fields}"))
            self.state_store.append_turn(state, "user", user_message)
            self.state_store.append_turn(state, "assistant", reply)
            return AgentTurnResult(
                reply=reply,
                pattern_used="clarification",
                parsed_turn=parsed,
                lifecycle=lifecycle,
                total_input_tokens=in_tok_total,
                total_output_tokens=out_tok_total,
                truncated_tokens=budgeted.truncated_tokens,
            )

        # 6. REACT LOOP (Task 3b) with checkpoint persistence (Task 3d)
        return self._run_react_loop(
            state=state,
            user_message=user_message,
            parsed=parsed,
            ranked_mem_lines=mem_lines,
            turn_id=turn_id,
            run_id=run_id,
            experiment=experiment,
            lifecycle=lifecycle,
            tools_called=tools_called,
            tool_results=tool_results,
            in_tok_total=in_tok_total,
            out_tok_total=out_tok_total,
            truncated_tokens=budgeted.truncated_tokens,
            recovered_validation=val.recovered,
            simulate_crash_after_step=simulate_crash_after_step,
        )

    def resume_checkpoint(
        self,
        *,
        session_id: str,
        account_id: str,
        member_id: str,
        session_date: str,
        run_id: str = "manual",
        experiment: str = "restart_recovery",
    ) -> AgentTurnResult:
        """Resume an interrupted ReAct task from saved SQLite checkpoint after restart (Task 3d)."""
        state = self.state_store.load_or_create(
            session_id=session_id,
            account_id=account_id,
            member_id=member_id,
            session_date=session_date,
        )
        if not state.react_checkpoint or state.react_checkpoint.completed:
            return AgentTurnResult(
                reply="No interrupted task pending in saved state.",
                pattern_used="restart_recovery",
                parsed_turn=None,
            )

        cp = state.react_checkpoint
        dummy_parsed = ParsedTurn(intent="book_visit", requires_tool=True, requires_confirmation=True)
        return self._run_react_loop(
            state=state,
            user_message=cp.user_message,
            parsed=dummy_parsed,
            ranked_mem_lines=[],
            turn_id=(len(state.turns) // 2) + 1,
            run_id=run_id,
            experiment=experiment,
            lifecycle=[LifecycleTraceStep("resume", f"Resumed checkpoint {cp.task_id} at step {cp.step_index}")],
            tools_called=[o.get("tool_name", "") for o in cp.observations],
            tool_results=[],
            in_tok_total=0,
            out_tok_total=0,
            truncated_tokens=0,
            recovered_validation=False,
            resumed_from_checkpoint=True,
        )

    def _run_react_loop(
        self,
        *,
        state: ConversationState,
        user_message: str,
        parsed: ParsedTurn,
        ranked_mem_lines: list[str],
        turn_id: int,
        run_id: str,
        experiment: str,
        lifecycle: list[LifecycleTraceStep],
        tools_called: list[str],
        tool_results: list[ToolResult],
        in_tok_total: int,
        out_tok_total: int,
        truncated_tokens: int,
        recovered_validation: bool,
        simulate_crash_after_step: int | None = None,
        resumed_from_checkpoint: bool = False,
    ) -> AgentTurnResult:
        if state.react_checkpoint and not state.react_checkpoint.completed:
            checkpoint = state.react_checkpoint
        else:
            checkpoint = ReactCheckpoint(
                task_id=f"TSK-{uuid.uuid4().hex[:6].upper()}",
                user_message=user_message,
                step_index=0,
                observations=[],
                completed=False,
            )
            state.react_checkpoint = checkpoint
            self.state_store.save(state)

        observations: list[dict[str, Any]] = list(checkpoint.observations)
        seen_calls: set[str] = {
            f"{o.get('tool_name')}::{json.dumps(o.get('tool_args', {}), sort_keys=True)}"
            for o in observations
        }
        max_steps = 6
        final_reply = ""

        while checkpoint.step_index < max_steps:
            step_num = checkpoint.step_index + 1
            obs_block = "\n".join(json.dumps(o, ensure_ascii=False) for o in observations) or "(None)"
            react_user_payload = (
                f"[ACCOUNT_CONTEXT]\naccount_id={state.account_id}, member_id={state.member_id}, session_date={state.session_date}\n"
                f"[COLLECTED_SLOTS]\n{json.dumps(state.collected_slots, ensure_ascii=False)}\n"
                f"[RELEVANT_MEMORY]\n{chr(10).join(ranked_mem_lines) or '(None)'}\n\n"
                f"[CURRENT_USER_MESSAGE]\n{user_message}\n\n"
                f"[OBSERVATIONS_SO_FAR]\n{obs_block}"
            )

            r_resp = self.llm.generate(
                system_prompt=self._react_prompt,
                user_prompt=react_user_payload,
                temperature=self.temperature,
                max_output_tokens=self.settings.reserved_output_tokens,
                tier="primary",
                run_id=run_id,
                experiment=experiment,
                session_id=state.session_id,
                account_id=state.account_id,
                member_id=state.member_id,
                turn_id=turn_id,
                phase=f"react_step_{step_num}",
                prompt_strategy=self.prompt_strategy,
            )
            in_tok_total += r_resp.input_tokens
            out_tok_total += r_resp.output_tokens

            def _retry_react(err_feedback: str) -> str:
                nonlocal in_tok_total, out_tok_total
                r_fix = self.llm.generate(
                    system_prompt=self._react_prompt,
                    user_prompt=f"{react_user_payload}\n\n[VALIDATION_FEEDBACK]\n{err_feedback}",
                    temperature=0.0,
                    max_output_tokens=self.settings.reserved_output_tokens,
                    tier="primary",
                    run_id=run_id,
                    experiment=experiment,
                    session_id=state.session_id,
                    account_id=state.account_id,
                    member_id=state.member_id,
                    turn_id=turn_id,
                    phase=f"react_recovery_{step_num}",
                    prompt_strategy=self.prompt_strategy,
                )
                in_tok_total += r_fix.input_tokens
                out_tok_total += r_fix.output_tokens
                return r_fix.text

            val = validate_and_recover(
                raw_text=r_resp.text,
                schema_cls=ReActStepOutput,
                retry_fn=_retry_react if r_resp.success else None,
            )
            if not val.ok or not isinstance(val.model, ReActStepOutput):
                final_reply = "I hit an internal reasoning error and could not complete all steps safely. Please try again."
                break

            step: ReActStepOutput = val.model
            lifecycle.append(
                LifecycleTraceStep(
                    stage=f"plan_step_{step_num}",
                    detail=f"{step.thought[:90]} -> {step.action}({step.tool_name or ''})",
                    input_tokens=r_resp.input_tokens,
                    output_tokens=r_resp.output_tokens,
                )
            )

            if step.action in ("ask_clarification", "final_answer", "request_confirmation"):
                final_reply = step.response_text
                if step.action == "request_confirmation" and observations:
                    # Save pending action from the latest CONFIRMATION_REQUIRED tool call
                    for obs in reversed(observations):
                        if obs.get("error_code") == "CONFIRMATION_REQUIRED":
                            t_name = obs["tool_name"]
                            t_args = dict(obs.get("tool_args", {}))
                            t_args.pop("confirm", None)
                            idem = self.tools._compute_idempotency_key(t_name, state.account_id, t_args)
                            state.pending_action = PendingAction(
                                action_id=uuid.uuid4().hex[:8],
                                tool_name=t_name,
                                tool_args=t_args,
                                summary_for_user=final_reply,
                                idempotency_key=idem,
                                created_at=datetime.now(timezone.utc).isoformat(),
                            )
                            break
                break

            # Execute tool call
            t_name = step.tool_name or ""
            t_args = dict(step.tool_args or {})
            # Safety rule: ReAct loop NEVER bypasses confirmation gate
            if "confirm" in t_args:
                t_args["confirm"] = False

            call_sig = f"{t_name}::{json.dumps(t_args, sort_keys=True)}"
            if call_sig in seen_calls:
                final_reply = (
                    "I noticed I was about to repeat the exact same tool call without new information, so I stopped safely. "
                    + (observations[-1].get("message", "") if observations else "Please provide updated details.")
                )
                break
            seen_calls.add(call_sig)

            res = self.tools.execute(
                tool_name=t_name,
                raw_args=t_args,
                account_id=state.account_id,
                member_id=state.member_id,
                session_date=state.session_date,
                run_id=run_id,
                experiment=experiment,
                session_id=state.session_id,
                turn_id=turn_id,
            )
            tools_called.append(t_name)
            tool_results.append(res)
            obs_record = {
                "tool_name": t_name,
                "tool_args": t_args,
                "success": res.success,
                "error_code": res.error_code,
                "message": res.message,
                "data": res.data,
            }
            observations.append(obs_record)
            lifecycle.append(LifecycleTraceStep(stage=f"act_step_{step_num}", detail=f"{t_name}({t_args})"))
            lifecycle.append(LifecycleTraceStep(stage=f"observe_step_{step_num}", detail=res.message[:140]))

            checkpoint.step_index = step_num
            checkpoint.observations = observations
            state.react_checkpoint = checkpoint
            self.state_store.save(state)

            if simulate_crash_after_step is not None and step_num >= simulate_crash_after_step:
                raise SimulatedCrashError(f"Simulated crash after ReAct step {step_num}; checkpoint saved.")

        if not final_reply:
            if observations:
                final_reply = "Here is what I found: " + " ".join(o.get("message", "") for o in observations[-2:])
            else:
                final_reply = "I reached the maximum reasoning steps without completing the task safely. Please verify details."

        checkpoint.completed = True
        state.react_checkpoint = checkpoint
        lifecycle.append(LifecycleTraceStep(stage="respond", detail=final_reply[:120]))

        if not resumed_from_checkpoint:
            self.state_store.append_turn(state, "user", user_message)
        self.state_store.append_turn(state, "assistant", final_reply)

        return AgentTurnResult(
            reply=final_reply,
            pattern_used="react_agent",
            parsed_turn=parsed,
            tools_called=tools_called,
            tool_results=tool_results,
            lifecycle=lifecycle,
            total_input_tokens=in_tok_total,
            total_output_tokens=out_tok_total,
            truncated_tokens=truncated_tokens,
            recovered_validation=recovered_validation,
            resumed_from_checkpoint=resumed_from_checkpoint,
        )
