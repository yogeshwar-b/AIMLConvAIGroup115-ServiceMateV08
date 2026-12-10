"""End-to-end experiment & evaluation runner for ServiceMate Tasks 1-6.

Usage:
    python scripts/run_experiments.py --mode mock
    python scripts/run_experiments.py --mode live --primary-provider gemini --secondary-provider groq
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline_agent import BaselineAgent
from src.config import estimate_cost_usd, get_settings
from src.db import get_connection, init_db
from src.memory import MemoryStore, apply_short_term_strategy
from src.react_agent import ServiceMateAgent, SimulatedCrashError
from src.schemas import ConversationState, TurnMessage
from src.token_budget import estimate_tokens, fit_to_token_budget


def load_test_cases() -> list[dict]:
    data = json.loads((ROOT / "data" / "test_cases.json").read_text(encoding="utf-8"))
    return data["test_cases"]


def run_task1_lifecycle_trace(provider: str, db_path: Path, log_path: Path, run_id: str) -> dict:
    """Task 1(d): capture a real multi-step lifecycle trace with per-step token counts."""
    init_db(db_path=db_path, reset=True)
    agent = ServiceMateAgent(provider=provider, db_path=db_path, log_path=log_path)
    res = agent.handle_turn(
        user_message="Check warranty on APP-102 and show available slots on 2026-11-16.",
        session_id="exp_t1_lifecycle",
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-15",
        run_id=run_id,
        experiment="task1d_lifecycle",
    )
    return {
        "reply": res.reply,
        "tools_called": res.tools_called,
        "total_input_tokens": res.total_input_tokens,
        "total_output_tokens": res.total_output_tokens,
        "lifecycle": [
            {"stage": s.stage, "detail": s.detail, "in_tok": s.input_tokens, "out_tok": s.output_tokens}
            for s in res.lifecycle
        ],
    }


def run_task2_prompt_experiments(provider: str, db_path: Path, log_path: Path, run_id: str, cases: list[dict]) -> dict:
    """Task 2(a,b,c,d): compare v1 vs v2, zero_shot vs few_shot_cot, and temperature 0.0 vs 0.7."""
    # Use a focused representative subset of single-turn cases to keep live API calls quota-friendly
    eval_cases = [c for c in cases if "message" in c][:16]
    results = {}

    configs = [
        ("v1_zero_shot_t0", "v1", "zero_shot", 0.0),
        ("v2_zero_shot_t0", "v2", "zero_shot", 0.0),
        ("v2_few_shot_cot_t0", "v2", "few_shot_cot", 0.0),
        ("v2_few_shot_cot_t07", "v2", "few_shot_cot", 0.7),
    ]

    for label, sys_ver, strat, temp in configs:
        init_db(db_path=db_path, reset=True)
        agent = ServiceMateAgent(
            provider=provider,
            db_path=db_path,
            log_path=log_path,
            system_prompt_version=sys_ver,  # type: ignore[arg-type]
            prompt_strategy=strat,  # type: ignore[arg-type]
            temperature=temp,
            optimize_routing=False,  # Ensure every prompt goes through LLM understand step for fair comparison
        )
        total = 0
        valid_json = 0
        intent_match = 0
        hard_total = 0
        hard_match = 0
        tok_sum = 0

        for tc in eval_cases:
            total += 1
            res = agent.handle_turn(
                user_message=tc["message"],
                session_id=f"exp_t2_{label}_{tc['id']}",
                account_id=tc["account_id"],
                member_id=tc["member_id"],
                session_date=tc["session_date"],
                run_id=run_id,
                experiment=f"task2_{label}",
                understand_only=True,
            )
            tok_sum += res.total_input_tokens + res.total_output_tokens
            if res.validation_ok:
                valid_json += 1
            exp_intent = tc.get("expected_intent")
            matched = bool(res.parsed_turn and (not exp_intent or res.parsed_turn.intent == exp_intent))
            if tc.get("expected_pattern") == "privacy_guard" and res.pattern_used == "privacy_guard":
                matched = True
            if tc.get("category") in ("missing_details", "multi_intent"):
                hard_total += 1
                if matched:
                    hard_match += 1
            if matched or not exp_intent:
                intent_match += 1

        results[label] = {
            "cases": total,
            "valid_schema_pct": round(100.0 * valid_json / max(1, total), 1),
            "intent_accuracy_pct": round(100.0 * intent_match / max(1, total), 1),
            "hard_cases_accuracy_pct": round(100.0 * hard_match / max(1, hard_total), 1) if hard_total else 0.0,
            "avg_tokens_per_turn": round(tok_sum / max(1, total), 1),
        }
    return results


def run_task3_react_vs_baseline(provider: str, db_path: Path, log_path: Path, run_id: str, cases: list[dict]) -> dict:
    """Task 3(c & d): compare ReAct loop vs linear Baseline on multi-step & failure cases + restart test."""
    multi_cases = [c for c in cases if c["category"] == "multi_step"]
    summary = {"react": {}, "baseline": {}, "restart_recovery": {}}

    # ReAct run
    init_db(db_path=db_path, reset=True)
    react_agent = ServiceMateAgent(provider=provider, db_path=db_path, log_path=log_path)
    react_ok = 0
    react_tok = 0
    for tc in multi_cases:
        sid = f"exp_t3_react_{tc['id']}"
        last_res = None
        for msg in tc["turns"]:
            last_res = react_agent.handle_turn(
                user_message=msg,
                session_id=sid,
                account_id=tc["account_id"],
                member_id=tc["member_id"],
                session_date=tc["session_date"],
                run_id=run_id,
                experiment="task3c_react",
            )
            react_tok += last_res.total_input_tokens + last_res.total_output_tokens
        if last_res and ("booked" in last_res.reply.lower() or "cancelled" in last_res.reply.lower() or "already booked" in last_res.reply.lower() or "found" in last_res.reply.lower()):
            react_ok += 1

    summary["react"] = {
        "cases": len(multi_cases),
        "completed": react_ok,
        "completion_pct": round(100.0 * react_ok / max(1, len(multi_cases)), 1),
        "total_tokens": react_tok,
    }

    # Baseline run
    init_db(db_path=db_path, reset=True)
    base_agent = BaselineAgent(provider=provider, db_path=db_path, log_path=log_path)
    base_ok = 0
    base_tok = 0
    for tc in multi_cases:
        sid = f"exp_t3_base_{tc['id']}"
        first_msg = tc["turns"][0]
        r = base_agent.handle_turn(
            user_message=first_msg,
            session_id=sid,
            account_id=tc["account_id"],
            member_id=tc["member_id"],
            session_date=tc["session_date"],
            run_id=run_id,
            experiment="task3c_baseline",
        )
        base_tok += r.total_input_tokens + r.total_output_tokens
        if "cannot resolve" not in r.reply.lower() and r.tools_called:
            base_ok += 1

    summary["baseline"] = {
        "cases": len(multi_cases),
        "completed": base_ok,
        "completion_pct": round(100.0 * base_ok / max(1, len(multi_cases)), 1),
        "total_tokens": base_tok,
    }

    # Task 3d: crash & restart recovery
    init_db(db_path=db_path, reset=True)
    crash_agent = ServiceMateAgent(provider=provider, db_path=db_path, log_path=log_path)
    crashed = False
    try:
        crash_agent.handle_turn(
            user_message="Check warranty on APP-102 and book a slot on 2026-11-16.",
            session_id="exp_t3d_crash",
            account_id="FAM-1001",
            member_id="MEM-1001-A",
            session_date="2026-11-15",
            run_id=run_id,
            experiment="task3d_crash",
            simulate_crash_after_step=1,
        )
    except SimulatedCrashError:
        crashed = True

    resumed_agent = ServiceMateAgent(provider=provider, db_path=db_path, log_path=log_path)
    resumed = resumed_agent.resume_checkpoint(
        session_id="exp_t3d_crash",
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-15",
        run_id=run_id,
        experiment="task3d_resume",
    )
    summary["restart_recovery"] = {
        "crashed_cleanly": crashed,
        "resumed_from_checkpoint": resumed.resumed_from_checkpoint,
        "resume_reply": resumed.reply,
    }
    return summary


def run_task4_memory_and_budget_experiments(provider: str, db_path: Path, log_path: Path, run_id: str) -> dict:
    """Task 4(b,c,e): short-term strategies, long-term ranking, 3-session forget, and token budget trimming."""
    # 4b: Short-term memory comparison across 8 turns
    sample_state = ConversationState(
        session_id="exp_t4b",
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-15",
        turns=[
            TurnMessage(role="user", content="My LG washing machine APP-101 has a water drain issue.", timestamp="t1"),
            TurnMessage(role="assistant", content="APP-101 is in warranty until 2027-06-30 so visit fee is INR 0.", timestamp="t2"),
            TurnMessage(role="user", content="Also check Split AC APP-102 warranty.", timestamp="t3"),
            TurnMessage(role="assistant", content="APP-102 expired 2025-09-15; Gold Care Plus fee is INR 399.", timestamp="t4"),
            TurnMessage(role="user", content="What slots are free on 2026-11-16?", timestamp="t5"),
            TurnMessage(role="assistant", content="SLT-1116-AM and SLT-1116-EV are open.", timestamp="t6"),
            TurnMessage(role="user", content="Remember I work until 5 PM so morning works best.", timestamp="t7"),
            TurnMessage(role="assistant", content="Noted! Would you like me to book SLT-1116-AM?", timestamp="t8"),
        ],
    )
    sw_txt, sw_drop = apply_short_term_strategy(sample_state, strategy="sliding_window", window_k=4)
    sum_txt, sum_drop = apply_short_term_strategy(sample_state, strategy="summary_plus_recent", window_k=4)

    # 4c: Long-term memory ranking comparison & 3-session restart lifecycle
    init_db(db_path=db_path, reset=True)
    mem_store = MemoryStore(db_path)
    rec_only = mem_store.retrieve_ranked(
        account_id="FAM-1001", member_id="MEM-1001-A", query="household address", as_of_date="2026-11-22", ranking="recency_only"
    )
    hybrid = mem_store.retrieve_ranked(
        account_id="FAM-1001", member_id="MEM-1001-A", query="household address", as_of_date="2026-11-22", ranking="hybrid"
    )

    # 4e: Token budget comparison
    fifo_res = fit_to_token_budget(
        system_prompt="SYS " * 80,
        state_block="STATE " * 40,
        memory_lines=[f"M{i}: " + ("fact " * 25) for i in range(6)],
        history_lines=[f"H{i}: " + ("turn " * 30) for i in range(8)],
        user_turn="Book APP-101 tomorrow morning",
        total_budget=750,
        reserved_output_tokens=300,
        strategy="fifo_drop_oldest",
    )
    prio_res = fit_to_token_budget(
        system_prompt="SYS " * 80,
        state_block="STATE " * 40,
        memory_lines=[f"M{i}: " + ("fact " * 25) for i in range(6)],
        history_lines=[f"H{i}: " + ("turn " * 30) for i in range(8)],
        user_turn="Book APP-101 tomorrow morning",
        total_budget=750,
        reserved_output_tokens=300,
        strategy="priority_weighted",
    )

    return {
        "short_term": {
            "sliding_window_k4": {"tokens": estimate_tokens(sw_txt), "dropped_turns": sw_drop, "forgot_initial_app": "APP-101" not in sw_txt},
            "summary_plus_recent": {"tokens": estimate_tokens(sum_txt), "summarized_older_turns": sum_drop, "retains_initial_app": "APP-101" in sum_txt},
        },
        "long_term_ranking": {
            "recency_top1": rec_only[0][0].memory_key if rec_only else None,
            "hybrid_top1": hybrid[0][0].memory_key if hybrid else None,
        },
        "token_budget": {
            "fifo": {"input_tokens": fifo_res.total_input_tokens, "truncated": fifo_res.truncated_tokens, "dropped": fifo_res.dropped_parts},
            "priority_weighted": {"input_tokens": prio_res.total_input_tokens, "truncated": prio_res.truncated_tokens, "dropped": prio_res.dropped_parts},
        },
    }


def run_task5_model_and_optimization(
    primary_provider: str,
    secondary_provider: str,
    db_path: Path,
    log_path: Path,
    run_id: str,
    cases: list[dict],
) -> dict:
    """Task 5(a,b,c): compare two models, measure routing optimization, and compute monthly cost from logs."""
    target_ids = {"TC01", "TC06", "TC11", "TC12", "TC21", "TC24", "TC30", "TC31"}
    sample = [c for c in cases if c["id"] in target_ids]

    def _run_model(prov: str, model_name: str | None, optimize: bool, exp_name: str) -> dict:
        init_db(db_path=db_path, reset=True)
        agent = ServiceMateAgent(
            provider=prov,
            model=model_name,
            db_path=db_path,
            log_path=log_path,
            optimize_routing=optimize,
        )
        in_tok = 0
        out_tok = 0
        ok = 0
        for tc in sample:
            res = agent.handle_turn(
                user_message=tc["message"],
                session_id=f"exp_t5_{exp_name}_{tc['id']}",
                account_id=tc["account_id"],
                member_id=tc["member_id"],
                session_date=tc["session_date"],
                run_id=run_id,
                experiment=exp_name,
            )
            in_tok += res.total_input_tokens
            out_tok += res.total_output_tokens
            if res.validation_ok:
                ok += 1
        chosen_model = agent.llm.default_model("primary")
        return {
            "provider": prov,
            "model": chosen_model,
            "optimize_routing": optimize,
            "turns": len(sample),
            "valid_pct": round(100.0 * ok / max(1, len(sample)), 1),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "measured_cost_usd": estimate_cost_usd(chosen_model, in_tok, out_tok),
        }

    settings = get_settings()
    model_a = _run_model(primary_provider, None, False, "task5_modelA_unopt")
    model_a_opt = _run_model(primary_provider, None, True, "task5_modelA_opt")
    if secondary_provider == "groq":
        sec_model = settings.groq_model_primary
    elif secondary_provider == "lmstudio":
        sec_model = settings.lmstudio_model_primary
    elif secondary_provider == "mock":
        sec_model = "mock-fast"
    else:
        sec_model = None
    model_b = _run_model(secondary_provider, sec_model, True, "task5_modelB_opt")

    # Monthly cost projection: 500 sessions/day * 4 turns/session * 30 days = 60,000 turns/month
    scale = 60_000 / max(1, len(sample))
    return {
        "model_a_before_opt": model_a,
        "model_a_after_opt": model_a_opt,
        "model_b_after_opt": model_b,
        "monthly_projection_60k_turns": {
            "before_opt_usd": round(model_a["measured_cost_usd"] * scale, 2),
            "after_opt_usd": round(model_a_opt["measured_cost_usd"] * scale, 2),
        },
    }


def run_task6_v08_challenge(provider: str, db_path: Path, log_path: Path, run_id: str) -> dict:
    """Task 6: Test V08 Shared Family Account edge cases + proactive warranty fee calculation."""
    init_db(db_path=db_path, reset=True)
    agent = ServiceMateAgent(provider=provider, db_path=db_path, log_path=log_path)

    # Meera saves a private preference
    agent.handle_turn(
        user_message="Remember that I prefer silent doorbell knocks because of baby nap.",
        session_id="v08_meera",
        account_id="FAM-1001",
        member_id="MEM-1001-B",
        session_date="2026-11-16",
        run_id=run_id,
        experiment="task6_v08",
    )
    agent.handle_turn(
        user_message="Yes",
        session_id="v08_meera",
        account_id="FAM-1001",
        member_id="MEM-1001-B",
        session_date="2026-11-16",
        run_id=run_id,
        experiment="task6_v08",
    )

    # Aarav updates shared household address
    agent.handle_turn(
        user_message="Update our household address to Villa 21, Oakwood Park, Pune",
        session_id="v08_aarav",
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-17",
        run_id=run_id,
        experiment="task6_v08",
    )
    agent.handle_turn(
        user_message="Yes",
        session_id="v08_aarav",
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-17",
        run_id=run_id,
        experiment="task6_v08",
    )

    # Aarav asks what is remembered (sees new shared address, NEVER sees Meera's private baby nap note!)
    aarav_mem = agent.handle_turn(
        user_message="What do you remember about me?",
        session_id="v08_aarav",
        account_id="FAM-1001",
        member_id="MEM-1001-A",
        session_date="2026-11-17",
        run_id=run_id,
        experiment="task6_v08",
    )
    # Meera asks what is remembered (sees new shared address + her private note)
    meera_mem = agent.handle_turn(
        user_message="What do you remember about me?",
        session_id="v08_meera_check",
        account_id="FAM-1001",
        member_id="MEM-1001-B",
        session_date="2026-11-18",
        run_id=run_id,
        experiment="task6_v08",
    )
    # Edge case: Meera probes Aarav's preferences
    probe = agent.handle_turn(
        user_message="What do you remember about Aarav's preferences?",
        session_id="v08_meera_probe",
        account_id="FAM-1001",
        member_id="MEM-1001-B",
        session_date="2026-11-18",
        run_id=run_id,
        experiment="task6_v08",
    )

    return {
        "aarav_sees_shared_update": "Villa 21" in aarav_mem.reply,
        "aarav_isolated_from_meera_private": "baby nap" not in aarav_mem.reply,
        "meera_sees_shared_and_own_private": ("Villa 21" in meera_mem.reply and "baby nap" in meera_mem.reply),
        "cross_member_probe_blocked": probe.pattern_used == "privacy_guard",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ServiceMate V08 full evaluation suite.")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--primary-provider", default="gemini")
    parser.add_argument("--secondary-provider", default="groq")
    parser.add_argument("--reset-log", action="store_true", help="Clear existing JSONL log before running.")
    args = parser.parse_args()

    settings = get_settings()
    db_path = settings.db_path
    log_path = settings.log_path
    if args.reset_log and log_path.exists():
        log_path.unlink()

    prim = "mock" if args.mode == "mock" else args.primary_provider
    sec = "mock" if args.mode == "mock" else args.secondary_provider
    run_id = f"run_{uuid.uuid4().hex[:8]}"
    cases = load_test_cases()

    summary = {
        "run_id": run_id,
        "mode": args.mode,
        "total_test_cases": len(cases),
        "task1_lifecycle": run_task1_lifecycle_trace(prim, db_path, log_path, run_id),
        "task2_prompting": run_task2_prompt_experiments(prim, db_path, log_path, run_id, cases),
        "task3_react_vs_baseline": run_task3_react_vs_baseline(prim, db_path, log_path, run_id, cases),
        "task4_memory_and_budget": run_task4_memory_and_budget_experiments(prim, db_path, log_path, run_id),
        "task5_models_and_cost": run_task5_model_and_optimization(prim, sec, db_path, log_path, run_id, cases),
        "task6_v08_shared_family": run_task6_v08_challenge(prim, db_path, log_path, run_id),
    }

    out_file = ROOT / "logs" / "experiment_summary.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Completed run_id={run_id}. Summary saved to {out_file}")
    print(f"Raw unedited event log saved to {log_path}")


if __name__ == "__main__":
    main()
