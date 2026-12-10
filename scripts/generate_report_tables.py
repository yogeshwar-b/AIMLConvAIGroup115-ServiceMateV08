"""Parse logs/servicemate_runs.jsonl and print Markdown tables so every report metric matches the log."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings


def summarize_log(log_path: Path) -> None:
    if not log_path.exists():
        print(f"Log file not found: {log_path}")
        return

    by_exp: dict[str, dict] = defaultdict(
        lambda: {
            "llm_calls": 0,
            "llm_ok": 0,
            "tool_calls": 0,
            "tool_ok": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "latency_ms_sum": 0.0,
            "cost_usd": 0.0,
            "models": set(),
        }
    )

    total_events = 0
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        total_events += 1
        exp = ev.get("experiment", "unknown")
        bucket = by_exp[exp]
        if ev.get("event_type") == "llm_call":
            bucket["llm_calls"] += 1
            if ev.get("success"):
                bucket["llm_ok"] += 1
            bucket["input_tokens"] += int(ev.get("input_tokens", 0))
            bucket["output_tokens"] += int(ev.get("output_tokens", 0))
            bucket["latency_ms_sum"] += float(ev.get("latency_ms", 0.0))
            bucket["cost_usd"] += float(ev.get("estimated_cost_usd", 0.0))
            bucket["models"].add(ev.get("model", ""))
        elif ev.get("event_type") == "tool_call":
            bucket["tool_calls"] += 1
            if ev.get("success"):
                bucket["tool_ok"] += 1

    print(f"# Log Audit Summary ({total_events} total events in `{log_path.name}`)\n")
    print("| Experiment | Models | LLM Calls | Tool Calls | Input Tokens | Output Tokens | Avg Latency (ms) | Est. Cost (USD) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for exp, b in sorted(by_exp.items()):
        avg_lat = round(b["latency_ms_sum"] / max(1, b["llm_calls"]), 1)
        models = ", ".join(sorted(m for m in b["models"] if m)) or "-"
        print(
            f"| {exp} | {models} | {b['llm_calls']} | {b['tool_calls']} | "
            f"{b['input_tokens']} | {b['output_tokens']} | {avg_lat} | {b['cost_usd']:.6f} |"
        )


if __name__ == "__main__":
    summarize_log(get_settings().log_path)
