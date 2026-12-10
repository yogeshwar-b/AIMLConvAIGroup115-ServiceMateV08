"""Privacy-aware JSONL logger recording every LLM and tool call (Section 6 & Task 4d)."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import estimate_cost_usd, get_settings


# Patterns redacted from logs to guarantee no PII leaks into log files (Task 4d).
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b")
_ADDRESS_HINT_RE = re.compile(
    r"(?:flat|apt|apartment|house|street|road|sector|block|pin)\s*[:#-]?\s*[A-Za-z0-9,\s-]{4,40}",
    re.IGNORECASE,
)


def scrub_pii(text: str | None) -> str:
    """Redact synthetic customer PII (phone, email, street address) before logging."""
    if not text:
        return ""
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    cleaned = _ADDRESS_HINT_RE.sub("[REDACTED_ADDRESS]", cleaned)
    return cleaned


class RunLogger:
    """Append-only JSONL logger used so all report numbers trace directly to raw logs."""

    def __init__(self, log_path: Path | None = None) -> None:
        self.log_path = log_path or get_settings().log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _write(self, record: dict[str, Any]) -> None:
        record.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_llm_call(
        self,
        *,
        run_id: str,
        experiment: str,
        session_id: str,
        account_id: str,
        member_id: str,
        turn_id: int,
        phase: str,
        provider: str,
        model: str,
        prompt_strategy: str,
        temperature: float,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        success: bool,
        truncated_tokens: int = 0,
        error_message: str = "",
    ) -> None:
        """Record one LLM invocation with tokens, latency, and estimated cost."""
        self._write(
            {
                "event_type": "llm_call",
                "run_id": run_id,
                "experiment": experiment,
                "session_id": session_id,
                "account_id": account_id,
                "member_id": member_id,
                "turn_id": turn_id,
                "phase": phase,
                "provider": provider,
                "model": model,
                "prompt_strategy": prompt_strategy,
                "temperature": temperature,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "latency_ms": round(latency_ms, 2),
                "estimated_cost_usd": estimate_cost_usd(model, input_tokens, output_tokens),
                "truncated_tokens": truncated_tokens,
                "success": success,
                "error_message": scrub_pii(error_message),
            }
        )

    def log_tool_call(
        self,
        *,
        run_id: str,
        experiment: str,
        session_id: str,
        account_id: str,
        member_id: str,
        turn_id: int,
        tool_name: str,
        success: bool,
        mutated_db: bool,
        latency_ms: float,
        error_code: str | None = None,
        summary: str = "",
    ) -> None:
        """Record one tool invocation without storing raw PII."""
        self._write(
            {
                "event_type": "tool_call",
                "run_id": run_id,
                "experiment": experiment,
                "session_id": session_id,
                "account_id": account_id,
                "member_id": member_id,
                "turn_id": turn_id,
                "tool_name": tool_name,
                "success": success,
                "mutated_db": mutated_db,
                "latency_ms": round(latency_ms, 2),
                "error_code": error_code,
                "summary": scrub_pii(summary),
            }
        )

    def log_validation(
        self,
        *,
        run_id: str,
        experiment: str,
        session_id: str,
        account_id: str,
        member_id: str,
        turn_id: int,
        passed: bool,
        recovered: bool,
        errors: list[str],
    ) -> None:
        """Record output validation and recovery outcomes (Task 2c)."""
        self._write(
            {
                "event_type": "validation",
                "run_id": run_id,
                "experiment": experiment,
                "session_id": session_id,
                "account_id": account_id,
                "member_id": member_id,
                "turn_id": turn_id,
                "passed": passed,
                "recovered": recovered,
                "errors": [scrub_pii(e) for e in errors],
            }
        )
