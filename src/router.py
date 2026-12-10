"""Pattern router & optimization cache (Task 1c & Task 5b)."""

from __future__ import annotations

import re
from pathlib import Path

from src.tools import ToolExecutor


# Deterministic FAQ cache patterns for zero-LLM-cost policy answers (Task 5b optimization)
_STATIC_FAQ_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(working hours|service hours|what time.*technician|timings)\b", re.I), "working_hours"),
    (re.compile(r"\b(cancellation policy|cancel.*fee|free to cancel)\b", re.I), "cancellation"),
    (re.compile(r"\b(warranty policy|visit fee|out of warranty.*charge|service charge)\b", re.I), "warranty"),
    (re.compile(r"\b(family privacy|shared.*private|privacy policy)\b", re.I), "privacy"),
]


def classify_pattern(user_message: str) -> str:
    """Classify request into Task 1c orchestration patterns: static_faq | lightweight | react_agent."""
    low = user_message.lower().strip()
    if low in ("hi", "hello", "hey", "good morning", "good evening", "thanks", "thank you"):
        return "lightweight"
    for pattern, _topic in _STATIC_FAQ_PATTERNS:
        # Only take deterministic FAQ route if user is not also asking to book/cancel/check an ID
        if pattern.search(low) and not any(k in low for k in ("book", "cancel", "app-", "vis-", "slot", "reschedule")):
            return "static_faq"
    return "react_agent"


def try_static_faq(
    *,
    user_message: str,
    tools: ToolExecutor,
    account_id: str,
    member_id: str,
    session_date: str,
    run_id: str,
    experiment: str,
    session_id: str,
    turn_id: int,
) -> str | None:
    """Answer pure policy FAQs directly from SQLite policies without an LLM call."""
    low = user_message.lower().strip()
    if any(k in low for k in ("book", "cancel my", "app-", "vis-", "slot", "reschedule")):
        return None
    for pattern, topic in _STATIC_FAQ_PATTERNS:
        if pattern.search(low):
            res = tools.execute(
                tool_name="get_policy",
                raw_args={"topic": topic},
                account_id=account_id,
                member_id=member_id,
                session_date=session_date,
                run_id=run_id,
                experiment=experiment,
                session_id=session_id,
                turn_id=turn_id,
            )
            if res.success and res.data.get("policies"):
                pol = res.data["policies"][0]
                return f"**{pol['title']}:** {pol['details']}"
    return None
