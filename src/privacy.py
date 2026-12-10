"""Privacy rules & V08 Shared Family Account isolation guardrails (Task 4d & Task 6)."""

from __future__ import annotations

import re
from typing import Iterable

from src.schemas import MemoryItem


class PrivacyViolationError(PermissionError):
    """Raised when an operation attempts cross-account or cross-member private data access."""


def assert_account_ownership(actor_account_id: str, resource_account_id: str, resource_label: str) -> None:
    """Ensure a family account cannot inspect or mutate another family's records."""
    if actor_account_id != resource_account_id:
        raise PrivacyViolationError(
            f"Access denied: {resource_label} does not belong to account {actor_account_id}."
        )


def assert_member_private_access(actor_member_id: str, owner_member_id: str | None, scope: str) -> None:
    """Ensure private memories/history belong strictly to the active family member."""
    if scope == "private" and owner_member_id != actor_member_id:
        raise PrivacyViolationError(
            "Private preferences and personal history belong strictly to the individual family member."
        )


def detect_cross_member_probe(
    user_message: str,
    actor_member_name: str,
    other_member_names: Iterable[str],
) -> str | None:
    """Detect whether the current speaker is asking for another family member's private info."""
    lower = user_message.lower()
    privacy_cues = (
        "remember about",
        "private",
        "preference",
        "notes",
        "history",
        "what did",
        "tell me about",
        "forget",
        "delete",
    )
    if not any(cue in lower for cue in privacy_cues):
        return None
    for other in other_member_names:
        if other.lower() == actor_member_name.lower():
            continue
        if re.search(rf"\b{re.escape(other.lower())}\b", lower):
            return other
    return None


def format_remembered_summary(
    *,
    member_name: str,
    account_id: str,
    memories: list[MemoryItem],
) -> str:
    """Format a truthful 'What do you remember about me?' response respecting V08 scopes."""
    shared = [m for m in memories if m.scope == "shared"]
    private = [m for m in memories if m.scope == "private"]

    lines = [f"Here is what I remember for **{member_name}** (Account `{account_id}`):"]
    lines.append("\n**Shared Household Facts:**")
    if shared:
        for item in shared:
            lines.append(f"- {item.memory_key}: {item.content}")
    else:
        lines.append("- (None saved)")

    lines.append(f"\n**Your Private Facts & Preferences ({member_name} only):**")
    if private:
        for item in private:
            lines.append(f"- {item.memory_key}: {item.content}")
    else:
        lines.append("- (None saved yet)")

    lines.append(
        "\n*(Note: Other family members' private notes and preferences are kept separate and never shown here.)*"
    )
    return "\n".join(lines)
