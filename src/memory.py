"""Short-term & long-term memory management with V08 shared/private family isolation (Task 4b & 4c)."""

from __future__ import annotations

import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from src.db import get_connection
from src.schemas import ConversationState, MemoryItem, TurnMessage


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def apply_short_term_strategy(
    state: ConversationState,
    *,
    strategy: Literal["sliding_window", "summary_plus_recent"] = "summary_plus_recent",
    window_k: int = 4,
) -> tuple[str, int]:
    """Build short-term context from ConversationState using the chosen strategy.

    Returns (formatted_context_text, num_dropped_turns).
    """
    turns = state.turns
    if not turns:
        return "No prior turns in this session.", 0

    if strategy == "sliding_window":
        kept = turns[-window_k:]
        dropped = max(0, len(turns) - len(kept))
        lines = [f"{t.role.upper()}: {t.content}" for t in kept]
        return "\n".join(lines), dropped

    # summary_plus_recent: compress older turns into deterministic summary + keep last 2 verbatim
    recent_n = min(2, window_k)
    older = turns[:-recent_n] if len(turns) > recent_n else []
    recent = turns[-recent_n:]
    summary_parts: list[str] = []
    if state.running_summary:
        summary_parts.append(state.running_summary)
    if older:
        condensed = "; ".join(f"{t.role}: {t.content[:65]}" for t in older)
        summary_parts.append(f"Earlier in session ({len(older)} older turns): {condensed}")
    recent_lines = [f"{t.role.upper()}: {t.content}" for t in recent]
    text_parts = []
    if summary_parts:
        text_parts.append("SESSION SUMMARY: " + " | ".join(summary_parts))
    text_parts.extend(recent_lines)
    return "\n".join(text_parts), len(older)


class MemoryStore:
    """Long-term semantic + episodic memory store enforcing shared vs private family scopes."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path

    def get_all_scoped_memories(self, account_id: str, member_id: str) -> list[MemoryItem]:
        """Return all active shared memories for the account plus private memories of member_id."""
        conn = get_connection(self.db_path)
        try:
            rows = conn.execute(
                """
                SELECT * FROM memories
                WHERE account_id = ? AND is_active = 1
                  AND (scope = 'shared' OR (scope = 'private' AND member_id = ?))
                ORDER BY updated_at DESC
                """,
                (account_id, member_id),
            ).fetchall()
            return [MemoryItem(**{**dict(r), "is_active": bool(r["is_active"])}) for r in rows]
        finally:
            conn.close()

    def retrieve_ranked(
        self,
        *,
        account_id: str,
        member_id: str,
        query: str,
        as_of_date: str,
        ranking: Literal["hybrid", "recency_only"] = "hybrid",
        top_k: int = 5,
    ) -> list[tuple[MemoryItem, float]]:
        """Retrieve and rank memories using either hybrid relevance+importance+recency or recency-only."""
        items = self.get_all_scoped_memories(account_id, member_id)
        if not items:
            return []

        q_tokens = _tokenize(query)
        try:
            ref_dt = datetime.strptime(as_of_date, "%Y-%m-%d")
        except ValueError:
            ref_dt = datetime.now(timezone.utc).replace(tzinfo=None)

        scored: list[tuple[MemoryItem, float]] = []
        for item in items:
            try:
                item_dt = datetime.strptime(item.session_date, "%Y-%m-%d")
                days_old = max(0, (ref_dt - item_dt).days)
            except ValueError:
                days_old = 0
            recency_score = math.exp(-0.08 * days_old)

            if ranking == "recency_only":
                score = recency_score
            else:
                m_tokens = _tokenize(f"{item.memory_key} {item.content} {item.category}")
                overlap = len(q_tokens & m_tokens) / max(1, len(q_tokens))
                score = 0.50 * overlap + 0.30 * item.importance + 0.20 * recency_score
            scored.append((item, round(score, 4)))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def record_episodic_event(
        self,
        *,
        account_id: str,
        member_id: str | None,
        scope: Literal["shared", "private"],
        session_date: str,
        summary: str,
        related_keys: str = "",
    ) -> str:
        """Persist a past interaction event (e.g., booked repair or issue note)."""
        event_id = f"EVT-{uuid.uuid4().hex[:8].upper()}"
        target_member = None if scope == "shared" else member_id
        conn = get_connection(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO episodic_events (event_id, account_id, member_id, scope, session_date, summary, related_keys)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (event_id, account_id, target_member, scope, session_date, summary, related_keys),
            )
            conn.commit()
        finally:
            conn.close()
        return event_id

    def get_episodic_events(self, account_id: str, member_id: str, limit: int = 5) -> list[dict[str, str]]:
        """Retrieve scoped episodic history without leaking other family members' private events."""
        conn = get_connection(self.db_path)
        try:
            rows = conn.execute(
                """
                SELECT event_id, scope, session_date, summary, related_keys
                FROM episodic_events
                WHERE account_id = ?
                  AND (scope = 'shared' OR (scope = 'private' AND member_id = ?))
                ORDER BY session_date DESC, rowid DESC
                LIMIT ?
                """,
                (account_id, member_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_other_member_names(self, account_id: str, current_member_id: str) -> list[str]:
        """Return names of other family members on the same account (for privacy probe checks)."""
        conn = get_connection(self.db_path)
        try:
            rows = conn.execute(
                "SELECT name FROM family_members WHERE account_id = ? AND member_id != ?",
                (account_id, current_member_id),
            ).fetchall()
            return [r["name"] for r in rows]
        finally:
            conn.close()

    def get_member_name(self, member_id: str) -> str:
        conn = get_connection(self.db_path)
        try:
            row = conn.execute("SELECT name FROM family_members WHERE member_id = ?", (member_id,)).fetchone()
            return row["name"] if row else member_id
        finally:
            conn.close()
