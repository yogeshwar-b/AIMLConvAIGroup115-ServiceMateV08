"""External conversation state persisted outside the LLM (Task 4a & Task 3d)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from src.db import get_connection
from src.schemas import ConversationState, TurnMessage


class StateStore:
    """Loads and saves ConversationState in SQLite so state survives program restarts."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path

    def load_or_create(
        self,
        *,
        session_id: str,
        account_id: str,
        member_id: str,
        session_date: str,
    ) -> ConversationState:
        """Load an existing session state from DB or initialize a new one."""
        conn = get_connection(self.db_path)
        try:
            row = conn.execute(
                "SELECT state_json FROM session_states WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row:
                state = ConversationState.model_validate_json(row["state_json"])
                # Ensure active speaker/date reflects current session invocation
                state.account_id = account_id
                state.member_id = member_id
                state.session_date = session_date
                return state
        finally:
            conn.close()

        state = ConversationState(
            session_id=session_id,
            account_id=account_id,
            member_id=member_id,
            session_date=session_date,
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        self.save(state)
        return state

    def save(self, state: ConversationState) -> None:
        """Persist current ConversationState to SQLite."""
        state.updated_at = datetime.now(timezone.utc).isoformat()
        conn = get_connection(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO session_states (session_id, account_id, member_id, state_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    account_id = excluded.account_id,
                    member_id = excluded.member_id,
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (
                    state.session_id,
                    state.account_id,
                    state.member_id,
                    state.model_dump_json(),
                    state.updated_at,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def append_turn(self, state: ConversationState, role: str, content: str) -> None:
        """Add a turn to external state and persist immediately."""
        est = max(1, len(content) // 4)
        state.turns.append(
            TurnMessage(
                role=role,  # type: ignore[arg-type]
                content=content,
                timestamp=datetime.now(timezone.utc).isoformat(),
                tokens_est=est,
            )
        )
        self.save(state)

    def scrub_keyword_from_sessions(self, account_id: str, member_id: str, keyword: str) -> int:
        """Ensure forgotten facts do not linger inside saved session summaries or turn buffers."""
        kw = keyword.lower().strip()
        if not kw:
            return 0
        conn = get_connection(self.db_path)
        updated = 0
        try:
            rows = conn.execute(
                "SELECT session_id, state_json FROM session_states WHERE account_id = ? AND member_id = ?",
                (account_id, member_id),
            ).fetchall()
            for row in rows:
                state = ConversationState.model_validate_json(row["state_json"])
                changed = False
                if kw in state.running_summary.lower():
                    kept_lines = [ln for ln in state.running_summary.splitlines() if kw not in ln.lower()]
                    state.running_summary = "\n".join(kept_lines)
                    changed = True
                filtered_turns = [t for t in state.turns if kw not in t.content.lower()]
                if len(filtered_turns) != len(state.turns):
                    state.turns = filtered_turns
                    changed = True
                if changed:
                    conn.execute(
                        "UPDATE session_states SET state_json = ?, updated_at = ? WHERE session_id = ?",
                        (state.model_dump_json(), datetime.now(timezone.utc).isoformat(), row["session_id"]),
                    )
                    updated += 1
            conn.commit()
        finally:
            conn.close()
        return updated
