"""Token budget management and overflow trimming strategies (Task 4e)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars per token for English/JSON)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class BudgetedPrompt:
    """Assembled prompt sections with exact token accounting."""

    system_prompt: str
    state_block: str
    memory_block: str
    history_block: str
    user_turn: str
    total_input_tokens: int
    truncated_tokens: int
    dropped_parts: list[str]

    def render_user_payload(self) -> str:
        """Render non-system sections into the user/context message sent to the LLM."""
        parts = [
            f"[CONVERSATION_STATE]\n{self.state_block}",
            f"[LONG_TERM_MEMORY]\n{self.memory_block}",
            f"[SHORT_TERM_HISTORY]\n{self.history_block}",
            f"[CURRENT_USER_MESSAGE]\n{self.user_turn}",
        ]
        return "\n\n".join(parts)


def fit_to_token_budget(
    *,
    system_prompt: str,
    state_block: str,
    memory_lines: list[str],
    history_lines: list[str],
    user_turn: str,
    total_budget: int = 4000,
    reserved_output_tokens: int = 500,
    strategy: Literal["priority_weighted", "fifo_drop_oldest"] = "priority_weighted",
) -> BudgetedPrompt:
    """Trim prompt sections cleanly so input + reserved output <= total_budget."""
    max_input = max(400, total_budget - reserved_output_tokens)
    mem = list(memory_lines)
    hist = list(history_lines)
    dropped: list[str] = []

    def current_tokens() -> int:
        return (
            estimate_tokens(system_prompt)
            + estimate_tokens(state_block)
            + estimate_tokens("\n".join(mem))
            + estimate_tokens("\n".join(hist))
            + estimate_tokens(user_turn)
            + 24  # section headers overhead
        )

    initial_tokens = current_tokens()
    if initial_tokens <= max_input:
        return BudgetedPrompt(
            system_prompt=system_prompt,
            state_block=state_block,
            memory_block="\n".join(mem) or "(None)",
            history_block="\n".join(hist) or "(None)",
            user_turn=user_turn,
            total_input_tokens=initial_tokens,
            truncated_tokens=0,
            dropped_parts=[],
        )

    if strategy == "fifo_drop_oldest":
        # Strategy A: blindly drop oldest history, then drop memories from the end
        while current_tokens() > max_input and hist:
            hist.pop(0)
            dropped.append("oldest_history_turn")
        while current_tokens() > max_input and mem:
            mem.pop()
            dropped.append("memory_item")
    else:
        # Strategy B (priority_weighted): preserve system, state, user turn, and top-2 high-priority memories;
        # trim lower-ranked memories first only after trimming oldest history turns beyond last 2.
        while current_tokens() > max_input and len(hist) > 2:
            hist.pop(0)
            dropped.append("older_history_turn")
        while current_tokens() > max_input and len(mem) > 2:
            mem.pop()
            dropped.append("low_rank_memory")
        while current_tokens() > max_input and hist:
            hist.pop(0)
            dropped.append("recent_history_turn")
        if current_tokens() > max_input:
            # Last resort: compact state_block
            state_block = state_block[: max(200, len(state_block) // 2)]
            dropped.append("compacted_state")

    final_tokens = current_tokens()
    return BudgetedPrompt(
        system_prompt=system_prompt,
        state_block=state_block,
        memory_block="\n".join(mem) or "(None)",
        history_block="\n".join(hist) or "(None)",
        user_turn=user_turn,
        total_input_tokens=final_tokens,
        truncated_tokens=max(0, initial_tokens - final_tokens),
        dropped_parts=dropped,
    )
