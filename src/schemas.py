"""Pydantic schemas for structured LLM outputs, tools, memory, and conversation state."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


IntentType = Literal[
    "check_warranty",
    "check_slots",
    "book_visit",
    "reschedule_visit",
    "cancel_visit",
    "visit_status",
    "policy_faq",
    "memory_recall",
    "memory_save",
    "memory_forget",
    "update_shared_fact",
    "confirm_action",
    "deny_action",
    "multi_intent",
    "greeting",
    "out_of_scope",
]


class ExtractedEntities(BaseModel):
    """Structured slots extracted from a customer message."""

    appliance_id: str | None = None
    appliance_type: str | None = None
    brand: str | None = None
    issue_description: str | None = None
    preferred_date: str | None = None
    preferred_time: str | None = None
    slot_id: str | None = None
    visit_id: str | None = None
    new_address: str | None = None
    memory_key: str | None = None
    memory_value: str | None = None
    memory_scope: Literal["shared", "private"] | None = None
    policy_topic: str | None = None
    target_member_name: str | None = None


class ParsedTurn(BaseModel):
    """Structured understanding output produced by the LLM on each turn (Task 2)."""

    intent: IntentType
    sub_intents: list[str] = Field(default_factory=list)
    entities: ExtractedEntities = Field(default_factory=ExtractedEntities)
    missing_fields: list[str] = Field(default_factory=list)
    is_multi_intent: bool = False
    requires_tool: bool = False
    requires_confirmation: bool = False
    out_of_scope: bool = False
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    reasoning_summary: str = ""
    reply_if_no_tool: str = ""

    @field_validator("sub_intents", "missing_fields", mode="before")
    @classmethod
    def _none_to_list(cls, v: Any) -> Any:
        return [] if v is None else v

    @field_validator("reasoning_summary", "reply_if_no_tool", mode="before")
    @classmethod
    def _none_to_str(cls, v: Any) -> Any:
        return "" if v is None else v


class ReActStepOutput(BaseModel):
    """Single step emitted by the ReAct agent (Task 3)."""

    thought: str
    action: Literal[
        "call_tool",
        "ask_clarification",
        "request_confirmation",
        "final_answer",
    ]
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    response_text: str = ""

    @field_validator("tool_args", mode="before")
    @classmethod
    def _none_to_dict(cls, v: Any) -> Any:
        return {} if v is None else v

    @field_validator("response_text", mode="before")
    @classmethod
    def _none_to_empty_str(cls, v: Any) -> Any:
        return "" if v is None else v


class ToolResult(BaseModel):
    """Normalized return envelope from every domain/memory tool."""

    success: bool
    tool_name: str
    data: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None
    message: str = ""
    mutated_db: bool = False


class MemoryItem(BaseModel):
    """Persistent memory item supporting V08 shared vs private family separation."""

    memory_id: str
    account_id: str
    member_id: str | None = None  # None when scope == "shared"
    scope: Literal["shared", "private"]
    category: Literal["preference", "fact", "episodic", "address", "plan"]
    memory_key: str
    content: str
    importance: float = Field(default=0.7, ge=0.0, le=1.0)
    session_date: str
    created_at: str
    updated_at: str
    is_active: bool = True


class PendingAction(BaseModel):
    """Action waiting for explicit customer confirmation before mutating DB."""

    action_id: str
    tool_name: str
    tool_args: dict[str, Any]
    summary_for_user: str
    idempotency_key: str
    created_at: str


class PendingMemoryConsent(BaseModel):
    """Personal preference awaiting explicit user permission before saving (Task 4d)."""

    memory_key: str
    content: str
    category: Literal["preference", "fact", "episodic", "address", "plan"] = "preference"
    scope: Literal["shared", "private"] = "private"


class TurnMessage(BaseModel):
    """Single message stored in short-term history."""

    role: Literal["user", "assistant"]
    content: str
    timestamp: str
    tokens_est: int = 0


class ReactCheckpoint(BaseModel):
    """Persisted intermediate state for mid-task crash/restart recovery (Task 3d)."""

    task_id: str
    user_message: str
    step_index: int
    observations: list[dict[str, Any]] = Field(default_factory=list)
    completed: bool = False


class ConversationState(BaseModel):
    """External conversation state stored outside the LLM (Task 4a)."""

    session_id: str
    account_id: str
    member_id: str
    session_date: str
    active_intent: str | None = None
    collected_slots: dict[str, Any] = Field(default_factory=dict)
    pending_action: PendingAction | None = None
    pending_memory_consent: PendingMemoryConsent | None = None
    running_summary: str = ""
    turns: list[TurnMessage] = Field(default_factory=list)
    react_checkpoint: ReactCheckpoint | None = None
    updated_at: str = ""
