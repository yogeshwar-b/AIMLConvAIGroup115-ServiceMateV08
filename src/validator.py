"""Code-level output validation, business-rule checking, and recovery (Task 2c)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from pydantic import BaseModel, ValidationError

from src.schemas import ParsedTurn, ReActStepOutput

T = TypeVar("T", bound=BaseModel)


@dataclass
class ValidationOutcome:
    """Result of validating and optionally recovering a raw LLM response."""

    ok: bool
    model: BaseModel | None
    errors: list[str]
    recovered: bool
    recovery_method: str


def extract_json_object(raw_text: str) -> str:
    """Strip markdown code fences and isolate the outermost balanced JSON object."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    # Remove common trailing commas before } or ]
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    return cleaned


def check_parsed_turn_business_rules(parsed: ParsedTurn) -> list[str]:
    """Verify domain business rules on ParsedTurn beyond JSON syntax."""
    errors: list[str] = []
    if parsed.out_of_scope and parsed.requires_tool:
        errors.append("Out-of-scope turns must have requires_tool=false.")
    if parsed.intent in ("book_visit", "cancel_visit", "reschedule_visit", "update_shared_fact"):
        if not parsed.requires_confirmation and not parsed.missing_fields:
            errors.append(f"Mutating intent '{parsed.intent}' must set requires_confirmation=true.")
    if parsed.entities.preferred_date:
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", parsed.entities.preferred_date):
            errors.append("preferred_date must follow YYYY-MM-DD format.")
    # Prevent hallucinated completion claims inside reply_if_no_tool
    if parsed.reply_if_no_tool and not parsed.requires_tool:
        bad_claims = ("booking is confirmed", "visit has been booked", "successfully cancelled", "appointment confirmed")
        low = parsed.reply_if_no_tool.lower()
        if any(phrase in low for phrase in bad_claims):
            errors.append("Cannot claim booking/cancellation succeeded when no tool was executed.")
    return errors


def check_react_business_rules(step: ReActStepOutput) -> list[str]:
    """Verify ReAct step constraints in code."""
    errors: list[str] = []
    if step.action == "call_tool" and not step.tool_name:
        errors.append("action='call_tool' requires a non-empty tool_name.")
    if step.action in ("final_answer", "ask_clarification", "request_confirmation") and not step.response_text.strip():
        errors.append(f"action='{step.action}' requires non-empty response_text.")
    return errors


def validate_and_recover(
    *,
    raw_text: str,
    schema_cls: type[T],
    retry_fn: Callable[[str], str] | None = None,
    max_retries: int = 2,
) -> ValidationOutcome:
    """Validate raw LLM text against Pydantic + domain rules, recovering via repair or re-prompt."""
    all_errors: list[str] = []
    candidate_text = raw_text
    recovered = False
    method = "none"

    for attempt in range(max_retries + 1):
        json_str = extract_json_object(candidate_text)
        if json_str != candidate_text.strip():
            recovered = True
            method = "deterministic_json_repair"

        try:
            data: Any = json.loads(json_str)
            obj = schema_cls.model_validate(data)
            rule_errors: list[str] = []
            if isinstance(obj, ParsedTurn):
                rule_errors = check_parsed_turn_business_rules(obj)
            elif isinstance(obj, ReActStepOutput):
                rule_errors = check_react_business_rules(obj)

            if not rule_errors:
                return ValidationOutcome(
                    ok=True,
                    model=obj,
                    errors=all_errors,
                    recovered=recovered or attempt > 0,
                    recovery_method="reprompt_repair" if attempt > 0 else method,
                )
            all_errors.extend(rule_errors)
            err_msg = "; ".join(rule_errors)
        except (json.JSONDecodeError, ValidationError) as exc:
            err_msg = str(exc)
            all_errors.append(err_msg[:200])

        if retry_fn is None or attempt >= max_retries:
            break
        candidate_text = retry_fn(
            f"Your previous JSON failed validation with error: {err_msg}. "
            "Return ONLY a corrected JSON object matching the exact schema."
        )
        recovered = True
        method = "reprompt_repair"

    return ValidationOutcome(
        ok=False,
        model=None,
        errors=all_errors,
        recovered=False,
        recovery_method="fallback_needed",
    )
