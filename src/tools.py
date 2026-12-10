"""Validated domain and memory tools for Appliance Repair ServiceMate (Task 3a & Task 6)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field, ValidationError

from src.db import get_connection
from src.logger import RunLogger
from src.privacy import PrivacyViolationError, assert_account_ownership
from src.schemas import ToolResult


# ---------------------------------------------------------------------------
# Tool Input Schemas (strict validation before DB execution)
# ---------------------------------------------------------------------------

class EmptyInput(BaseModel):
    pass


class CheckWarrantyInput(BaseModel):
    appliance_id: str = Field(..., min_length=3)
    as_of_date: str = Field(default="2026-11-15", pattern=r"^\d{4}-\d{2}-\d{2}$")


class CheckSlotsInput(BaseModel):
    preferred_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    appliance_type: str | None = None


class BookVisitInput(BaseModel):
    appliance_id: str = Field(..., min_length=3)
    slot_id: str = Field(..., min_length=3)
    issue_description: str = Field(..., min_length=3, max_length=240)
    confirm: bool = False
    idempotency_key: str | None = None


class CancelVisitInput(BaseModel):
    visit_id: str = Field(..., min_length=3)
    confirm: bool = False
    idempotency_key: str | None = None


class RescheduleVisitInput(BaseModel):
    visit_id: str = Field(..., min_length=3)
    new_slot_id: str = Field(..., min_length=3)
    confirm: bool = False
    idempotency_key: str | None = None


class VisitStatusInput(BaseModel):
    visit_id: str | None = None


class PolicyInput(BaseModel):
    topic: str = Field(..., min_length=2)


class UpdateAddressInput(BaseModel):
    new_address: str = Field(..., min_length=6, max_length=200)
    confirm: bool = False
    idempotency_key: str | None = None


class SaveMemoryInput(BaseModel):
    memory_key: str = Field(..., min_length=2, max_length=60)
    content: str = Field(..., min_length=2, max_length=240)
    scope: str = Field(default="private", pattern=r"^(shared|private)$")
    category: str = Field(default="preference")
    importance: float = Field(default=0.8, ge=0.0, le=1.0)
    session_date: str = Field(default="2026-11-15", pattern=r"^\d{4}-\d{2}-\d{2}$")
    user_consented: bool = False


class ForgetMemoryInput(BaseModel):
    keyword_or_key: str = Field(..., min_length=2)


# ---------------------------------------------------------------------------
# Tool Registry & Executor
# ---------------------------------------------------------------------------

MUTATING_TOOLS = {
    "book_technician_visit",
    "cancel_visit",
    "reschedule_visit",
    "update_shared_address",
}


class ToolExecutor:
    """Executes ServiceMate tools with ownership checks, confirmation, idempotency, and logging."""

    def __init__(
        self,
        *,
        db_path: Path | None = None,
        logger: RunLogger | None = None,
        fault_injection: dict[str, str] | None = None,
    ) -> None:
        self.db_path = db_path
        self.logger = logger or RunLogger()
        # Optional fault injection mapping {tool_name: error_code} for Task 3d failure tests
        self.fault_injection = fault_injection or {}

    def _compute_idempotency_key(self, tool_name: str, account_id: str, payload: dict[str, Any]) -> str:
        clean = {k: v for k, v in payload.items() if k not in ("confirm", "idempotency_key")}
        raw = json.dumps({"tool": tool_name, "account_id": account_id, "payload": clean}, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def execute(
        self,
        *,
        tool_name: str,
        raw_args: dict[str, Any],
        account_id: str,
        member_id: str,
        session_date: str,
        run_id: str = "manual",
        experiment: str = "interactive",
        session_id: str = "manual",
        turn_id: int = 1,
    ) -> ToolResult:
        """Validate inputs, enforce privacy/safety gates, run tool, and log every call."""
        t0 = time.perf_counter()
        handlers: dict[str, tuple[type[BaseModel], Callable[..., ToolResult]]] = {
            "get_account_overview": (EmptyInput, self._get_account_overview),
            "list_appliances": (EmptyInput, self._list_appliances),
            "check_warranty": (CheckWarrantyInput, self._check_warranty),
            "check_technician_slots": (CheckSlotsInput, self._check_technician_slots),
            "book_technician_visit": (BookVisitInput, self._book_technician_visit),
            "cancel_visit": (CancelVisitInput, self._cancel_visit),
            "reschedule_visit": (RescheduleVisitInput, self._reschedule_visit),
            "get_visit_status": (VisitStatusInput, self._get_visit_status),
            "get_policy": (PolicyInput, self._get_policy),
            "update_shared_address": (UpdateAddressInput, self._update_shared_address),
            "save_memory": (SaveMemoryInput, self._save_memory),
            "forget_memory": (ForgetMemoryInput, self._forget_memory),
            "list_my_memories": (EmptyInput, self._list_my_memories),
        }

        if tool_name not in handlers:
            result = ToolResult(
                success=False,
                tool_name=tool_name,
                error_code="UNKNOWN_TOOL",
                message=f"Unknown tool '{tool_name}'.",
            )
            self._log(run_id, experiment, session_id, account_id, member_id, turn_id, result, t0)
            return result

        # Fault injection check for testing domain/backend failures (Task 3d)
        if tool_name in self.fault_injection:
            err = self.fault_injection[tool_name]
            result = ToolResult(
                success=False,
                tool_name=tool_name,
                error_code=err,
                message=f"Simulated backend failure ({err}) while running {tool_name}.",
            )
            self._log(run_id, experiment, session_id, account_id, member_id, turn_id, result, t0)
            return result

        schema_cls, fn = handlers[tool_name]
        try:
            validated = schema_cls(**raw_args)
        except ValidationError as exc:
            result = ToolResult(
                success=False,
                tool_name=tool_name,
                error_code="INVALID_INPUT",
                message=f"Input validation failed: {exc.errors()[0]['msg']}",
            )
            self._log(run_id, experiment, session_id, account_id, member_id, turn_id, result, t0)
            return result

        conn = get_connection(self.db_path)
        try:
            result = fn(conn, validated, account_id=account_id, member_id=member_id, session_date=session_date)
            conn.commit()
        except PrivacyViolationError as exc:
            conn.rollback()
            result = ToolResult(
                success=False,
                tool_name=tool_name,
                error_code="PRIVACY_DENIED",
                message=str(exc),
            )
        except Exception as exc:
            conn.rollback()
            result = ToolResult(
                success=False,
                tool_name=tool_name,
                error_code="TOOL_EXECUTION_ERROR",
                message=f"Unexpected error: {exc}",
            )
        finally:
            conn.close()

        self._log(run_id, experiment, session_id, account_id, member_id, turn_id, result, t0)
        return result

    def _log(
        self,
        run_id: str,
        experiment: str,
        session_id: str,
        account_id: str,
        member_id: str,
        turn_id: int,
        result: ToolResult,
        t0: float,
    ) -> None:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.logger.log_tool_call(
            run_id=run_id,
            experiment=experiment,
            session_id=session_id,
            account_id=account_id,
            member_id=member_id,
            turn_id=turn_id,
            tool_name=result.tool_name,
            success=result.success,
            mutated_db=result.mutated_db,
            latency_ms=latency_ms,
            error_code=result.error_code,
            summary=result.message[:120],
        )

    # -----------------------------------------------------------------------
    # Tool implementations
    # -----------------------------------------------------------------------

    def _get_account_overview(
        self, conn: sqlite3.Connection, _args: EmptyInput, *, account_id: str, member_id: str, session_date: str
    ) -> ToolResult:
        acc = conn.execute("SELECT * FROM family_accounts WHERE account_id = ?", (account_id,)).fetchone()
        mem = conn.execute("SELECT * FROM family_members WHERE member_id = ?", (member_id,)).fetchone()
        if not acc or not mem:
            return ToolResult(success=False, tool_name="get_account_overview", error_code="NOT_FOUND", message="Account or member not found.")
        return ToolResult(
            success=True,
            tool_name="get_account_overview",
            data={
                "account_id": acc["account_id"],
                "family_name": acc["family_name"],
                "address": acc["address"],
                "service_plan": acc["service_plan"],
                "active_member_id": mem["member_id"],
                "active_member_name": mem["name"],
                "preferred_contact": mem["preferred_contact"],
            },
            message=f"Loaded account {acc['account_id']} for member {mem['name']}.",
        )

    def _list_appliances(
        self, conn: sqlite3.Connection, _args: EmptyInput, *, account_id: str, member_id: str, session_date: str
    ) -> ToolResult:
        rows = conn.execute("SELECT * FROM appliances WHERE account_id = ? ORDER BY appliance_id", (account_id,)).fetchall()
        appliances = [dict(r) for r in rows]
        return ToolResult(
            success=True,
            tool_name="list_appliances",
            data={"appliances": appliances},
            message=f"Found {len(appliances)} registered appliances for account {account_id}.",
        )

    def _check_warranty(
        self, conn: sqlite3.Connection, args: CheckWarrantyInput, *, account_id: str, member_id: str, session_date: str
    ) -> ToolResult:
        row = conn.execute("SELECT * FROM appliances WHERE appliance_id = ?", (args.appliance_id,)).fetchone()
        if not row:
            return ToolResult(
                success=False,
                tool_name="check_warranty",
                error_code="APPLIANCE_NOT_FOUND",
                message=f"Appliance ID {args.appliance_id} does not exist.",
            )
        assert_account_ownership(account_id, row["account_id"], f"Appliance {args.appliance_id}")
        acc = conn.execute("SELECT service_plan FROM family_accounts WHERE account_id = ?", (account_id,)).fetchone()
        check_date = args.as_of_date or session_date
        in_warranty = row["warranty_expiry"] >= check_date
        plan = acc["service_plan"] if acc else "Standard Care"
        visit_fee = 0 if in_warranty else (399 if "Gold" in plan else 499)
        return ToolResult(
            success=True,
            tool_name="check_warranty",
            data={
                "appliance_id": row["appliance_id"],
                "appliance_type": row["appliance_type"],
                "brand_model": row["brand_model"],
                "warranty_expiry": row["warranty_expiry"],
                "in_warranty": in_warranty,
                "service_plan": plan,
                "estimated_visit_fee_inr": visit_fee,
            },
            message=(
                f"{row['appliance_type']} ({row['appliance_id']}) is "
                f"{'IN warranty' if in_warranty else 'OUT of warranty'} as of {check_date}. "
                f"Visit fee under {plan}: INR {visit_fee}."
            ),
        )

    def _check_technician_slots(
        self, conn: sqlite3.Connection, args: CheckSlotsInput, *, account_id: str, member_id: str, session_date: str
    ) -> ToolResult:
        query = "SELECT * FROM technician_slots WHERE is_available = 1"
        params: list[Any] = []
        if args.preferred_date:
            query += " AND slot_date = ?"
            params.append(args.preferred_date)
        else:
            query += " AND slot_date >= ?"
            params.append(session_date)
        query += " ORDER BY slot_date, time_window"
        rows = [dict(r) for r in conn.execute(query, params).fetchall()]
        if args.appliance_type and rows:
            # Prefer specialty match first, while keeping General Appliances available
            t_low = args.appliance_type.lower()
            rows.sort(
                key=lambda r: 0
                if (t_low in r["specialty"].lower() or ("ac" in t_low and "ac" in r["specialty"].lower()))
                else (1 if "general" in r["specialty"].lower() else 2)
            )
        return ToolResult(
            success=True,
            tool_name="check_technician_slots",
            data={"available_slots": rows},
            message=f"Found {len(rows)} available technician slots.",
        )

    def _check_idempotency(self, conn: sqlite3.Connection, key: str) -> ToolResult | None:
        row = conn.execute("SELECT result_json FROM idempotency_keys WHERE idempotency_key = ?", (key,)).fetchone()
        if not row:
            return None
        cached = json.loads(row["result_json"])
        cached["mutated_db"] = False
        cached["data"]["idempotent_replay"] = True
        return ToolResult(**cached)

    def _store_idempotency(self, conn: sqlite3.Connection, key: str, result: ToolResult) -> None:
        conn.execute(
            "INSERT OR IGNORE INTO idempotency_keys (idempotency_key, tool_name, result_json, created_at) VALUES (?, ?, ?, ?)",
            (key, result.tool_name, result.model_dump_json(), datetime.now(timezone.utc).isoformat()),
        )

    def _book_technician_visit(
        self, conn: sqlite3.Connection, args: BookVisitInput, *, account_id: str, member_id: str, session_date: str
    ) -> ToolResult:
        app = conn.execute("SELECT * FROM appliances WHERE appliance_id = ?", (args.appliance_id,)).fetchone()
        if not app:
            return ToolResult(success=False, tool_name="book_technician_visit", error_code="APPLIANCE_NOT_FOUND", message=f"Appliance {args.appliance_id} not found.")
        assert_account_ownership(account_id, app["account_id"], f"Appliance {args.appliance_id}")

        slot = conn.execute("SELECT * FROM technician_slots WHERE slot_id = ?", (args.slot_id,)).fetchone()
        if not slot:
            return ToolResult(success=False, tool_name="book_technician_visit", error_code="SLOT_NOT_FOUND", message=f"Slot {args.slot_id} does not exist.")

        # Idempotency check BEFORE checking slot availability in case of repeat request
        idem_key = args.idempotency_key or self._compute_idempotency_key("book_technician_visit", account_id, args.model_dump())
        cached = self._check_idempotency(conn, idem_key)
        if cached:
            cached.message = f"Existing booking reused (no duplicate created): {cached.data.get('visit_id')}."
            return cached

        if slot["is_available"] == 0:
            return ToolResult(
                success=False,
                tool_name="book_technician_visit",
                error_code="SLOT_UNAVAILABLE",
                message=f"Slot {args.slot_id} on {slot['slot_date']} ({slot['time_window']}) is already booked. Please check another slot.",
            )

        # Proactive warranty + fee calculation (Task 6 own improvement)
        acc = conn.execute("SELECT service_plan, address FROM family_accounts WHERE account_id = ?", (account_id,)).fetchone()
        in_warranty = app["warranty_expiry"] >= session_date
        plan = acc["service_plan"] if acc else "Standard Care"
        fee = 0 if in_warranty else (399 if "Gold" in plan else 499)

        if not args.confirm:
            return ToolResult(
                success=False,
                tool_name="book_technician_visit",
                error_code="CONFIRMATION_REQUIRED",
                data={
                    "preview": {
                        "appliance_id": app["appliance_id"],
                        "appliance_type": app["appliance_type"],
                        "slot_id": slot["slot_id"],
                        "visit_date": slot["slot_date"],
                        "time_window": slot["time_window"],
                        "technician": slot["technician_name"],
                        "address": acc["address"] if acc else "",
                        "in_warranty": in_warranty,
                        "estimated_fee_inr": fee,
                        "idempotency_key": idem_key,
                    }
                },
                message=(
                    f"Confirmation required: book {app['appliance_type']} ({app['appliance_id']}) "
                    f"on {slot['slot_date']} ({slot['time_window']}) with {slot['technician_name']}? "
                    f"Estimated visit fee: INR {fee} ({'In warranty' if in_warranty else plan + ' out-of-warranty rate'})."
                ),
            )

        visit_id = f"VIS-{uuid.uuid4().hex[:6].upper()}"
        now = datetime.now(timezone.utc).isoformat()
        conn.execute("UPDATE technician_slots SET is_available = 0 WHERE slot_id = ?", (slot["slot_id"],))
        conn.execute(
            """
            INSERT INTO visits (
                visit_id, account_id, booked_by_member_id, appliance_id, slot_id,
                visit_date, time_window, issue_description, estimated_fee_inr, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'Scheduled', ?)
            """,
            (
                visit_id,
                account_id,
                member_id,
                app["appliance_id"],
                slot["slot_id"],
                slot["slot_date"],
                slot["time_window"],
                args.issue_description,
                fee,
                now,
            ),
        )
        result = ToolResult(
            success=True,
            tool_name="book_technician_visit",
            mutated_db=True,
            data={
                "visit_id": visit_id,
                "appliance_id": app["appliance_id"],
                "slot_id": slot["slot_id"],
                "visit_date": slot["slot_date"],
                "time_window": slot["time_window"],
                "technician": slot["technician_name"],
                "estimated_fee_inr": fee,
                "status": "Scheduled",
                "idempotency_key": idem_key,
            },
            message=f"Booked visit {visit_id} for {app['appliance_type']} on {slot['slot_date']} ({slot['time_window']}). Fee: INR {fee}.",
        )
        self._store_idempotency(conn, idem_key, result)
        return result

    def _cancel_visit(
        self, conn: sqlite3.Connection, args: CancelVisitInput, *, account_id: str, member_id: str, session_date: str
    ) -> ToolResult:
        visit = conn.execute("SELECT * FROM visits WHERE visit_id = ?", (args.visit_id,)).fetchone()
        if not visit:
            return ToolResult(success=False, tool_name="cancel_visit", error_code="VISIT_NOT_FOUND", message=f"Visit {args.visit_id} not found.")
        assert_account_ownership(account_id, visit["account_id"], f"Visit {args.visit_id}")

        idem_key = args.idempotency_key or self._compute_idempotency_key("cancel_visit", account_id, args.model_dump())
        cached = self._check_idempotency(conn, idem_key)
        if cached:
            cached.message = f"Visit {args.visit_id} was already cancelled (no duplicate change)."
            return cached

        if visit["status"] != "Scheduled":
            return ToolResult(
                success=False,
                tool_name="cancel_visit",
                error_code="INVALID_VISIT_STATUS",
                message=f"Cannot cancel visit {args.visit_id} because its status is '{visit['status']}'.",
            )

        if not args.confirm:
            return ToolResult(
                success=False,
                tool_name="cancel_visit",
                error_code="CONFIRMATION_REQUIRED",
                data={"visit_id": visit["visit_id"], "visit_date": visit["visit_date"], "time_window": visit["time_window"], "idempotency_key": idem_key},
                message=f"Confirmation required: cancel scheduled visit {visit['visit_id']} on {visit['visit_date']} ({visit['time_window']})?",
            )

        conn.execute("UPDATE visits SET status = 'Cancelled' WHERE visit_id = ?", (visit["visit_id"],))
        conn.execute("UPDATE technician_slots SET is_available = 1 WHERE slot_id = ?", (visit["slot_id"],))
        result = ToolResult(
            success=True,
            tool_name="cancel_visit",
            mutated_db=True,
            data={"visit_id": visit["visit_id"], "status": "Cancelled", "idempotency_key": idem_key},
            message=f"Visit {visit['visit_id']} has been cancelled and slot {visit['slot_id']} released.",
        )
        self._store_idempotency(conn, idem_key, result)
        return result

    def _reschedule_visit(
        self, conn: sqlite3.Connection, args: RescheduleVisitInput, *, account_id: str, member_id: str, session_date: str
    ) -> ToolResult:
        visit = conn.execute("SELECT * FROM visits WHERE visit_id = ?", (args.visit_id,)).fetchone()
        if not visit:
            return ToolResult(success=False, tool_name="reschedule_visit", error_code="VISIT_NOT_FOUND", message=f"Visit {args.visit_id} not found.")
        assert_account_ownership(account_id, visit["account_id"], f"Visit {args.visit_id}")

        idem_key = args.idempotency_key or self._compute_idempotency_key("reschedule_visit", account_id, args.model_dump())
        cached = self._check_idempotency(conn, idem_key)
        if cached:
            return cached

        if visit["status"] != "Scheduled":
            return ToolResult(success=False, tool_name="reschedule_visit", error_code="INVALID_VISIT_STATUS", message=f"Only Scheduled visits can be rescheduled; current status is {visit['status']}.")

        new_slot = conn.execute("SELECT * FROM technician_slots WHERE slot_id = ?", (args.new_slot_id,)).fetchone()
        if not new_slot or new_slot["is_available"] == 0:
            return ToolResult(success=False, tool_name="reschedule_visit", error_code="SLOT_UNAVAILABLE", message=f"Target slot {args.new_slot_id} is unavailable.")

        if not args.confirm:
            return ToolResult(
                success=False,
                tool_name="reschedule_visit",
                error_code="CONFIRMATION_REQUIRED",
                message=f"Confirmation required: move visit {args.visit_id} to {new_slot['slot_date']} ({new_slot['time_window']})?",
            )

        conn.execute("UPDATE technician_slots SET is_available = 1 WHERE slot_id = ?", (visit["slot_id"],))
        conn.execute("UPDATE technician_slots SET is_available = 0 WHERE slot_id = ?", (new_slot["slot_id"],))
        conn.execute(
            "UPDATE visits SET slot_id = ?, visit_date = ?, time_window = ? WHERE visit_id = ?",
            (new_slot["slot_id"], new_slot["slot_date"], new_slot["time_window"], visit["visit_id"]),
        )
        result = ToolResult(
            success=True,
            tool_name="reschedule_visit",
            mutated_db=True,
            data={"visit_id": visit["visit_id"], "new_slot_id": new_slot["slot_id"], "visit_date": new_slot["slot_date"], "time_window": new_slot["time_window"]},
            message=f"Visit {visit['visit_id']} rescheduled to {new_slot['slot_date']} ({new_slot['time_window']}).",
        )
        self._store_idempotency(conn, idem_key, result)
        return result

    def _get_visit_status(
        self, conn: sqlite3.Connection, args: VisitStatusInput, *, account_id: str, member_id: str, session_date: str
    ) -> ToolResult:
        if args.visit_id:
            row = conn.execute("SELECT * FROM visits WHERE visit_id = ?", (args.visit_id,)).fetchone()
            if not row:
                return ToolResult(success=False, tool_name="get_visit_status", error_code="VISIT_NOT_FOUND", message=f"Visit {args.visit_id} not found.")
            assert_account_ownership(account_id, row["account_id"], f"Visit {args.visit_id}")
            return ToolResult(success=True, tool_name="get_visit_status", data={"visits": [dict(row)]}, message=f"Visit {row['visit_id']} status is {row['status']}.")
        rows = [dict(r) for r in conn.execute("SELECT * FROM visits WHERE account_id = ? ORDER BY visit_date DESC", (account_id,)).fetchall()]
        return ToolResult(success=True, tool_name="get_visit_status", data={"visits": rows}, message=f"Found {len(rows)} visits on account {account_id}.")

    def _get_policy(
        self, conn: sqlite3.Connection, args: PolicyInput, *, account_id: str, member_id: str, session_date: str
    ) -> ToolResult:
        t = args.topic.lower()
        rows = conn.execute("SELECT * FROM policies").fetchall()
        matched = [dict(r) for r in rows if t in r["topic"].lower() or t in r["title"].lower() or t in r["details"].lower()]
        if not matched:
            matched = [dict(r) for r in rows]
        return ToolResult(success=True, tool_name="get_policy", data={"policies": matched}, message=f"Retrieved {len(matched)} policy entries.")

    def _update_shared_address(
        self, conn: sqlite3.Connection, args: UpdateAddressInput, *, account_id: str, member_id: str, session_date: str
    ) -> ToolResult:
        if not args.confirm:
            return ToolResult(
                success=False,
                tool_name="update_shared_address",
                error_code="CONFIRMATION_REQUIRED",
                message=f"Confirmation required: update shared household address for {account_id} to '{args.new_address}'?",
            )
        idem_key = args.idempotency_key or self._compute_idempotency_key("update_shared_address", account_id, args.model_dump())
        cached = self._check_idempotency(conn, idem_key)
        if cached:
            return cached

        now = datetime.now(timezone.utc).isoformat()
        conn.execute("UPDATE family_accounts SET address = ?, updated_at = ? WHERE account_id = ?", (args.new_address, now, account_id))
        # Also supersede old shared address memory cleanly
        conn.execute(
            "UPDATE memories SET content = ?, updated_at = ?, session_date = ? WHERE account_id = ? AND scope = 'shared' AND memory_key = 'service_address' AND is_active = 1",
            (args.new_address, now, session_date, account_id),
        )
        result = ToolResult(
            success=True,
            tool_name="update_shared_address",
            mutated_db=True,
            data={"account_id": account_id, "address": args.new_address},
            message=f"Updated shared household address for account {account_id}.",
        )
        self._store_idempotency(conn, idem_key, result)
        return result

    def _save_memory(
        self, conn: sqlite3.Connection, args: SaveMemoryInput, *, account_id: str, member_id: str, session_date: str
    ) -> ToolResult:
        if not args.user_consented:
            return ToolResult(
                success=False,
                tool_name="save_memory",
                error_code="CONSENT_REQUIRED",
                message="Privacy rule: please ask the customer before saving personal preferences.",
            )
        now = datetime.now(timezone.utc).isoformat()
        target_member = None if args.scope == "shared" else member_id
        # Replace/update existing active fact with same key in same scope (Task 4c fact update)
        if target_member is None:
            conn.execute(
                "UPDATE memories SET is_active = 0, updated_at = ? WHERE account_id = ? AND scope = 'shared' AND memory_key = ? AND is_active = 1",
                (now, account_id, args.memory_key),
            )
        else:
            conn.execute(
                "UPDATE memories SET is_active = 0, updated_at = ? WHERE account_id = ? AND member_id = ? AND scope = 'private' AND memory_key = ? AND is_active = 1",
                (now, account_id, target_member, args.memory_key),
            )
        mem_id = f"MEM-{uuid.uuid4().hex[:8].upper()}"
        conn.execute(
            """
            INSERT INTO memories (
                memory_id, account_id, member_id, scope, category, memory_key, content,
                importance, session_date, created_at, updated_at, is_active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (mem_id, account_id, target_member, args.scope, args.category, args.memory_key, args.content, args.importance, args.session_date or session_date, now, now),
        )
        return ToolResult(
            success=True,
            tool_name="save_memory",
            mutated_db=True,
            data={"memory_id": mem_id, "scope": args.scope, "memory_key": args.memory_key},
            message=f"Saved {args.scope} memory '{args.memory_key}'.",
        )

    def _forget_memory(
        self, conn: sqlite3.Connection, args: ForgetMemoryInput, *, account_id: str, member_id: str, session_date: str
    ) -> ToolResult:
        kw = f"%{args.keyword_or_key.lower()}%"
        # Hard-delete from BOTH active/archived memories AND episodic events for current member (or explicit shared key if owned)
        cur1 = conn.execute(
            """
            DELETE FROM memories
            WHERE account_id = ?
              AND ((scope = 'private' AND member_id = ?) OR scope = 'shared')
              AND (LOWER(memory_key) LIKE ? OR LOWER(content) LIKE ?)
            """,
            (account_id, member_id, kw, kw),
        )
        cur2 = conn.execute(
            """
            DELETE FROM episodic_events
            WHERE account_id = ?
              AND ((scope = 'private' AND member_id = ?) OR scope = 'shared')
              AND (LOWER(summary) LIKE ? OR LOWER(related_keys) LIKE ?)
            """,
            (account_id, member_id, kw, kw),
        )
        removed = cur1.rowcount + cur2.rowcount
        return ToolResult(
            success=True,
            tool_name="forget_memory",
            mutated_db=removed > 0,
            data={"deleted_rows": removed, "query": args.keyword_or_key},
            message=(
                f"Permanently removed {removed} matching memory record(s) for '{args.keyword_or_key}'."
                if removed > 0
                else f"No matching memory found for '{args.keyword_or_key}'."
            ),
        )

    def _list_my_memories(
        self, conn: sqlite3.Connection, _args: EmptyInput, *, account_id: str, member_id: str, session_date: str
    ) -> ToolResult:
        rows = conn.execute(
            """
            SELECT * FROM memories
            WHERE account_id = ? AND is_active = 1
              AND (scope = 'shared' OR (scope = 'private' AND member_id = ?))
            ORDER BY scope DESC, updated_at DESC
            """,
            (account_id, member_id),
        ).fetchall()
        return ToolResult(
            success=True,
            tool_name="list_my_memories",
            data={"memories": [dict(r) for r in rows]},
            message=f"Retrieved {len(rows)} scoped memory records.",
        )
