"""SQLite database initialization and synthetic seed data for Appliance Repair (V08)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from src.config import get_settings


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS family_accounts (
    account_id TEXT PRIMARY KEY,
    family_name TEXT NOT NULL,
    address TEXT NOT NULL,
    service_plan TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS family_members (
    member_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    name TEXT NOT NULL,
    role TEXT NOT NULL,
    preferred_contact TEXT NOT NULL,
    FOREIGN KEY (account_id) REFERENCES family_accounts(account_id)
);

CREATE TABLE IF NOT EXISTS appliances (
    appliance_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    appliance_type TEXT NOT NULL,
    brand_model TEXT NOT NULL,
    purchase_date TEXT NOT NULL,
    warranty_expiry TEXT NOT NULL,
    FOREIGN KEY (account_id) REFERENCES family_accounts(account_id)
);

CREATE TABLE IF NOT EXISTS technician_slots (
    slot_id TEXT PRIMARY KEY,
    slot_date TEXT NOT NULL,
    time_window TEXT NOT NULL,
    technician_name TEXT NOT NULL,
    specialty TEXT NOT NULL,
    is_available INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS visits (
    visit_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    booked_by_member_id TEXT NOT NULL,
    appliance_id TEXT NOT NULL,
    slot_id TEXT NOT NULL,
    visit_date TEXT NOT NULL,
    time_window TEXT NOT NULL,
    issue_description TEXT NOT NULL,
    estimated_fee_inr INTEGER NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (account_id) REFERENCES family_accounts(account_id),
    FOREIGN KEY (booked_by_member_id) REFERENCES family_members(member_id),
    FOREIGN KEY (appliance_id) REFERENCES appliances(appliance_id)
);

CREATE TABLE IF NOT EXISTS policies (
    topic TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    details TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    memory_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    member_id TEXT,
    scope TEXT NOT NULL CHECK(scope IN ('shared', 'private')),
    category TEXT NOT NULL,
    memory_key TEXT NOT NULL,
    content TEXT NOT NULL,
    importance REAL NOT NULL DEFAULT 0.7,
    session_date TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS episodic_events (
    event_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    member_id TEXT,
    scope TEXT NOT NULL CHECK(scope IN ('shared', 'private')),
    session_date TEXT NOT NULL,
    summary TEXT NOT NULL,
    related_keys TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS session_states (
    session_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    member_id TEXT NOT NULL,
    state_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS idempotency_keys (
    idempotency_key TEXT PRIMARY KEY,
    tool_name TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with row dictionary support and foreign keys enabled."""
    target = db_path or get_settings().db_path
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path | None = None, reset: bool = False) -> Path:
    """Create schema and seed synthetic data (optionally resetting an existing DB)."""
    target = db_path or get_settings().db_path
    if reset and target.exists():
        target.unlink()
    conn = get_connection(target)
    try:
        conn.executescript(SCHEMA_SQL)
        count = conn.execute("SELECT COUNT(*) FROM family_accounts").fetchone()[0]
        if count == 0:
            _seed_data(conn)
        conn.commit()
    finally:
        conn.close()
    return target


def _seed_data(conn: sqlite3.Connection) -> None:
    """Populate synthetic appliance repair data for two family accounts."""
    conn.executemany(
        "INSERT INTO family_accounts (account_id, family_name, address, service_plan, updated_at) VALUES (?, ?, ?, ?, ?)",
        [
            ("FAM-1001", "Sharma Household", "Flat 402, Greenview Residency, Sector 14, Pune", "Gold Care Plus", "2026-11-01T09:00:00"),
            ("FAM-1002", "Verma Household", "House 19, Lakeview Enclave, Whitefield, Bengaluru", "Standard Care", "2026-11-01T09:00:00"),
        ],
    )

    conn.executemany(
        "INSERT INTO family_members (member_id, account_id, name, role, preferred_contact) VALUES (?, ?, ?, ?, ?)",
        [
            ("MEM-1001-A", "FAM-1001", "Aarav", "Primary", "SMS"),
            ("MEM-1001-B", "FAM-1001", "Meera", "Family Member", "WhatsApp"),
            ("MEM-1002-A", "FAM-1002", "Rohan", "Primary", "Call"),
            ("MEM-1002-B", "FAM-1002", "Priya", "Family Member", "Email"),
        ],
    )

    conn.executemany(
        "INSERT INTO appliances (appliance_id, account_id, appliance_type, brand_model, purchase_date, warranty_expiry) VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("APP-101", "FAM-1001", "Washing Machine", "LG FrontLoad 7kg", "2024-07-01", "2027-06-30"),
            ("APP-102", "FAM-1001", "Split AC", "Daikin 1.5T Inverter", "2023-09-16", "2025-09-15"),
            ("APP-103", "FAM-1001", "Microwave Oven", "Samsung 28L Convection", "2025-01-01", "2026-12-31"),
            ("APP-201", "FAM-1002", "Refrigerator", "Whirlpool 340L", "2025-03-21", "2027-03-20"),
            ("APP-202", "FAM-1002", "Dishwasher", "Bosch 12-Place", "2024-01-11", "2026-01-10"),
        ],
    )

    slots = [
        ("SLT-1116-AM", "2026-11-16", "09:00-12:00", "Vikram K.", "Washing Machine", 1),
        ("SLT-1116-PM", "2026-11-16", "13:00-16:00", "Suresh N.", "AC & Cooling", 0),  # Already booked!
        ("SLT-1116-EV", "2026-11-16", "17:00-20:00", "Suresh N.", "AC & Cooling", 1),
        ("SLT-1117-AM", "2026-11-17", "09:00-12:00", "Anita R.", "General Appliances", 1),
        ("SLT-1117-EV", "2026-11-17", "17:00-20:00", "Vikram K.", "Washing Machine", 1),
        ("SLT-1118-AM", "2026-11-18", "09:00-12:00", "Anita R.", "General Appliances", 1),
        ("SLT-1118-PM", "2026-11-18", "13:00-16:00", "Suresh N.", "AC & Cooling", 1),
        ("SLT-1119-EV", "2026-11-19", "17:00-20:00", "Vikram K.", "Washing Machine", 1),
        ("SLT-1122-AM", "2026-11-22", "09:00-12:00", "Anita R.", "General Appliances", 1),
        ("SLT-1123-EV", "2026-11-23", "17:00-20:00", "Suresh N.", "AC & Cooling", 1),
    ]
    conn.executemany(
        "INSERT INTO technician_slots (slot_id, slot_date, time_window, technician_name, specialty, is_available) VALUES (?, ?, ?, ?, ?, ?)",
        slots,
    )

    conn.executemany(
        "INSERT INTO visits (visit_id, account_id, booked_by_member_id, appliance_id, slot_id, visit_date, time_window, issue_description, estimated_fee_inr, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("VIS-5001", "FAM-1001", "MEM-1001-A", "APP-101", "SLT-1112-AM", "2026-11-12", "09:00-12:00", "Routine drum filter cleaning", 0, "Completed", "2026-11-10T10:00:00"),
            ("VIS-5002", "FAM-1002", "MEM-1002-A", "APP-201", "SLT-1118-AM", "2026-11-18", "09:00-12:00", "Freezer frosting check", 0, "Scheduled", "2026-11-14T11:30:00"),
        ],
    )

    conn.executemany(
        "INSERT INTO policies (topic, title, details) VALUES (?, ?, ?)",
        [
            ("warranty", "Warranty Coverage", "In-warranty repairs have INR 0 technician visit fee. Out-of-warranty standard visit fee is INR 499 (Gold Care Plus gets 20% off, i.e., INR 399)."),
            ("cancellation", "Cancellation Policy", "Scheduled visits can be cancelled free of charge before the visit window starts. Completed or already-cancelled visits cannot be cancelled."),
            ("working_hours", "Technician Service Hours", "Technicians operate Monday to Sunday across three windows: 09:00-12:00, 13:00-16:00, and 17:00-20:00."),
            ("privacy", "Shared Family Account Privacy", "Family members share household address, service plan, and appliance bookings, while each member's personal preferences and notes stay private to that member."),
        ],
    )

    # Seed baseline shared account memories (address & plan are shared across family)
    conn.executemany(
        "INSERT INTO memories (memory_id, account_id, member_id, scope, category, memory_key, content, importance, session_date, created_at, updated_at, is_active) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
        [
            ("MEM-SEED-1", "FAM-1001", None, "shared", "address", "service_address", "Flat 402, Greenview Residency, Sector 14, Pune", 0.95, "2026-11-01", "2026-11-01T09:00:00", "2026-11-01T09:00:00"),
            ("MEM-SEED-2", "FAM-1001", None, "shared", "plan", "service_plan", "Gold Care Plus (20% discount on out-of-warranty visit fees)", 0.90, "2026-11-01", "2026-11-01T09:00:00", "2026-11-01T09:00:00"),
            ("MEM-SEED-3", "FAM-1002", None, "shared", "address", "service_address", "House 19, Lakeview Enclave, Whitefield, Bengaluru", 0.95, "2026-11-01", "2026-11-01T09:00:00", "2026-11-01T09:00:00"),
            ("MEM-SEED-4", "FAM-1002", None, "shared", "plan", "service_plan", "Standard Care", 0.90, "2026-11-01", "2026-11-01T09:00:00", "2026-11-01T09:00:00"),
        ],
    )
