#!/usr/bin/env python3
"""Seed local SQLite mirror cleanly for MicroCraft demo & evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.audit.ledger import AuditLedger  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.mcp_servers.calendar_server import CalendarBackend  # noqa: E402
from src.mcp_servers.sheets_server import SheetsBackend  # noqa: E402


def main() -> None:
    settings = get_settings()
    settings.ensure_runtime_dirs()
    sheets = SheetsBackend(settings)
    sheets.seed_defaults_if_empty()
    CalendarBackend(settings)
    ledger = AuditLedger(settings.sqlite_db_file)
    ok, count, _ = ledger.verify_chain()
    orders = sheets.list_orders()
    stock = sheets.read_inventory_stock()
    print(
        f"Seeded MicroCraft cleanly: {len(orders)} orders, {len(stock)} ingredients, "
        f"audit_chain_valid={ok} ({count} records)."
    )


if __name__ == "__main__":
    main()
