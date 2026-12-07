#!/usr/bin/env python3
"""Purge runtime user identity, drafts, checkpoints, or full runtime state safely."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.audit.ledger import AuditLedger  # noqa: E402
from src.channels.privacy import PseudonymService  # noqa: E402
from src.config import Settings, get_settings  # noqa: E402
from src.graph.workflow import MicroCraftWorkflowEngine  # noqa: E402


async def purge_single_user(settings: Settings, target: str) -> int:
    if ":" not in target:
        print("Error: --user must be formatted as <channel>:<raw_chat_id>, e.g. telegram:12345")
        return 2
    channel, raw_chat_id = target.split(":", 1)
    ledger = AuditLedger(settings.sqlite_db_file)
    privacy = PseudonymService(ledger, settings)
    wiped_tid = privacy.forget_user(channel, raw_chat_id)
    if not wiped_tid:
        print(f"No stored identity found for {channel}.")
        return 0

    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        await engine.purge_thread_checkpoints(wiped_tid)
    finally:
        await engine.shutdown()
    print(
        f"Purged identity vault and checkpoints for unlinkable ref={wiped_tid}; "
        "audit chain remains intact."
    )
    return 0


def purge_all_runtime(settings: Settings) -> int:
    removed = 0
    for db_file in (settings.sqlite_db_file, settings.checkpoint_db_file):
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(f"{db_file}{suffix}")
            if candidate.exists():
                candidate.unlink()
                removed += 1
    if settings.invoice_dir_path.exists():
        for pdf in settings.invoice_dir_path.glob("*.pdf"):
            pdf.unlink()
            removed += 1
    print(f"Purged all runtime databases and generated invoices ({removed} file(s) deleted).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MicroCraft runtime data & privacy purge tool")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--user", help="Forget single user (<channel>:<raw_chat_id>)")
    group.add_argument("--all", action="store_true", help="Wipe all local runtime DBs and PDFs")
    args = parser.parse_args()

    settings = get_settings()
    if args.all:
        return purge_all_runtime(settings)
    return asyncio.run(purge_single_user(settings, args.user))


if __name__ == "__main__":
    sys.exit(main())
