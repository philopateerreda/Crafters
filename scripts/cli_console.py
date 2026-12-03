#!/usr/bin/env python3
"""CLI console runner executing the exact same LangGraph pipeline as WhatsApp & Web Console."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from contracts.schemas import OwnerDecision  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.graph.workflow import MicroCraftWorkflowEngine  # noqa: E402


async def run_cli(text: str, phone: str, name: str, auto_approve: bool) -> None:
    settings = get_settings()
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    try:
        res = await engine.process_message(
            thread_id=thread_id,
            customer_phone=phone,
            customer_name=name,
            text=text,
            channel="cli",
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if res["interrupted"] and auto_approve:
            print("\n--- Auto-approving HITL card via CLI ---")
            res2 = await engine.resume_hitl(
                thread_id=thread_id,
                decision=OwnerDecision(action="approve", decided_by="cli_owner"),
            )
            print(json.dumps(res2, ensure_ascii=False, indent=2))
    finally:
        await engine.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="MicroCraft CLI Pipeline Runner")
    parser.add_argument("text", help="Jordanian Arabic customer or owner message")
    parser.add_argument("--phone", default="0790000010", help="Synthetic Jordanian phone")
    parser.add_argument("--name", default="أم لين", help="Customer display name")
    parser.add_argument("--approve", action="store_true", help="Auto-approve HITL card if interrupted")
    args = parser.parse_args()
    asyncio.run(run_cli(args.text, args.phone, args.name, args.approve))


if __name__ == "__main__":
    main()
