#!/usr/bin/env python3
"""Local Telegram update simulator for offline/judge walkthroughs without BotFather."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.channels.telegram import TelegramAdapter  # noqa: E402
from src.config import Settings  # noqa: E402
from src.graph.workflow import MicroCraftWorkflowEngine  # noqa: E402
from src.mcp_servers.telegram_server import set_telegram_transport  # noqa: E402


async def run_simulation(text: str, auto_approve: bool) -> dict[str, Any]:
    sent_requests: list[dict[str, Any]] = []
    next_mid = 100

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal next_mid
        method = request.url.path.rsplit("/", 1)[-1]
        body: dict[str, Any] = {}
        if request.content:
            try:
                body = json.loads(request.content.decode("utf-8"))
            except Exception:  # noqa: BLE001
                body = {"multipart_bytes": len(request.content)}
        sent_requests.append({"method": method, "body": body})
        if method in {"sendMessage", "sendDocument"}:
            next_mid += 1
            return httpx.Response(200, json={"ok": True, "result": {"message_id": next_mid}})
        if method in {"editMessageText", "answerCallbackQuery", "sendChatAction", "deleteWebhook"}:
            return httpx.Response(200, json={"ok": True, "result": True})
        return httpx.Response(200, json={"ok": True, "result": {}})

    transport = httpx.MockTransport(handler)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        settings = Settings(
            _env_file=None,
            sqlite_db_path=str(tmp_path / "sim_mc.db"),
            checkpoint_db_path=str(tmp_path / "sim_cp.db"),
            invoice_output_dir=str(tmp_path / "invoices"),
            local_fallback=True,
            system1_backend="rule",
            telegram_bot_token="123456789:" + "S" * 35,
            owner_telegram_chat_id="9990001",
            pseudonym_salt="sim-salt-001",
        )
        set_telegram_transport(transport)
        engine = MicroCraftWorkflowEngine(settings)
        await engine.startup()
        try:
            adapter = TelegramAdapter(engine, settings, transport=transport)
            res1 = await adapter.process_update(
                {
                    "update_id": 1,
                    "message": {
                        "message_id": 10,
                        "chat": {"id": 5550001, "type": "private"},
                        "from": {"id": 5550001, "first_name": "SimCustomer"},
                        "text": text,
                    },
                }
            )
            res2: dict[str, Any] | None = None
            if res1.get("interrupted") and auto_approve and res1.get("approval_card"):
                aid = res1["approval_card"]["approval_id"]
                res2 = await adapter.process_update(
                    {
                        "update_id": 2,
                        "callback_query": {
                            "id": "cb-sim-1",
                            "from": {"id": 9990001, "first_name": "Owner"},
                            "message": {
                                "message_id": 101,
                                "chat": {"id": 9990001, "type": "private"},
                            },
                            "data": f"hitl:{aid}:a",
                        },
                    }
                )
            return {
                "inbound_result": res1,
                "approval_result": res2,
                "telegram_api_calls": [r["method"] for r in sent_requests],
            }
        finally:
            await engine.shutdown()
            set_telegram_transport(None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Telegram update simulator")
    parser.add_argument(
        "text",
        nargs="?",
        default="بدي صينية كنافة لبكرا العصر توصيل عبدون",
        help="Simulated Arabic message",
    )
    parser.add_argument("--approve", action="store_true", help="Simulate Owner inline Approve tap")
    args = parser.parse_args()
    out = asyncio.run(run_simulation(args.text, args.approve))
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
