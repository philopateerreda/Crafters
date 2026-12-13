"""Telegram bot integration tests: text, voice STT, inline HITL cards, PDF delivery, strict errors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.agent import MicroCraftAgent
from src.config import Settings
from src.llm import LLMClient
from src.stt import STTClient
from src.telegram import TelegramBot, TelegramClient, TelegramError


def _tg_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "sqlite_db_path": str(tmp_path / "tg.db"),
        "invoice_output_dir": str(tmp_path / "invoices"),
        "llm_api_key": "test-llm-key",
        "llm_base_url": "https://llm.example/v1",
        "llm_model": "test-model",
        "elevenlabs_api_key": "test-stt-key",
        "telegram_bot_token": "123456:TEST_BOT_TOKEN",
        "owner_telegram_chat_id": "999000",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


@pytest.mark.asyncio
async def test_telegram_full_voice_order_and_owner_hitl_pdf_flow(tmp_path: Path) -> None:
    settings = _tg_settings(tmp_path)
    tg_calls: list[tuple[str, dict[str, Any] | None]] = []

    def tg_handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "/file/bot" in url_str:
            tg_calls.append(("download_file", None))
            return httpx.Response(200, content=b"OggS-fake-voice-bytes")
        method = request.url.path.rsplit("/", 1)[-1]
        payload = None
        if request.headers.get("content-type", "").startswith("application/json"):
            payload = json.loads(request.content.decode("utf-8"))
        tg_calls.append((method, payload))
        if method == "getFile":
            return httpx.Response(200, json={"ok": True, "result": {"file_path": "voice/v1.ogg"}})
        if method in {"sendMessage", "sendDocument"}:
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 77}})
        return httpx.Response(200, json={"ok": True, "result": True})

    llm_queue = [
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "tc1",
                                "type": "function",
                                "function": {
                                    "name": "submit_order_for_approval",
                                    "arguments": json.dumps(
                                        {
                                            "customer_name": "سارة",
                                            "items": [{"item_id": "KUNAFA-KHISHNA-TRAY", "quantity": 1}],
                                            "delivery_mode": "pickup",
                                            "date": "2026-12-15",
                                            "time": "16:00",
                                        }
                                    ),
                                },
                            }
                        ],
                    }
                }
            ]
        },
        {"choices": [{"message": {"content": "تم إرسال طلب الكنافة للمالك للموافقة."}}]},
    ]

    llm_transport = httpx.MockTransport(lambda req: httpx.Response(200, json=llm_queue.pop(0)))
    stt_transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"text": "بدي صينية كنافة خشنة استلام لبعد بكرا العصر اسمي سارة"})
    )

    agent = MicroCraftAgent(
        settings,
        llm=LLMClient(settings, transport=llm_transport),
        stt=STTClient(settings, transport=stt_transport),
    )
    bot = TelegramBot(agent, settings, transport=httpx.MockTransport(tg_handler))

    # 1. Customer sends voice message on Telegram
    voice_update = {
        "update_id": 1001,
        "message": {
            "message_id": 10,
            "chat": {"id": 555111, "type": "private"},
            "from": {"id": 555111},
            "voice": {"file_id": "FILE_VOICE_1", "duration": 5},
        },
    }
    res = await bot.process_update(voice_update)
    assert res["status"] == "ok"

    # Duplicate update_id is ignored
    dup = await bot.process_update(voice_update)
    assert dup["status"] == "duplicate"

    pending = agent.store.list_pending_approvals()
    assert len(pending) == 1
    approval_id = pending[0].approval_id

    # Owner card was sent to OWNER_TELEGRAM_CHAT_ID with inline keyboard
    owner_sends = [
        p for m, p in tg_calls if m == "sendMessage" and p and str(p.get("chat_id")) == "999000"
    ]
    assert len(owner_sends) == 1
    assert "inline_keyboard" in owner_sends[0]["reply_markup"]

    # 2. Non-owner trying to press Approve callback is blocked
    unauth = await bot.process_update(
        {
            "update_id": 1002,
            "callback_query": {
                "id": "cb_bad",
                "from": {"id": 555111},
                "data": f"hitl:{approval_id}:approve",
            },
        }
    )
    assert unauth["status"] == "unauthorized"
    assert agent.store.list_orders() == []

    # 3. Owner presses Approve callback -> commits order, edits owner card, sends customer PDF
    approved = await bot.process_update(
        {
            "update_id": 1003,
            "callback_query": {
                "id": "cb_ok",
                "from": {"id": 999000},
                "data": f"hitl:{approval_id}:approve",
            },
        }
    )
    assert approved["status"] == "approved"
    assert len(agent.store.list_orders()) == 1
    methods = [m for m, _ in tg_calls]
    assert "editMessageText" in methods
    assert "sendDocument" in methods


@pytest.mark.asyncio
async def test_telegram_commands_and_strict_errors(tmp_path: Path) -> None:
    settings = _tg_settings(tmp_path)
    sent: list[dict[str, Any]] = []

    def ok_tg(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        if method == "sendMessage":
            sent.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})
        return httpx.Response(200, json={"ok": True, "result": True})

    agent = MicroCraftAgent(settings)
    bot = TelegramBot(agent, settings, transport=httpx.MockTransport(ok_tg))

    r_start = await bot.process_update(
        {
            "update_id": 2001,
            "message": {"chat": {"id": 42, "type": "private"}, "from": {"id": 42}, "text": "/start"},
        }
    )
    assert r_start["status"] == "command"
    assert sent and "أهلاً بك" in sent[-1]["text"]

    # Non-owner /pending denied
    r_pend = await bot.process_update(
        {
            "update_id": 2002,
            "message": {"chat": {"id": 42, "type": "private"}, "from": {"id": 42}, "text": "/pending"},
        }
    )
    assert "للمالك فقط" in r_pend["reply"]

    # Strict Telegram errors: missing token raises TelegramError, token redacted on HTTP error
    no_tok = TelegramClient(_tg_settings(tmp_path, telegram_bot_token=""))
    with pytest.raises(TelegramError, match="TELEGRAM_BOT_TOKEN"):
        await no_tok.send_message("42", "hi")

    bad_tg = TelegramClient(
        settings,
        transport=httpx.MockTransport(
            lambda req: httpx.Response(401, json={"ok": False, "description": "Unauthorized 123456:TEST_BOT_TOKEN"})
        ),
    )
    with pytest.raises(TelegramError) as exc_info:
        await bad_tg.send_message("42", "hi")
    assert "TEST_BOT_TOKEN" not in str(exc_info.value)
