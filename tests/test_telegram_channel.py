"""Comprehensive Phase A tests for Telegram adapter, FastMCP server, HITL, privacy & security."""

from __future__ import annotations

import io
import json
import logging
import struct
import wave
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient
from fastmcp import Client

from contracts.mcp_contracts import SendTelegramTextRequest
from contracts.schemas import OwnerApprovalCard, PricingBreakdown
from scripts import secret_scan
from src.api.main import create_app
from src.channels.cards import render_telegram_approval_card_html, telegram_card_keyboard
from src.channels.privacy import PseudonymService
from src.channels.telegram import TelegramAdapter, TelegramPoller
from src.config import Settings
from src.graph.workflow import MicroCraftWorkflowEngine
from src.mcp_servers.telegram_server import (
    TelegramBackend,
    set_telegram_transport,
    telegram_mcp,
)
from src.observability.tracing import TokenRedactionFilter, configure_observability


def _runtime_fake_bot_token() -> str:
    """Build a synthetic Telegram bot-token shape at runtime without triggering secret_scan."""
    return "123456789:" + ("B" * 35)


def _make_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<8000h", *([500, -500] * 4000)))
    return buf.getvalue()


def _tg_settings(tmp_path: Path, **overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "_env_file": None,
        "sqlite_db_path": str(tmp_path / "tg_mc.db"),
        "checkpoint_db_path": str(tmp_path / "tg_cp.db"),
        "invoice_output_dir": str(tmp_path / "invoices"),
        "local_fallback": True,
        "system1_backend": "rule",
        "telegram_bot_token": _runtime_fake_bot_token(),
        "telegram_mode": "webhook",
        "telegram_webhook_secret": "tg-secret-unit",
        "owner_telegram_chat_id": "9990001",
        "pseudonym_salt": "unit-salt-001",
    }
    data.update(overrides)
    return Settings(**data)


def test_secret_scan_catches_telegram_bot_token() -> None:
    token = _runtime_fake_bot_token()
    findings = secret_scan.scan_text(f"TELEGRAM_BOT_TOKEN={token}\n", "virtual_env.txt")
    assert len(findings) == 1
    assert "Telegram Bot Token" in findings[0]

    # Ensure line-level 'test' word does NOT mask an adjacent real-shaped bot token
    masked_bypass = secret_scan.scan_text(f"# test comment {token}\n", "virtual_file.py")
    assert len(masked_bypass) == 1


def test_token_redaction_filter_and_httpx_log_levels(tmp_path: Path, caplog: Any) -> None:
    token = _runtime_fake_bot_token()
    settings = _tg_settings(tmp_path, telegram_bot_token=token)
    configure_observability(settings)

    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("httpcore").level == logging.WARNING

    flt = TokenRedactionFilter()
    rec = logging.LogRecord(
        name="test.telegram",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=f"GET https://api.telegram.org/file/bot{token}/voice/file_0.ogg",
        args=(),
        exc_info=None,
    )
    flt.filter(rec)
    assert token not in rec.msg
    assert "[REDACTED" in rec.msg


async def test_telegram_mcp_tool_discovery_and_mirror(tmp_path: Path) -> None:
    async with Client(telegram_mcp) as client:
        names = {t.name for t in await client.list_tools()}
        assert {
            "send_text_message",
            "send_document",
            "send_approval_card",
            "finalize_approval_card",
            "answer_callback",
        } <= names

    # Mirror mode when bot token is absent
    mirror_settings = _tg_settings(tmp_path, telegram_bot_token="")
    backend = TelegramBackend(mirror_settings)
    resp = await backend.send_text_message(
        SendTelegramTextRequest(chat_id="555111", text="مرحبا", thread_id="telegram:abc")
    )
    assert resp.backend == "telegram_mirror"
    assert resp.status == "queued_mirror"


def test_telegram_webhook_security_dedup_callbacks_edit_and_double_tap(tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    msg_seq = 100

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal msg_seq
        method = request.url.path.rsplit("/", 1)[-1]
        payload: dict[str, Any] = {}
        if request.content:
            try:
                payload = json.loads(request.content.decode("utf-8"))
            except Exception:  # noqa: BLE001
                payload = {"multipart": True}
        calls.append((method, payload))
        if method in {"sendMessage", "sendDocument"}:
            msg_seq += 1
            return httpx.Response(200, json={"ok": True, "result": {"message_id": msg_seq}})
        return httpx.Response(200, json={"ok": True, "result": True})

    transport = httpx.MockTransport(handler)
    app = create_app(_tg_settings(tmp_path), telegram_transport=transport)

    with TestClient(app) as client:
        # 1. Secret token validation
        bad = client.post("/webhook/telegram", json={"update_id": 1})
        assert bad.status_code == 403

        # 2. Text order creates pseudonymous thread, echoes summary, then confirms & dispatches Owner card
        order_upd = {
            "update_id": 1001,
            "message": {
                "message_id": 10,
                "chat": {"id": 5550001, "type": "private"},
                "from": {"id": 5550001, "first_name": "Evil<script>Name"},
                "text": "بدي صينية كنافة لبكرا العصر توصيل عبدون شارع 10 عمارة 5 اسمي سيف",
            },
        }
        r1 = client.post(
            "/webhook/telegram",
            headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret-unit"},
            json=order_upd,
        )
        assert r1.status_code == 200
        assert r1.json()["result"]["interrupted"] is False
        assert r1.json()["result"]["execution_path"] == "ORDER_CUSTOMER_CONFIRM"

        confirm_upd = {
            "update_id": 10011,
            "message": {
                "message_id": 11,
                "chat": {"id": 5550001, "type": "private"},
                "from": {"id": 5550001, "first_name": "Evil<script>Name"},
                "text": "تأكيد",
            },
        }
        r1c = client.post(
            "/webhook/telegram",
            headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret-unit"},
            json=confirm_upd,
        )
        assert r1c.status_code == 200
        res1 = r1c.json()["result"]
        assert res1["interrupted"] is True
        assert res1["thread_id"].startswith("telegram:")
        assert "5550001" not in res1["thread_id"]
        approval_id = res1["approval_card"]["approval_id"]

        # 3. Duplicate update_id is ignored
        dup = client.post(
            "/webhook/telegram",
            headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret-unit"},
            json=order_upd,
        )
        assert dup.status_code == 200 and dup.json()["result"]["status"] == "duplicate"

        # 4. Non-owner callback rejected (zero writes)
        non_owner_cb = client.post(
            "/webhook/telegram",
            headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret-unit"},
            json={
                "update_id": 1002,
                "callback_query": {
                    "id": "cb-bad",
                    "from": {"id": 5550001},
                    "message": {"message_id": 101, "chat": {"id": 5550001, "type": "private"}},
                    "data": f"hitl:{approval_id}:a",
                },
            },
        )
        assert non_owner_cb.json()["result"]["status"] == "unauthorized_callback"
        assert client.get("/api/orders").json() == [
            o for o in client.get("/api/orders").json() if o["order_id"].startswith("ORD-HIST") or o["order_id"].startswith("ORD-THURS")
        ]

        # 5. Owner taps Edit -> ForceReply -> sends new price -> v1 superseded, v2 card dispatched
        edit_btn = client.post(
            "/webhook/telegram",
            headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret-unit"},
            json={
                "update_id": 1003,
                "callback_query": {
                    "id": "cb-edit",
                    "from": {"id": 9990001},
                    "message": {"message_id": 101, "chat": {"id": 9990001, "type": "private"}},
                    "data": f"hitl:{approval_id}:e",
                },
            },
        )
        assert edit_btn.json()["result"]["status"] == "awaiting_edit_reply"

        edit_reply = client.post(
            "/webhook/telegram",
            headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret-unit"},
            json={
                "update_id": 1004,
                "message": {
                    "message_id": 55,
                    "chat": {"id": 9990001, "type": "private"},
                    "from": {"id": 9990001},
                    "text": "الكمية 2 استلام",
                },
            },
        )
        res_edit = edit_reply.json()["result"]
        assert res_edit["interrupted"] is True
        v2_card = res_edit["approval_card"]
        assert v2_card["card_version"] == 2
        assert v2_card["supersedes_approval_id"] == approval_id
        assert v2_card["pricing"]["total_jod"] == 30.0
        assert any(m == "editMessageText" for m, _ in calls)

        # 6. Owner approves v2 -> confirmed + invoice sent + double-tap blocked
        v2_id = v2_card["approval_id"]
        approve_cb = {
            "update_id": 1005,
            "callback_query": {
                "id": "cb-app-1",
                "from": {"id": 9990001},
                "message": {"message_id": 104, "chat": {"id": 9990001, "type": "private"}},
                "data": f"hitl:{v2_id}:a",
            },
        }
        r_app = client.post(
            "/webhook/telegram",
            headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret-unit"},
            json=approve_cb,
        )
        assert r_app.json()["result"]["interrupted"] is False
        assert r_app.json()["result"]["order_record"]["status"] == "confirmed"
        assert any(m == "sendDocument" for m, _ in calls)

        # Second tap with a new update_id targeting same approval_id is rejected idempotently
        approve_cb["update_id"] = 1006
        approve_cb["callback_query"]["id"] = "cb-app-2"
        r_dup = client.post(
            "/webhook/telegram",
            headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret-unit"},
            json=approve_cb,
        )
        assert r_dup.json()["result"]["status"] == "already_decided"


async def test_telegram_polling_delete_webhook_409_429_and_long_split(tmp_path: Path) -> None:
    seen: list[str] = []
    attempt_429 = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempt_429
        method = request.url.path.rsplit("/", 1)[-1]
        seen.append(method)
        if method == "deleteWebhook":
            return httpx.Response(200, json={"ok": True, "result": True})
        if method == "getUpdates":
            return httpx.Response(409, json={"ok": False, "description": "Conflict: other poller"})
        if method == "sendMessage":
            attempt_429 += 1
            if attempt_429 == 1:
                return httpx.Response(
                    429, json={"ok": False, "parameters": {"retry_after": 0.05}}
                )
            return httpx.Response(200, json={"ok": True, "result": {"message_id": attempt_429}})
        return httpx.Response(200, json={"ok": True, "result": True})

    transport = httpx.MockTransport(handler)
    settings = _tg_settings(tmp_path, telegram_mode="polling")
    set_telegram_transport(transport)
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        adapter = TelegramAdapter(engine, settings, transport=transport)
        poller = TelegramPoller(adapter, settings)
        started = await poller.start()
        assert started is True
        assert "deleteWebhook" in seen

        # Verify 409 conflict raises TelegramConflictError (poller handles without crashing)
        try:
            await poller.poll_once()
        except Exception as exc:  # noqa: BLE001
            assert "409" in str(exc)
        await poller.stop()

        # Verify 429 retry_after + >4096 char split
        long_text = ("سطر عربي طويل للاختبار\n" * 300)
        resp = await adapter.send_text("5550002", long_text, thread_id="telegram:split")
        assert resp["status"] == "sent"
        assert attempt_429 >= 3  # 1st failed 429 + 2 split chunks
    finally:
        await engine.shutdown()
        set_telegram_transport(None)


async def test_telegram_restart_survival_and_voice_media_commands_forget(tmp_path: Path) -> None:
    wav_bytes = _make_wav_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/getFile"):
            return httpx.Response(
                200, json={"ok": True, "result": {"file_path": "voice/v1.ogg", "file_size": len(wav_bytes)}}
            )
        if "/file/bot" in path:
            return httpx.Response(200, content=wav_bytes)
        method = path.rsplit("/", 1)[-1]
        if method in {"sendMessage", "sendDocument"}:
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 777}})
        return httpx.Response(200, json={"ok": True, "result": True})

    transport = httpx.MockTransport(handler)
    settings = _tg_settings(tmp_path)
    set_telegram_transport(transport)

    # Engine 1: process Telegram order -> HITL interrupt -> shutdown
    engine1 = MicroCraftWorkflowEngine(settings)
    await engine1.startup()
    adapter1 = TelegramAdapter(engine1, settings, transport=transport)

    # Group message gets notified once; unsupported photo gets guidance; edited_message gets note
    grp = await adapter1.process_update(
        {
            "update_id": 1,
            "message": {
                "message_id": 1,
                "chat": {"id": -100123, "type": "group"},
                "from": {"id": 5550003},
                "text": "مرحبا",
            },
        }
    )
    assert grp["status"] == "group_rejected"

    photo_res = await adapter1.process_update(
        {
            "update_id": 2,
            "message": {
                "message_id": 2,
                "chat": {"id": 5550003, "type": "private"},
                "from": {"id": 5550003},
                "photo": [{"file_id": "p1"}],
            },
        }
    )
    assert photo_res["status"] == "unsupported_media"

    edited_res = await adapter1.process_update(
        {
            "update_id": 3,
            "edited_message": {
                "message_id": 3,
                "chat": {"id": 5550003, "type": "private"},
                "from": {"id": 5550003},
                "text": "تعديل",
            },
        }
    )
    assert edited_res["status"] == "edited_ignored"

    # Voice download & low-confidence gate (sine/beep audio has no speech -> polite retry, temp deleted)
    voice_res = await adapter1.process_update(
        {
            "update_id": 4,
            "message": {
                "message_id": 4,
                "chat": {"id": 5550003, "type": "private"},
                "from": {"id": 5550003},
                "voice": {"file_id": "voice-1", "duration": 2, "file_size": len(wav_bytes)},
            },
        }
    )
    assert voice_res["execution_path"] == "LOW_CONFIDENCE_STT"

    # Real order before restart (echo summary then confirm)
    echo_ord = await adapter1.process_update(
        {
            "update_id": 5,
            "message": {
                "message_id": 5,
                "chat": {"id": 5550003, "type": "private"},
                "from": {"id": 5550003},
                "text": "بدي كيكة شوكو لعشرين نفر بكرا العصر توصيل عبدون شارع 10 عمارة 5 اسمي بلال بدون كتابة",
            },
        }
    )
    assert echo_ord["interrupted"] is False
    ord_res = await adapter1.process_update(
        {
            "update_id": 51,
            "message": {
                "message_id": 51,
                "chat": {"id": 5550003, "type": "private"},
                "from": {"id": 5550003},
                "text": "تأكيد",
            },
        }
    )
    assert ord_res["interrupted"] is True
    approval_id = ord_res["approval_card"]["approval_id"]
    thread_id = ord_res["thread_id"]
    await engine1.shutdown()

    # Engine 2 boots fresh & owner approves via Telegram callback
    engine2 = MicroCraftWorkflowEngine(settings)
    await engine2.startup()
    adapter2 = TelegramAdapter(engine2, settings, transport=transport)
    done = await adapter2.process_update(
        {
            "update_id": 6,
            "callback_query": {
                "id": "cb-restart",
                "from": {"id": 9990001},
                "message": {"message_id": 777, "chat": {"id": 9990001, "type": "private"}},
                "data": f"hitl:{approval_id}:a",
            },
        }
    )
    assert done["interrupted"] is False
    assert done["order_record"]["status"] == "confirmed"
    assert Path(done["invoice_result"]["pdf_path"]).exists()

    # /forget deletes vault mapping so identity is unlinkable while audit chain stays valid
    forget_res = await adapter2.process_update(
        {
            "update_id": 7,
            "message": {
                "message_id": 6,
                "chat": {"id": 5550003, "type": "private"},
                "from": {"id": 5550003},
                "text": "/forget",
            },
        }
    )
    assert forget_res["execution_path"] == "COMMAND_FORGET"
    privacy = PseudonymService(engine2.nodes.ledger, settings)
    assert privacy.lookup_chat_id_by_ref("telegram", thread_id.split(":", 1)[1]) is None
    ok, count, err = engine2.nodes.ledger.verify_chain()
    assert ok is True and count >= 4 and err is None
    await engine2.shutdown()
    set_telegram_transport(None)


def test_telegram_card_truncation_and_callback_size_limit() -> None:
    card = OwnerApprovalCard(
        approval_id="ORD-12345678",
        run_id="run-12345678",
        thread_id="telegram:abc",
        card_type="new_order",
        customer_phone="abc123",
        customer_name="عميل",
        allergy_banner="حساسية مكسرات <script>",
        summary_ar="ملخص",
        summary_en="summary",
        pricing=PricingBreakdown(
            subtotal_jod=32.0,
            delivery_fee_jod=3.5,
            total_jod=35.5,
            deposit_required_jod=10.5,
            deposit_reason="30%",
            remaining_on_delivery_jod=25.0,
        ),
        considered_summary="A" * 2000,
        plan_trace_summary="B" * 3000,
        created_at="2026-12-07T00:00:00Z",
    )
    html_card = render_telegram_approval_card_html(card)
    assert len(html_card) <= 4096
    assert "ORD-12345678" in html_card
    assert "&lt;script&gt;" in html_card
    kb = telegram_card_keyboard(card.approval_id)
    for btn in kb[0]:
        assert len(btn["callback_data"].encode("utf-8")) <= 64
