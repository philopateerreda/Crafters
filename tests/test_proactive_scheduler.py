"""Phase C tests: ProactiveScheduler (07:30 Amman digest, >=2h deposit follow-ups, low-stock HITL)."""

from __future__ import annotations

import contextlib
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from contracts.schemas import InboundMessage, OwnerDecision
from src.api.main import create_app
from src.channels.base import handle_inbound, resume_hitl_decision
from src.channels.privacy import PseudonymService
from src.channels.registry import ChannelRegistry
from src.config import Settings
from src.graph.workflow import MicroCraftWorkflowEngine
from src.scheduler.proactive import ProactiveScheduler


def _c_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "sqlite_db_path": str(tmp_path / "mc.db"),
        "checkpoint_db_path": str(tmp_path / "cp.db"),
        "invoice_output_dir": str(tmp_path / "invoices"),
        "local_fallback": True,
        "system1_backend": "rule",
        "gemini_api_key": "",
        "telegram_bot_token": "",
        "owner_telegram_chat_id": "999000111",
        "timezone": "Asia/Amman",
        "proactive_scheduler_enabled": True,
    }
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.mark.asyncio
async def test_daily_owner_digest_amman_0730_and_idempotency(tmp_path: Path) -> None:
    sent_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "sendMessage" in request.url.path:
            sent_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 501}})
        return httpx.Response(200, json={"ok": True, "result": {}})

    settings = _c_settings(
        tmp_path,
        telegram_bot_token="123456789:TEST_TOKEN_FOR_OFFLINE_MOCK_ONLY",
    )
    from src.mcp_servers.telegram_server import set_telegram_transport

    set_telegram_transport(httpx.MockTransport(handler))
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        # Register verified owner Telegram identity
        PseudonymService(engine.nodes.ledger, settings).resolve_identity("telegram", "999000111")
        sched = ProactiveScheduler(engine, settings)

        # 07:15 Asia/Amman (UTC+3 => 04:15 UTC) -> not due yet
        early = datetime(2026, 6, 10, 4, 15, tzinfo=UTC)
        res_early = await sched.daily_owner_digest(now=early)
        assert res_early["status"] == "not_due_yet"
        assert res_early["sent"] is False
        assert len(sent_payloads) == 0

        # 07:30 Asia/Amman (UTC+3 => 04:30 UTC) -> fires once
        due = datetime(2026, 6, 10, 4, 30, tzinfo=UTC)
        res_due = await sched.daily_owner_digest(now=due)
        assert res_due["status"] == "sent"
        assert res_due["sent"] is True
        assert res_due["channel"] == "telegram"
        assert len(sent_payloads) == 1

        # Second tick same day -> idempotent skip
        later = datetime(2026, 6, 10, 5, 0, tzinfo=UTC)
        res_dup = await sched.daily_owner_digest(now=later)
        assert res_dup["status"] == "already_sent"
        assert res_dup["sent"] is False
        assert len(sent_payloads) == 1
    finally:
        set_telegram_transport(None)
        await engine.shutdown()


@pytest.mark.asyncio
async def test_deposit_followup_2h_delay_hitl_and_approval(tmp_path: Path) -> None:
    settings = _c_settings(tmp_path)
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        echo = await engine.process_message(
            thread_id="fu-order-1",
            customer_phone="0790000010",
            customer_name="أم لين",
            text="بدي ٢ صينية كنافة ناعمة بكرا ٥ العصر استلام من المطبخ",
            channel="telegram",
            chat_id="cust-chat-101",
        )
        assert echo["interrupted"] is False
        res = await engine.process_message(
            thread_id="fu-order-1",
            customer_phone="0790000010",
            customer_name="أم لين",
            text="تأكيد",
            channel="telegram",
            chat_id="cust-chat-101",
        )
        assert res["interrupted"] is True
        order_aid = res["approval_card"]["approval_id"]

        sched = ProactiveScheduler(engine, settings)

        # Immediately (< 2h): should NOT queue follow-up card
        soon = datetime.now(UTC) + timedelta(minutes=30)
        r_early = await sched.deposit_followup(now=soon)
        assert r_early["dispatched"] == 0

        # After 2.5h: queues deposit_followup HITL card WITHOUT sending customer message yet
        later = datetime.now(UTC) + timedelta(hours=2, minutes=30)
        r_due = await sched.deposit_followup(now=later)
        assert r_due["dispatched"] == 1
        fu_aid = r_due["approval_ids"][0]
        assert fu_aid.startswith("FU-")
        assert engine.nodes.ledger.count_unapproved_committed_effects() == 0

        # Idempotent on repeat sweep
        r_dup = await sched.deposit_followup(now=later + timedelta(minutes=15))
        assert r_dup["dispatched"] == 0

        # Owner approves deposit_followup card -> reminder dispatches cleanly
        claimed, outcome = await resume_hitl_decision(
            engine,
            fu_aid,
            OwnerDecision(action="approve", decided_by="owner"),
            is_approval_id=True,
        )
        assert claimed is True
        assert outcome["execution_path"] == "PROACTIVE_FOLLOWUP_RESUMED"
        assert len(outcome["whatsapp_dispatches"]) == 1
        assert engine.nodes.ledger.count_unapproved_committed_effects() == 0
        # Original order approval card remains pending and untouched
        orig = engine.nodes.ledger.get_dispatch_by_approval_id(order_aid)
        assert orig is not None and orig["decision_status"] == "pending"
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_low_stock_trigger_on_bom_deduction_drafts_hitl_card(tmp_path: Path) -> None:
    settings = _c_settings(tmp_path)
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        sched = ProactiveScheduler(engine, settings)
        engine.nodes.executor.on_bom_deducted = lambda ded: sched.low_stock_trigger(deduct_response=ded)

        # Lower ING-03 (Fine Semolina, reorder_threshold=5.0) near threshold so 2 trays kunafa drops stock below 5.0
        with contextlib.closing(sqlite3.connect(settings.sqlite_db_path)) as conn, conn:
            conn.execute(
                "UPDATE inventory_stock SET available_qty = 5.2 WHERE ingredient_id = 'ING-03'"
            )

        echo_turn = await engine.process_message(
            thread_id="lowstock-ord-1",
            customer_phone="0790000010",
            customer_name="أم لين",
            text="بدي ٢ صينية كنافة ناعمة بكرا ٥ العصر استلام من المطبخ",
        )
        assert echo_turn["interrupted"] is False
        order_turn = await engine.process_message(
            thread_id="lowstock-ord-1",
            customer_phone="0790000010",
            customer_name="أم لين",
            text="تأكيد",
        )
        assert order_turn["interrupted"] is True

        # Before approval -> ZERO low-stock procurement card & ZERO procurement commits
        done = await engine.resume_hitl(
            thread_id="lowstock-ord-1",
            decision=OwnerDecision(action="approve", decided_by="owner"),
        )
        assert done["order_record"] is not None

        # Reactive low_stock_trigger must have drafted an owner_procurement HITL card
        pending = engine.nodes.ledger.list_pending_approvals()
        proc_cards = [p for p in pending if (p.get("card") or {}).get("card_type") == "owner_ops_procurement"]
        assert len(proc_cards) >= 1

        # Procurement table MUST still have zero unapproved rows
        with contextlib.closing(sqlite3.connect(settings.sqlite_db_path)) as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM procurement_lists").fetchone()[0]
        assert cnt == 0
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_pause_blocks_proactive_and_owner_commands_work(tmp_path: Path) -> None:
    settings = _c_settings(tmp_path)
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        sched = ProactiveScheduler(engine, settings)
        registry = ChannelRegistry()
        registry.scheduler_trigger = sched.handle_command

        # Pause system
        engine.nodes.ledger.set_runtime_kv("system_paused", "true")
        tick_paused = await sched.run_tick()
        assert tick_paused["status"] == "paused"

        # /digest_now while paused returns paused warning
        paused_cmd = await handle_inbound(
            InboundMessage(
                channel="telegram",
                user_ref="owner-ref",
                chat_id="999000111",
                message_id="cmd-p1",
                kind="command",
                text="/digest_now",
                timestamp=datetime.now(UTC).isoformat(),
                is_owner=True,
                thread_id="cmd-p1",
            ),
            engine,
            registry=registry,
        )
        assert "pause" in paused_cmd["customer_reply"].lower() or "متوقف" in paused_cmd["customer_reply"]

        # Resume & run /digest_now and /followups_now
        engine.nodes.ledger.set_runtime_kv("system_paused", "false")
        res_digest = await handle_inbound(
            InboundMessage(
                channel="telegram",
                user_ref="owner-ref",
                chat_id="999000111",
                message_id="cmd-d1",
                kind="command",
                text="/digest_now",
                timestamp=datetime.now(UTC).isoformat(),
                is_owner=True,
                thread_id="cmd-d1",
            ),
            engine,
            registry=registry,
        )
        assert res_digest["execution_path"] == "OWNER_CMD_DIGEST"
        assert "الملخص الصباحي" in res_digest["customer_reply"]

        res_fu = await handle_inbound(
            InboundMessage(
                channel="telegram",
                user_ref="owner-ref",
                chat_id="999000111",
                message_id="cmd-f1",
                kind="command",
                text="/followups_now",
                timestamp=datetime.now(UTC).isoformat(),
                is_owner=True,
                thread_id="cmd-f1",
            ),
            engine,
            registry=registry,
        )
        assert res_fu["execution_path"] == "OWNER_CMD_FOLLOWUPS"
    finally:
        await engine.shutdown()


def test_api_scheduler_tick_endpoint(tmp_path: Path) -> None:
    settings = _c_settings(tmp_path, proactive_scheduler_enabled=False)
    app = create_app(
        settings_override=settings,
        telegram_transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"ok": True, "result": {}})),
    )
    with TestClient(app) as client:
        resp = client.post("/api/scheduler/tick")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
