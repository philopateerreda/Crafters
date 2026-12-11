"""Batch 2 regression tests: WAL pragmas, indexes, batched facts, bounded checkpoints."""

from __future__ import annotations

import base64
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from src.audit.ledger import AuditLedger
from src.config import PROJECT_ROOT, Settings
from src.graph.state import CHAT_HISTORY_LIMIT, TRACE_EVENTS_LIMIT, _bounded_add
from src.graph.workflow import MicroCraftWorkflowEngine
from src.mcp_servers.calendar_server import CalendarBackend
from src.mcp_servers.sheets_server import SheetsBackend


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        sqlite_db_path=str(tmp_path / "microcraft.db"),
        checkpoint_db_path=str(tmp_path / "checkpoints.db"),
        invoice_output_dir=str(tmp_path / "invoices"),
        local_fallback=True,
        system1_backend="rule",
        gemini_api_key="",
        telegram_bot_token="",
        whatsapp_access_token="",
        proactive_scheduler_enabled=False,
    )


def _explain(db_path: Path, sql: str, params: tuple[Any, ...] = ()) -> list[str]:
    conn = sqlite3.connect(str(db_path))
    try:
        return [str(r[3]) for r in conn.execute("EXPLAIN QUERY PLAN " + sql, params)]
    finally:
        conn.close()


def test_wal_and_per_connection_pragmas_without_hot_journal_mode(tmp_path: Path) -> None:
    ledger = AuditLedger(tmp_path / "ledger.db")
    conn = ledger._connect()
    try:
        assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
    finally:
        conn.close()

    seen: list[str] = []
    original_connect = ledger._connect

    def traced_connect() -> sqlite3.Connection:
        c = original_connect()
        c.set_trace_callback(seen.append)
        return c

    ledger._connect = traced_connect  # type: ignore[method-assign]
    ledger.record_fact(
        thread_id="t-wal",
        plan_id="p-wal",
        fact_key="total_jod",
        value=1.0,
        tool_name="price_order",
        args_hash="h",
    )
    assert not any("journal_mode" in stmt.lower() for stmt in seen)
    assert any("INSERT INTO fact_ledger" in stmt for stmt in seen)


def test_pending_and_order_status_queries_use_indexes(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    ledger = AuditLedger(settings.sqlite_db_file)
    sheets = SheetsBackend(settings)
    CalendarBackend(settings)

    ledger.register_hitl_dispatch(
        run_id="run-idx",
        approval_id="APR-IDX",
        thread_id="thr-idx",
        card_payload={"approval_id": "APR-IDX"},
    )
    sheets.upsert_order(
        __import__("contracts.mcp_contracts", fromlist=["UpsertOrderRequest"]).UpsertOrderRequest(
            order_id="ORD-IDX",
            thread_id="thr-idx",
            customer_phone="0790000010",
            customer_name="عميل",
            status="confirmed",
            delivery_mode="pickup",
            lines=[],
            pricing=__import__("contracts.schemas", fromlist=["PricingBreakdown"]).PricingBreakdown(
                subtotal_jod=1.0,
                delivery_fee_jod=0.0,
                total_jod=1.0,
                deposit_required_jod=0.0,
                deposit_reason="none",
                remaining_on_delivery_jod=1.0,
            ),
        )
    )

    pending_plan = _explain(
        settings.sqlite_db_file,
        "SELECT * FROM hitl_dispatch_guard WHERE decision_status = 'pending' ORDER BY dispatched_at DESC",
    )
    assert not any("SCAN hitl_dispatch_guard" in d for d in pending_plan), pending_plan

    thread_plan = _explain(
        settings.sqlite_db_file,
        "SELECT * FROM hitl_dispatch_guard WHERE thread_id = ? AND decision_status = 'pending'",
        ("thr-idx",),
    )
    assert not any("SCAN hitl_dispatch_guard" in d for d in thread_plan), thread_plan

    orders_plan = _explain(
        settings.sqlite_db_file,
        "SELECT * FROM orders_mirror WHERE status = ? ORDER BY updated_at DESC",
        ("confirmed",),
    )
    assert not any("SCAN orders_mirror" in d for d in orders_plan), orders_plan

    conn = sqlite3.connect(str(settings.sqlite_db_file))
    try:
        effect_indexes = {str(r[1]) for r in conn.execute("PRAGMA index_list(effects)")}
    finally:
        conn.close()
    assert "idx_effects_approval" not in effect_indexes


def test_record_facts_batch_single_transaction(tmp_path: Path) -> None:
    ledger = AuditLedger(tmp_path / "batch.db")
    seen: list[str] = []
    original_connect = ledger._connect

    def traced_connect() -> sqlite3.Connection:
        c = original_connect()
        c.set_trace_callback(seen.append)
        return c

    ledger._connect = traced_connect  # type: ignore[method-assign]
    rows = [
        {
            "thread_id": "t-b",
            "plan_id": "p-b",
            "fact_key": f"k{i}",
            "value": i,
            "tool_name": "price_order",
            "args_hash": "h",
        }
        for i in range(6)
    ]
    assert ledger.record_facts_batch(rows) == 6
    assert sum(1 for stmt in seen if stmt.strip().upper() == "COMMIT") == 1
    facts = ledger.get_facts_for_plan("p-b")
    assert len(facts) == 6
    assert {f["fact_key"] for f in facts} == {f"k{i}" for i in range(6)}


def test_bounded_state_reducers_keep_newest_entries() -> None:
    reducer = _bounded_add(5)
    acc: list[int] = []
    for i in range(12):
        acc = reducer(acc, [i])
    assert acc == [7, 8, 9, 10, 11]


@pytest.mark.asyncio
async def test_audio_bytes_cleared_and_interrupt_payload_slim(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        wav = (PROJECT_ROOT / "samples" / "canonical_voice_order.wav").read_bytes()
        hint = (PROJECT_ROOT / "samples" / "canonical_voice_order.txt").read_text(encoding="utf-8")
        await engine.process_message(
            thread_id="audio-clear",
            customer_phone="0790000010",
            customer_name="أم لين",
            message_kind="audio",
            audio_filename="canonical_voice_order.wav",
            audio_bytes_b64=base64.b64encode(wav).decode("ascii"),
            transcript_hint=hint,
        )
        state = await engine.get_thread_state("audio-clear")
        assert state.get("audio_bytes_b64") is None
        assert state.get("stt_result", {}).get("transcript")

        echo = await engine.process_message(
            thread_id="slim-interrupt",
            customer_phone="0790000011",
            customer_name="سارة",
            text="بدي ٢ صينية كنافة ناعمة 2026-12-23 الساعة ٥ العصر توصيل على عبدون شارع 10 عمارة 5",
        )
        assert echo["interrupted"] is False
        order = await engine.process_message(
            thread_id="slim-interrupt",
            customer_phone="0790000011",
            customer_name="سارة",
            text="تأكيد",
        )
        assert order["interrupted"] is True
        snap = await engine._graph.aget_state({"configurable": {"thread_id": "slim-interrupt"}})
        interrupt_values = [i.value for task in snap.tasks for i in task.interrupts]
        assert interrupt_values
        payload = interrupt_values[0]
        assert len(json.dumps(payload, ensure_ascii=False)) < 500
        assert payload["approval_id"] == order["approval_card"]["approval_id"]
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_long_thread_checkpoint_lists_are_bounded(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        for _ in range(12):
            await engine.process_message(
                thread_id="long-bounded",
                customer_phone="0790000012",
                customer_name="عميل",
                text="قديش كيلو المعمول؟ وبتوصلوا على طبربور؟",
            )
        snap = await engine._graph.aget_state({"configurable": {"thread_id": "long-bounded"}})
        state = dict(snap.values)
        assert len(state["trace_events"]) <= TRACE_EVENTS_LIMIT
        assert len(state["chat_history"]) <= CHAT_HISTORY_LIMIT
    finally:
        await engine.shutdown()
