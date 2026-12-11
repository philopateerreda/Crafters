"""Batch 3 regression tests: caching, async offload, thread serialization, SSE cleanup, recovery."""

from __future__ import annotations

import asyncio
import base64
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest

from contracts.schemas import ExtractedItem, OwnerDecision, STTResult
from src.agent.trace import TraceBroadcaster
from src.channels.base import resume_hitl_decision
from src.config import Settings, set_active_settings
from src.graph.mcp_gateway import MCPToolGateway
from src.graph.workflow import MicroCraftWorkflowEngine
from src.scheduler.proactive import ProactiveScheduler


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "sqlite_db_path": str(tmp_path / "microcraft.db"),
        "checkpoint_db_path": str(tmp_path / "checkpoints.db"),
        "invoice_output_dir": str(tmp_path / "invoices"),
        "local_fallback": True,
        "system1_backend": "rule",
        "gemini_api_key": "",
        "telegram_bot_token": "",
        "whatsapp_access_token": "",
        "proactive_scheduler_enabled": False,
    }
    values.update(overrides)
    return Settings(**values)


async def _engine(tmp_path: Path, **overrides: Any) -> MicroCraftWorkflowEngine:
    engine = MicroCraftWorkflowEngine(_settings(tmp_path, **overrides))
    await engine.startup()
    return engine


@pytest.mark.asyncio
async def test_concurrent_same_thread_turns_are_serialized(tmp_path: Path) -> None:
    engine = await _engine(tmp_path)
    try:
        await asyncio.gather(
            engine.process_message(
                thread_id="same-thread",
                customer_phone="0790000010",
                customer_name="عميل",
                text="قديش كيلو المعمول؟",
            ),
            engine.process_message(
                thread_id="same-thread",
                customer_phone="0790000010",
                customer_name="عميل",
                text="قديش صينية الكنافة؟",
            ),
        )
        snap = await engine._graph.aget_state({"configurable": {"thread_id": "same-thread"}})
        values = dict(snap.values)
        assert values["turn_count"] == 2
        assert len(values["chat_history"]) == 4
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_scheduler_tick_contends_with_live_order_without_busy(tmp_path: Path) -> None:
    engine = await _engine(tmp_path)
    try:
        scheduler = ProactiveScheduler(engine, engine.settings)
        echo = await engine.process_message(
            thread_id="sched-contention",
            customer_phone="0790000010",
            customer_name="أم لين",
            text="بدي ٢ صينية كنافة ناعمة 2026-12-27 الساعة ٥ العصر توصيل على عبدون شارع 10 عمارة 5",
        )
        assert echo["interrupted"] is False
        order_task = engine.process_message(
            thread_id="sched-contention",
            customer_phone="0790000010",
            customer_name="أم لين",
            text="تأكيد",
        )
        order_res, tick_res = await asyncio.gather(order_task, scheduler.run_tick())
        assert order_res["interrupted"] is True
        assert tick_res["status"] in {"ok", "paused"}
        state = await engine.get_thread_state("sched-contention")
        assert state["interrupted"] is True
        assert state["approval_card"] is not None
    finally:
        await engine.shutdown()


def test_trace_broadcaster_unsubscribe_lru_and_event_cap() -> None:
    broadcaster = TraceBroadcaster()
    q = broadcaster.subscribe("thread-a")
    broadcaster.unsubscribe("thread-a", q)
    assert "thread-a" not in broadcaster._subscribers

    for i in range(broadcaster.MAX_THREAD_HISTORIES + 50):
        broadcaster.emit(
            event_type="tool_called",
            thread_id=f"thread-{i}",
            run_id="r",
            plan_id="p",
            model_id="deterministic_fallback",
        )
    assert len(broadcaster._recent_events) <= broadcaster.MAX_THREAD_HISTORIES

    for _ in range(broadcaster.MAX_EVENTS_PER_THREAD + 20):
        broadcaster.emit(
            event_type="tool_called",
            thread_id="thread-cap",
            run_id="r",
            plan_id="p",
            model_id="deterministic_fallback",
        )
    history = broadcaster.get_history("thread-cap")
    assert len(history) == broadcaster.MAX_EVENTS_PER_THREAD
    seqs = [int(e["seq"]) for e in history]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)


@pytest.mark.asyncio
async def test_gateway_catalog_cache_invalidates_on_mtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = tmp_path / "catalog.json"
    catalog.write_text("[]", encoding="utf-8")
    settings = _settings(tmp_path, menu_catalog_path=str(catalog))
    gateway = MCPToolGateway(settings)
    calls: list[str] = []

    class FakeClient:
        def __init__(self, _server: Any) -> None:
            pass

        async def __aenter__(self) -> FakeClient:
            return self

        async def __aexit__(self, *_exc: Any) -> bool:
            return False

        async def call_tool(self, name: str, _args: dict[str, Any]) -> Any:
            calls.append(name)
            return types.SimpleNamespace(structured_content={"result": [{"item_id": "CACHED"}]})

    monkeypatch.setattr("src.graph.mcp_gateway.Client", FakeClient)
    try:
        first = await gateway.read_menu_catalog()
        second = await gateway.read_menu_catalog()
        assert first == second == [{"item_id": "CACHED"}]
        assert len(calls) == 1
        catalog.write_text("[]", encoding="utf-8")
        import os

        os.utime(catalog, (time.time() + 5, time.time() + 5))
        await gateway.read_menu_catalog()
        assert len(calls) == 2
    finally:
        set_active_settings(None)


@pytest.mark.asyncio
async def test_tool_registry_match_menu_uses_authoritative_in_memory_matcher(tmp_path: Path) -> None:
    engine = await _engine(tmp_path)

    async def _boom() -> list[dict[str, Any]]:
        raise AssertionError("match_menu must not re-read the catalog over MCP")

    engine.nodes.gateway.read_menu_catalog = _boom  # type: ignore[method-assign]
    try:
        res = await engine.nodes.tool_registry.invoke(
            "match_menu",
            {"items": [ExtractedItem(raw_name="كنافة ناعمة", quantity=2.0).model_dump()]},
        )
        assert res["matched_lines"]
        assert res["matched_lines"][0]["quantity"] == 2.0
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_stt_runs_off_the_event_loop_thread(tmp_path: Path) -> None:
    engine = await _engine(tmp_path)
    seen: list[str] = []

    def fake_transcribe(**_kwargs: Any) -> STTResult:
        seen.append(threading.current_thread().name)
        return STTResult(transcript="قديش كيلو المعمول؟", confidence=1.0, provider="thread_probe")

    engine.nodes.stt.transcribe_bytes = fake_transcribe  # type: ignore[method-assign]
    try:
        await engine.process_message(
            thread_id="stt-thread",
            customer_phone="0790000010",
            customer_name="عميل",
            message_kind="audio",
            audio_filename="voice.wav",
            audio_bytes_b64=base64.b64encode(b"\x00" * 64).decode("ascii"),
        )
    finally:
        await engine.shutdown()
    assert seen
    assert seen[0] != threading.main_thread().name


@pytest.mark.asyncio
async def test_watchdog_wall_clock_bounds_slow_extraction(tmp_path: Path) -> None:
    engine = await _engine(tmp_path, agent_max_wall_sec=1.0)

    def slow_extract(**_kwargs: Any) -> Any:
        time.sleep(1.5)
        raise AssertionError("slow extraction should have been timed out")

    engine.nodes.s2_extractor.extract = slow_extract  # type: ignore[method-assign]
    try:
        res = await engine.process_message(
            thread_id="slow-extract",
            customer_phone="0790000010",
            customer_name="عميل",
            text="بدي ٢ كنافة ناعمة 2026-12-28 الساعة ٥ العصر استلام",
        )
    finally:
        await engine.shutdown()
    assert res["execution_path"] == "OWNER_ESCALATE"
    card = res["approval_card"]
    assert card["security_banner"] and "watchdog" in card["security_banner"].lower()


@pytest.mark.asyncio
async def test_mandatory_skeleton_dispatches_three_tools_in_parallel(tmp_path: Path) -> None:
    engine = await _engine(tmp_path)
    barrier = asyncio.Barrier(3)
    armed = {"on": False}
    original_invoke = engine.nodes.tool_registry.invoke
    original_skeleton = engine.nodes.executor.enforce_mandatory_skeleton
    skeleton_tools = {"price_order", "check_bom", "find_oven_slots"}

    async def invoke_with_barrier(name: str, args: dict[str, Any]) -> Any:
        if armed["on"] and name in skeleton_tools:
            await asyncio.wait_for(barrier.wait(), timeout=2.0)
        return await original_invoke(name, args)

    async def armed_skeleton(*args: Any, **kwargs: Any) -> Any:
        armed["on"] = True
        try:
            return await original_skeleton(*args, **kwargs)
        finally:
            armed["on"] = False

    engine.nodes.tool_registry.invoke = invoke_with_barrier  # type: ignore[method-assign]
    engine.nodes.executor.enforce_mandatory_skeleton = armed_skeleton  # type: ignore[method-assign]
    try:
        echo = await engine.process_message(
            thread_id="skeleton-parallel",
            customer_phone="0790000010",
            customer_name="سالم",
            text="بدي ٢ صينية كنافة ناعمة 2026-12-29 الساعة ٥ العصر توصيل على عبدون شارع 10 عمارة 5",
        )
        assert echo["interrupted"] is False
        res = await engine.process_message(
            thread_id="skeleton-parallel",
            customer_phone="0790000010",
            customer_name="سالم",
            text="تأكيد",
        )
        assert res["interrupted"] is True
        assert res["pricing"]["total_jod"] > 0
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_crash_in_recompute_is_recoverable_without_duplicate_facts(tmp_path: Path) -> None:
    engine = await _engine(tmp_path)
    try:
        echo = await engine.process_message(
            thread_id="recompute-recovery",
            customer_phone="0790000010",
            customer_name="سالم",
            text="بدي ٢ صينية كنافة ناعمة 2026-12-30 الساعة ٥ العصر توصيل على عبدون شارع 10 عمارة 5",
        )
        assert echo["interrupted"] is False
        turn = await engine.process_message(
            thread_id="recompute-recovery",
            customer_phone="0790000010",
            customer_name="سالم",
            text="تأكيد",
        )
        assert turn["interrupted"] is True
        first_card = turn["approval_card"]
        original_batch = engine.nodes.ledger.record_facts_batch
        fired = {"done": False}

        def failing_batch(*args: Any, **kwargs: Any) -> Any:
            if not fired["done"]:
                fired["done"] = True
                raise RuntimeError("simulated crash inside recompute")
            return original_batch(*args, **kwargs)

        engine.nodes.ledger.record_facts_batch = failing_batch  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="simulated crash"):
                await resume_hitl_decision(
                    engine,
                    "recompute-recovery",
                    OwnerDecision(
                        action="edit",
                        recompute_only=True,
                        edit_instruction="الكمية 3",
                        decided_by="owner",
                    ),
                )
        finally:
            engine.nodes.ledger.record_facts_batch = original_batch  # type: ignore[method-assign]

        claimed, recovered = await resume_hitl_decision(
            engine,
            "recompute-recovery",
            OwnerDecision(action="approve", decided_by="owner"),
        )
        assert claimed is True
        assert recovered["interrupted"] is True
        v2_card = recovered["approval_card"]
        assert v2_card["approval_id"] == f"{first_card['approval_id']}-v2"
        assert v2_card["pricing"]["total_jod"] != first_card["pricing"]["total_jod"]

        facts = engine.nodes.ledger.get_facts_for_plan(v2_card["plan_id"])
        keys = [f["fact_key"] for f in facts]
        assert keys == sorted(set(keys), key=keys.index)  # no duplicate fact keys

        final = await resume_hitl_decision(
            engine,
            "recompute-recovery",
            OwnerDecision(action="approve", decided_by="owner"),
        )
        assert final[0] is True
        assert final[1]["order_record"]["status"] == "confirmed"
    finally:
        await engine.shutdown()
