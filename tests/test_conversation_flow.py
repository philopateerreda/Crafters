"""Conversation-flow regressions: menu mentions are inquiries, drafts survive stops."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from contracts.schemas import ExtractedItem
from src.config import Settings
from src.graph.workflow import MicroCraftWorkflowEngine
from src.system1.policy import evaluate_routing_policy


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "sqlite_db_path": str(tmp_path / "microcraft.db"),
        "checkpoint_db_path": str(tmp_path / "checkpoints.db"),
        "invoice_output_dir": str(tmp_path / "invoices"),
        "local_fallback": True,
        "system1_backend": "rule",
        "gemini_api_key": "",
        "openjev_api_key": "",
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
async def test_bare_item_is_inquiry_then_followup_completes_order(tmp_path: Path) -> None:
    engine = await _engine(tmp_path)
    try:
        await engine.process_message(
            thread_id="flow-bare",
            customer_phone="0790000010",
            customer_name="Umm Lee",
            text="hello",
        )
        inquiry = await engine.process_message(
            thread_id="flow-bare",
            customer_phone="0790000010",
            customer_name="Umm Lee",
            text="مسخن",
        )
        assert inquiry["execution_path"] == "AGENT_MENU_INQUIRY"
        assert inquiry["interrupted"] is False
        assert inquiry["approval_card"] is None
        assert "مسخن" in inquiry["customer_reply"]
        assert "د.أ" in inquiry["customer_reply"]

        snap = await engine._graph.aget_state({"configurable": {"thread_id": "flow-bare"}})
        draft = dict(snap.values)["pending_clarification_state"]
        assert draft["items"][0]["raw_name"] == "مسخن"

        order = await engine.process_message(
            thread_id="flow-bare",
            customer_phone="0790000010",
            customer_name="Umm Lee",
            text="٢ توصيل على عبدون شارع 10 عمارة 5 بكرا ٥ العصر",
        )
        assert order["interrupted"] is False
        assert order["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert order["pricing"]["total_jod"] > 0

        confirmed = await engine.process_message(
            thread_id="flow-bare",
            customer_phone="0790000010",
            customer_name="Umm Lee",
            text="تأكيد",
        )
        assert confirmed["interrupted"] is True
        assert confirmed["approval_card"]["card_type"] == "new_order"
        assert len(confirmed["matched_lines"]) == 1
        assert confirmed["matched_lines"][0]["quantity"] == 2.0
        assert "مسخن" in confirmed["matched_lines"][0]["name_ar"]
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_new_message_cannot_clobber_pending_hitl_card(tmp_path: Path) -> None:
    engine = await _engine(tmp_path)
    try:
        echo = await engine.process_message(
            thread_id="flow-pending",
            customer_phone="0790000010",
            customer_name="سالم",
            text="بدي ٢ صينية كنافة ناعمة 2027-01-02 الساعة ٥ العصر توصيل على عبدون شارع 10 عمارة 5",
        )
        assert echo["interrupted"] is False
        assert echo["execution_path"] == "ORDER_CUSTOMER_CONFIRM"

        first = await engine.process_message(
            thread_id="flow-pending",
            customer_phone="0790000010",
            customer_name="سالم",
            text="تأكيد",
        )
        assert first["interrupted"] is True
        aid = first["approval_card"]["approval_id"]
        before = await engine._graph.aget_state({"configurable": {"thread_id": "flow-pending"}})
        turn_before = dict(before.values).get("turn_count")

        second = await engine.process_message(
            thread_id="flow-pending",
            customer_phone="0790000010",
            customer_name="عميل",
            text="hello",
        )
        assert second["interrupted"] is True
        assert second["blocked_pending_hitl"] is True
        assert second["approval_card"]["approval_id"] == aid

        after = await engine._graph.aget_state({"configurable": {"thread_id": "flow-pending"}})
        values = dict(after.values)
        assert values["turn_count"] == turn_before
        assert values["approval_card"]["approval_id"] == aid
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_explicit_order_verb_is_not_treated_as_bare_mention(tmp_path: Path) -> None:
    engine = await _engine(tmp_path)
    try:
        res = await engine.process_message(
            thread_id="flow-commit",
            customer_phone="0790000010",
            customer_name="عميل",
            text="بدي مسخن",
        )
        assert res["execution_path"] != "AGENT_MENU_INQUIRY"
        assert res["clarification_needed"] is True
    finally:
        await engine.shutdown()


def test_followup_quantity_updates_the_remembered_item(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    from src.engine.menu_matcher import MenuMatcher
    from src.system2.extractor import System2Extractor

    matcher = MenuMatcher.from_files(
        settings.resolve_path(settings.menu_catalog_path),
        settings.resolve_path(settings.delivery_zones_path),
    )
    extractor = System2Extractor(settings, matcher)
    prior = {
        "items": [ExtractedItem(raw_name="مسخن", quantity=1.0).model_dump()],
        "delivery_mode": "unknown",
        "delivery_zone_raw": None,
        "requested_date_raw": None,
        "requested_time_raw": None,
    }
    res = extractor.extract("٢ توصيل على عبدون", prior_missing_state=prior)
    assert len(res.items) == 1
    assert res.items[0].quantity == 2.0
    assert res.delivery_mode == "delivery"
    assert res.delivery_zone_raw == "عبدون"


@pytest.mark.asyncio
async def test_watchdog_stop_preserves_the_order_draft(tmp_path: Path) -> None:
    engine = await _engine(tmp_path, agent_max_wall_sec=1.0)
    original_invoke = engine.nodes.tool_registry.invoke
    slowed = {"done": False}

    async def slow_first_match(name: str, args: dict[str, Any]) -> Any:
        if name == "match_menu" and not slowed["done"]:
            slowed["done"] = True
            await asyncio.sleep(1.4)
        return await original_invoke(name, args)

    engine.nodes.tool_registry.invoke = slow_first_match  # type: ignore[method-assign]
    try:
        triage = engine.nodes.s1_router.classify("بدي مسخن")
        policy = evaluate_routing_policy(triage, "بدي مسخن")
        state = {
            "thread_id": "flow-watchdog",
            "run_id": "run-flow-watchdog",
            "customer_phone": "0790000010",
            "customer_name": "عميل",
            "channel": "console",
            "raw_input_text": "بدي مسخن",
            "triage_result": triage.model_dump(),
            "policy_decision": policy.model_dump(),
            "audit_hashes": [],
            "chat_history": [],
            "trace_events": [],
        }
        res = await engine.nodes.agent_plan_execute_node(state)  # type: ignore[arg-type]
        assert res["execution_path"] == "OWNER_ESCALATE"
        draft = res.get("pending_clarification_state") or {}
        assert draft.get("items") and draft["items"][0]["raw_name"] == "مسخن"
        assert "ضغط" in res["customer_reply"]
    finally:
        engine.nodes.tool_registry.invoke = original_invoke  # type: ignore[method-assign]
        await engine.shutdown()
