"""Batch 1 regression tests: extraction, JOD money math, pause window, crash-window replay, HITL CAS."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from contracts.schemas import MatchedOrderLine, OwnerDecision
from src.channels.base import resume_hitl_decision
from src.config import Settings
from src.engine.menu_matcher import MenuMatcher
from src.engine.pricing import PricingEngine
from src.graph.workflow import MicroCraftWorkflowEngine
from src.system2.extractor import System2Extractor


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


def _extractor(settings: Settings) -> System2Extractor:
    matcher = MenuMatcher.from_files(
        settings.resolve_path(settings.menu_catalog_path),
        settings.resolve_path(settings.delivery_zones_path),
    )
    return System2Extractor(settings, matcher)


def _line(unit_price: float, qty: float) -> MatchedOrderLine:
    return MatchedOrderLine(
        item_id="TEST-ITEM",
        name_ar="صنف اختبار",
        name_en="Test item",
        raw_query="صنف اختبار",
        match_score=100.0,
        quantity=qty,
        unit="tray",
        unit_price_jod=unit_price,
        line_total_jod=unit_price * qty,
    )


def test_multi_item_order_separated_by_arabic_waw_extracts_every_item(tmp_path: Path) -> None:
    """'٢ كنافة و ٣ معمول' must yield TWO items with the right quantities."""
    extractor = _extractor(_settings(tmp_path))
    res = extractor.extract("بدي ٢ كنافة ناعمة و ٣ معمول بالتمر")
    got = [(item.raw_name, item.quantity) for item in res.items]
    assert len(got) == 2, got
    assert got[0][1] == 2.0
    assert got[1][1] == 3.0


def test_clock_hour_is_never_used_as_item_quantity(tmp_path: Path) -> None:
    """'بكرا ٨ الصبح' is a time, not eight cakes."""
    extractor = _extractor(_settings(tmp_path))
    res = extractor.extract("بدي كيكة شوكو لعشرين نفر بكرا ٨ الصبح استلام")
    assert len(res.items) == 1
    assert res.items[0].quantity == 1.0
    assert res.requested_time_raw and "8" in res.requested_time_raw
    assert res.requested_date_raw == "بكرا"


def test_jod_three_decimal_precision_and_half_up_deposit() -> None:
    assert PricingEngine.round_to_half_jod(8.25) == 8.5
    assert PricingEngine.round_to_half_jod(2.25) == 2.5

    small = PricingEngine.calculate([_line(0.125, 3.0)], "pickup", None)
    assert small.subtotal_jod == 0.375
    assert small.total_jod == 0.375
    assert small.remaining_on_delivery_jod == 0.375

    threshold = PricingEngine.calculate([_line(13.75, 2.0)], "pickup", None)
    assert threshold.total_jod == 27.5
    assert threshold.deposit_required_jod == 8.5  # half-up, not banker's 8.0


@pytest.mark.asyncio
async def test_pause_toggled_after_dry_run_blocks_all_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        echo = await engine.process_message(
            thread_id="pause-mid-commit",
            customer_phone="0790000010",
            customer_name="أم لين",
            text="بدي ٢ صينية كنافة ناعمة 2026-12-20 الساعة ٥ العصر توصيل على عبدون شارع 10 عمارة 5",
        )
        assert echo["interrupted"] is False
        turn = await engine.process_message(
            thread_id="pause-mid-commit",
            customer_phone="0790000010",
            customer_name="أم لين",
            text="تأكيد",
        )
        assert turn["interrupted"] is True
        aid = turn["approval_card"]["approval_id"]

        original_dry = engine.nodes.executor.run_dry_run

        async def dry_then_pause(*args: Any, **kwargs: Any) -> Any:
            report = await original_dry(*args, **kwargs)
            engine.nodes.ledger.set_runtime_kv("system_paused", "true")
            return report

        monkeypatch.setattr(engine.nodes.executor, "run_dry_run", dry_then_pause)
        try:
            res = await engine.resume_hitl(
                thread_id="pause-mid-commit", decision=OwnerDecision(action="approve")
            )
        finally:
            engine.nodes.ledger.set_runtime_kv("system_paused", "false")

        assert res["order_record"] is None
        assert res["dry_run_report"]["paused"] is True
        assert res["dry_run_report"]["passed"] is False
        assert engine.nodes.ledger.list_effects(approval_id=aid) == []
        assert engine.nodes.ledger.count_unapproved_committed_effects() == 0
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_crash_between_inventory_write_and_effect_commit_does_not_double_deduct(
    tmp_path: Path,
) -> None:
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        echo = await engine.process_message(
            thread_id="crash-window",
            customer_phone="0790000091",
            customer_name="سالم",
            text="بدي ٢ صينية كنافة ناعمة 2026-12-21 الساعة ٥ العصر توصيل على عبدون شارع 10 عمارة 5",
        )
        assert echo["interrupted"] is False
        turn = await engine.process_message(
            thread_id="crash-window",
            customer_phone="0790000091",
            customer_name="سالم",
            text="تأكيد",
        )
        assert turn["interrupted"] is True
        card = turn["approval_card"]
        aid = card["approval_id"]
        target = next(
            r for r in card["inventory"]["requirements"] if float(r["required_qty"]) > 0
        )
        ing = target["ingredient_id"]
        before = float((await engine.nodes.gateway.read_inventory())[ing])

        original_mark = engine.nodes.ledger.mark_effect_committed
        fired = {"done": False}

        def failing_mark(**kwargs: Any) -> Any:
            if kwargs.get("effect_key") == "deduct_inventory_bom" and not fired["done"]:
                fired["done"] = True
                raise RuntimeError("simulated crash after external deduction")
            return original_mark(**kwargs)

        engine.nodes.ledger.mark_effect_committed = failing_mark
        try:
            with pytest.raises(RuntimeError, match="simulated crash"):
                await engine.resume_hitl(
                    thread_id="crash-window", decision=OwnerDecision(action="approve")
                )
        finally:
            engine.nodes.ledger.mark_effect_committed = original_mark

        mid = float((await engine.nodes.gateway.read_inventory())[ing])
        assert (engine.nodes.ledger.get_effect(aid, "deduct_inventory_bom") or {})[
            "status"
        ] == "in_progress"

        recovered = await engine.resume_hitl(
            thread_id="crash-window", decision=OwnerDecision(action="approve")
        )
        assert recovered["order_record"] is not None
        after = float((await engine.nodes.gateway.read_inventory())[ing])
        assert mid == pytest.approx(before - float(target["required_qty"]), abs=1e-6)
        assert after == pytest.approx(mid, abs=1e-6)  # exactly one deduction in total
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_double_click_on_thread_resumes_once(tmp_path: Path) -> None:
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        echo = await engine.process_message(
            thread_id="double-click",
            customer_phone="0790000094",
            customer_name="نايف",
            text="بدي ٢ صينية كنافة ناعمة 2026-12-22 الساعة ٥ العصر توصيل على عبدون شارع 10 عمارة 5",
        )
        assert echo["interrupted"] is False
        turn = await engine.process_message(
            thread_id="double-click",
            customer_phone="0790000094",
            customer_name="نايف",
            text="تأكيد",
        )
        assert turn["interrupted"] is True
        aid = turn["approval_card"]["approval_id"]

        async def click() -> Any:
            return await resume_hitl_decision(
                engine,
                "double-click",
                OwnerDecision(action="approve", decided_by="owner"),
            )

        r1, r2 = await asyncio.gather(click(), click())
        assert sorted([bool(r1[0]), bool(r2[0])]) == [False, True]
        effects = engine.nodes.ledger.list_effects(approval_id=aid)
        keys = [e["effect_key"] for e in effects]
        assert len(keys) == len(set(keys))
        assert len([o for o in await engine.nodes.gateway.list_orders() if o["thread_id"] == "double-click"]) == 1
    finally:
        await engine.shutdown()
