"""Batch 4 regression tests: matcher precompute, memoized normalization, patch containment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from contracts.schemas import ExtractedItem, OwnerDecision
from src.agent.executor import verify_numeric_grounding
from src.channels.base import resume_hitl_decision
from src.config import Settings
from src.engine.menu_matcher import MenuMatcher, normalize_arabic
from src.graph.workflow import MicroCraftWorkflowEngine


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


def test_menu_matcher_precomputed_candidates_preserve_results(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    matcher = MenuMatcher.from_files(
        settings.resolve_path(settings.menu_catalog_path),
        settings.resolve_path(settings.delivery_zones_path),
    )
    assert len(matcher._catalog_candidates) == len(matcher.catalog)
    assert len(matcher._zone_candidates) == len(matcher.zones)

    line = matcher.match_item(ExtractedItem(raw_name="كنافة ناعمة", quantity=2.0))
    assert line is not None and line.quantity == 2.0
    assert matcher.match_zone("عبدون") is not None
    assert matcher.search_menu_for_inquiry("قديش كيلو المعمول؟")
    assert matcher.search_zones_for_inquiry("بتوصلوا على طبربور؟")


def test_normalize_arabic_is_memoized() -> None:
    normalize_arabic.cache_clear()
    first = normalize_arabic("صينية كنافة ناعمة")
    second = normalize_arabic("صينية كنافة ناعمة")
    assert first == second
    info = normalize_arabic.cache_info()
    assert info.hits >= 1 and info.misses == 1
    normalize_arabic.cache_clear()


def test_numeric_grounding_still_accepts_dates_times_and_rejects_fabrications() -> None:
    facts = [
        {"fact_key": "item:KUNAFA", "value": {"name_ar": "كنافة", "price_jod": 15.0}, "superseded": False},
        {"fact_key": "oven_slot_start", "value": "2026-12-20T16:00:00+03:00", "superseded": False},
    ]
    ok, bad = verify_numeric_grounding(
        "الإجمالي 15.00 د.أ والموعد 2026-12-20 الساعة 16:00", facts
    )
    assert ok and bad == []

    ok_bad, ungrounded = verify_numeric_grounding("الإجمالي 99.00 د.أ", facts)
    assert not ok_bad and "99.00" in ungrounded

    ok_old, _ = verify_numeric_grounding(
        "الإجمالي 33.00 د.أ",
        [{"fact_key": "total_jod", "value": 33.0, "superseded": True}],
    )
    assert ok_old is False


@pytest.mark.asyncio
async def test_invalid_plan_patch_is_rejected_and_never_applied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        echo = await engine.process_message(
            thread_id="patch-reject",
            customer_phone="0790000010",
            customer_name="سالم",
            text="بدي ٢ صينية كنافة ناعمة 2026-12-31 الساعة ٥ العصر توصيل على عبدون شارع 10 عمارة 5",
        )
        assert echo["interrupted"] is False
        turn = await engine.process_message(
            thread_id="patch-reject",
            customer_phone="0790000010",
            customer_name="سالم",
            text="تأكيد",
        )
        assert turn["interrupted"] is True
        v1 = turn["approval_card"]
        v1_qty = v1["lines"][0]["quantity"]

        def boom(*_args: Any, **_kwargs: Any) -> Any:
            raise ValueError("invalid patch operation")

        monkeypatch.setattr("src.graph.nodes.apply_plan_patch", boom)
        claimed, res = await resume_hitl_decision(
            engine,
            "patch-reject",
            OwnerDecision(
                action="edit",
                recompute_only=True,
                edit_instruction="الكمية 3",
                decided_by="owner",
            ),
        )
        assert claimed is True
        assert res["interrupted"] is True
        assert res["approval_card"]["lines"][0]["quantity"] == v1_qty

        events = [
            r.event_type for r in engine.nodes.ledger.get_thread_records("patch-reject")
        ]
        assert "plan_patch_rejected" in events
    finally:
        await engine.shutdown()
