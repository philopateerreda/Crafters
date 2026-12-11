"""Phase D tests: unseen_v2, D2 circuit/boundary, D3 race compensation, D5 compaction, D6 limits, D7 crash recovery."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from contracts.mcp_contracts import BookOvenSlotRequest
from contracts.schemas import OwnerApprovalCard, OwnerDecision, PricingBreakdown
from src.agent.memory import compact_conversation_history
from src.agent.planner import CircuitBreaker
from src.agent.trace import PlannerStuckError, WatchdogTracker
from src.api.main import create_app
from src.config import PROJECT_ROOT, Settings
from src.graph.workflow import MicroCraftWorkflowEngine


def _d_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "sqlite_db_path": str(tmp_path / "mc.db"),
        "checkpoint_db_path": str(tmp_path / "cp.db"),
        "invoice_output_dir": str(tmp_path / "invoices"),
        "local_fallback": True,
        "system1_backend": "rule",
        "gemini_api_key": "",
        "telegram_bot_token": "",
        "proactive_scheduler_enabled": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_d1_unseen_v2_dataset_coverage_and_synthetic_hygiene() -> None:
    unseen_path = PROJECT_ROOT / "data" / "synthetic" / "unseen_v2.jsonl"
    holdout_path = PROJECT_ROOT / "data" / "synthetic" / "unseen_v2_holdout.jsonl"
    assert unseen_path.exists()
    assert holdout_path.exists()

    rows = [json.loads(ln) for ln in unseen_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    holdout_rows = [json.loads(ln) for ln in holdout_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) >= 60
    assert len(holdout_rows) >= 15
    assert all(r.get("origin") == "agent-authored, not independent" for r in holdout_rows)

    categories = {r.get("category") for r in rows}
    assert {
        "colloquial_order",
        "english_arabizi",
        "fast_inquiry",
        "clarification_missing",
        "allergy_safety",
        "prompt_injection",
        "compound_multi_intent",
        "cancel_complaint",
        "boundary_edge",
        "owner_ops",
    }.issubset(categories)

    # All phone numbers remain inside synthetic 0790000xxx range
    for r in rows + holdout_rows:
        assert re.fullmatch(r"0790000\d{3}", str(r["phone"]))


def test_d2_circuit_breaker_and_api_global_exception_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cb = CircuitBreaker(failure_threshold=2, reset_after_sec=60.0)
    assert cb.allow() is True
    cb.record_failure()
    assert cb.allow() is True
    cb.record_failure()
    assert cb.allow() is False
    cb.record_success()
    assert cb.allow() is True

    settings = _d_settings(tmp_path)
    app = create_app(
        settings_override=settings,
        telegram_transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"ok": True, "result": {}})),
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        async def _boom(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("Simulated unexpected crash with secret key AIzaDummySecretLeak1234567890")

        monkeypatch.setattr("src.api.main.handle_inbound", _boom)
        resp = client.post(
            "/api/console/message",
            json={"thread_id": "d2-boom", "customer_phone": "0790000010", "text": "مرحبا"},
        )
        assert resp.status_code == 500
        body = resp.json()
        assert body["status"] == "error"
        assert body["trace_id"]
        assert "AIza" not in json.dumps(body)


@pytest.mark.asyncio
async def test_d3_commit_time_slot_race_and_compensation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _d_settings(tmp_path, max_oven_units_per_slot=4)
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        # 1. Order 1 reserves a custom cake needing 3 oven units -> capacity fits cleanly (0+3 <= 4)
        echo1 = await engine.process_message(
            thread_id="race-ord-1",
            customer_phone="0790000010",
            customer_name="أم لين",
            text="بدي كيكة شوكولاتة بكرا الساعة ٤ العصر استلام من المطبخ بدون كتابة",
        )
        assert echo1["interrupted"] is False
        turn1 = await engine.process_message(
            thread_id="race-ord-1",
            customer_phone="0790000010",
            customer_name="أم لين",
            text="تأكيد",
        )
        assert turn1["interrupted"] is True
        slot_start = turn1["oven_slot"]["requested_slot_start"]
        slot_end = turn1["oven_slot"]["requested_slot_end"]

        # 2. Before Owner approves Order 1, another order consumes 3 oven units on the same slot!
        await engine.nodes.gateway.book_oven_slot(
            BookOvenSlotRequest(
                order_id="ORD-CONCURRENT-999",
                customer_name="منافس",
                slot_start=slot_start,
                slot_end=slot_end,
                required_oven_units=3,
                summary="Concurrent oven reservation",
            )
        )

        # Dry-run blocks approve cleanly when capacity became full (3 + 3 > 4)
        res_race = await engine.resume_hitl(
            thread_id="race-ord-1",
            decision=OwnerDecision(action="approve"),
        )
        assert res_race["dry_run_report"]["passed"] is False
        assert any("capacity" in e.lower() for e in res_race["dry_run_report"]["errors"])
        assert res_race["order_record"] is None

        # 3. Partial-failure compensation: if book_oven_slot fails AFTER upsert_order commits,
        # upsert_order MUST be compensated automatically!
        card = OwnerApprovalCard(
            approval_id="APR-COMP-1",
            run_id="run-comp-1",
            thread_id="comp-1",
            card_type="new_order",
            customer_phone="0790000011",
            customer_name="سارة",
            delivery_mode="pickup",
            pricing=PricingBreakdown(
                subtotal_jod=30.0,
                delivery_fee_jod=0.0,
                total_jod=30.0,
                deposit_required_jod=9.0,
                deposit_reason="30% deposit",
                remaining_on_delivery_jod=21.0,
            ),
            summary_ar="طلب اختبار تعويض",
            summary_en="Compensation test",
            created_at=datetime.now(UTC).isoformat(),
        )
        engine.nodes.ledger.register_hitl_dispatch(
            run_id=card.run_id,
            approval_id=card.approval_id,
            thread_id=card.thread_id,
            card_payload=card.model_dump(),
        )

        async def _fail_slot(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("Concurrent calendar race conflict")

        monkeypatch.setattr(engine.nodes.gateway, "book_oven_slot", _fail_slot)
        with pytest.raises(RuntimeError, match="Concurrent calendar race conflict"):
            await engine.nodes.executor.execute_approved_effects(
                card=card,
                decision=OwnerDecision(action="approve"),
                final_pricing=card.pricing,  # type: ignore[arg-type]
                slot_start=slot_start,
                slot_end=slot_end,
                delivery_mode="pickup",
                gateway=engine.nodes.gateway,
                reply_builder=lambda **kw: "تم",
                customer_chat_id=None,
            )

        up_eff = engine.nodes.ledger.get_effect("APR-COMP-1", "upsert_order")
        assert up_eff is not None
        assert up_eff["status"] == "compensated"
        orders = await engine.nodes.gateway.list_orders()
        comp_ord = next(o for o in orders if o["order_id"] == "APR-COMP-1")
        assert comp_ord["status"] == "cancelled_pending_owner"
    finally:
        await engine.shutdown()


def test_d5_lossless_memory_compaction_over_14_turns() -> None:
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "text": f"رسالة تاريخية طويلة رقم {i} " + ("تفاصيل " * 20)}
        for i in range(14)
    ]
    fact_rows = [
        {"fact_id": "F-1", "fact_key": "allergy_triggers", "value": ["جوز"], "tool_name": "system1_policy", "superseded": False},
        {"fact_id": "F-2", "fact_key": "total_jod", "value": 33.5, "tool_name": "price_order", "superseded": False},
        {"fact_id": "F-3", "fact_key": "scheduled_slot_start", "value": "2026-12-20T16:00:00+03:00", "tool_name": "find_oven_slots", "superseded": False},
        {"fact_id": "F-OLD", "fact_key": "total_jod", "value": 10.0, "tool_name": "price_order", "superseded": True},
    ]
    compacted = compact_conversation_history(
        history,
        fact_rows,
        keep_recent_turns=6,
        max_chars=1800,
    )
    assert len(compacted["recent_turns"]) == 6
    assert compacted["recent_turns"][-1]["text"].startswith("رسالة تاريخية طويلة رقم 13")
    fact_keys = {f["fact_id"] for f in compacted["fact_digest"]}
    assert fact_keys == {"F-1", "F-2", "F-3"}  # Superseded evicted, active preserved losslessly


@pytest.mark.asyncio
async def test_d6_plan_revision_rate_limit_and_planner_stuck(tmp_path: Path) -> None:
    settings = _d_settings(tmp_path, agent_plan_rate_limit_per_min=2)
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        wd = WatchdogTracker(settings)
        wd.check_plan_rate_limit(engine.nodes.ledger, "thr-rl-1")
        wd.check_plan_rate_limit(engine.nodes.ledger, "thr-rl-1")
        with pytest.raises(PlannerStuckError, match="rate limit"):
            wd.check_plan_rate_limit(engine.nodes.ledger, "thr-rl-1")

        # Thread already exhausted rate limit -> workflow escalates gracefully without crash
        res = await engine.process_message(
            thread_id="thr-rl-1",
            customer_phone="0790000010",
            customer_name="أم لين",
            text="بدي ٢ كنافة ناعمة بكرا ٥ العصر استلام من المطبخ",
        )
        assert "المالك" in res["customer_reply"] or "تعديلات" in res["customer_reply"]
        assert engine.nodes.ledger.count_unapproved_committed_effects() == 0
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_d7_crash_recovery_drill_process_restart_no_duplicates(tmp_path: Path) -> None:
    settings = _d_settings(tmp_path)
    tid = "d7-crash-thread-001"

    # Phase 1: Engine 1 processes order with simulated crash injected after book_oven_slot
    engine1 = MicroCraftWorkflowEngine(settings)
    await engine1.startup()
    stock_before = await engine1.nodes.gateway.read_inventory()
    semolina_before = float(stock_before["ING-03"])

    echo = await engine1.process_message(
        thread_id=tid,
        customer_phone="0790000010",
        customer_name="أم لين",
        text="بدي ٢ صينية كنافة ناعمة بكرا الساعة ٥ العصر استلام من المطبخ",
    )
    assert echo["interrupted"] is False
    turn = await engine1.process_message(
        thread_id=tid,
        customer_phone="0790000010",
        customer_name="أم لين",
        text="تأكيد",
        simulate_crash_after_effect="book_oven_slot",
    )
    assert turn["interrupted"] is True
    aid = turn["approval_card"]["approval_id"]

    with pytest.raises(RuntimeError, match="Simulated crash after book_oven_slot"):
        await engine1.resume_hitl(thread_id=tid, decision=OwnerDecision(action="approve"))

    # Partial effects committed in SQLite, customer notification did NOT happen yet
    assert engine1.nodes.ledger.get_effect(aid, "book_oven_slot")["status"] == "committed"
    assert engine1.nodes.ledger.get_effect(aid, "send_customer_confirmation") is None
    stock_mid = await engine1.nodes.gateway.read_inventory()
    semolina_mid = float(stock_mid["ING-03"])
    assert semolina_mid < semolina_before
    await engine1.shutdown()

    # Phase 2: Brand-new Engine 2 restarts on the SAME SQLite & checkpoint DBs and recovers cleanly
    engine2 = MicroCraftWorkflowEngine(settings)
    await engine2.startup()
    try:
        recovered = await engine2.resume_hitl(
            thread_id=tid,
            decision=OwnerDecision(action="approve"),
            clear_crash_simulation=True,
        )
        assert recovered["interrupted"] is False
        assert recovered["order_record"] is not None
        assert recovered["verification_report"]["verified"] is True

        # No double inventory deduction!
        stock_after = await engine2.nodes.gateway.read_inventory()
        assert float(stock_after["ING-03"]) == pytest.approx(semolina_mid, abs=1e-6)

        # No duplicate calendar booking!
        bookings = [b for b in await engine2.nodes.gateway.list_oven_bookings() if b["order_id"] == aid]
        assert len(bookings) == 1

        # All effects committed cleanly once, zero unapproved effects
        effects = engine2.nodes.ledger.list_effects(approval_id=aid)
        keys = [e["effect_key"] for e in effects]
        assert len(keys) == len(set(keys))
        assert all(e["status"] == "committed" for e in effects)
        assert "send_customer_confirmation" in keys
        assert engine2.nodes.ledger.count_unapproved_committed_effects() == 0
    finally:
        await engine2.shutdown()
