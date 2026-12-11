"""Regression and unit tests for the deterministic slot gate, zone gate, and customer echo confirmation."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from contracts.schemas import (
    CAKE_INSCRIPTION_NONE,
    DeliveryZone,
    OrderDraft,
    OrderDraftItem,
    PricingBreakdown,
)
from src.agent.policy_gate import AgentPlan, PlanStep, SubGoal
from src.agent.trace import WatchdogTracker
from src.config import PROJECT_ROOT, Settings
from src.engine.menu_matcher import MenuMatcher
from src.engine.slot_gate import (
    assert_slot_not_filled,
    compute_order_summary_hash,
    evaluate_slot_gate,
    format_supported_areas,
    is_pure_customer_confirmation,
    render_customer_echo_summary,
    render_slot_question,
    render_unsupported_zone_message,
)
from src.graph.state import merge_order_draft
from src.graph.workflow import MicroCraftWorkflowEngine
from src.llm.providers import (
    CoarenaLLM,
    set_cloudflare_transport,
    set_coarena_transport,
    strip_think_tags,
)
from src.system2.extractor import System2Extractor
from src.system2.responder import System2Responder


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        sqlite_db_path=str(tmp_path / "microcraft.db"),
        checkpoint_db_path=str(tmp_path / "checkpoints.db"),
        invoice_output_dir=str(tmp_path / "invoices"),
        local_fallback=True,
        strict_live_ai=False,
        system1_backend="rule",
        coarena_api_key="",
        gemini_api_key="",
        openjev_api_key="",
        cloudflare_account_id="",
        cloudflare_api_token="",
        telegram_bot_token="",
        whatsapp_access_token="",
        proactive_scheduler_enabled=False,
    )


def _load_zones() -> list[DeliveryZone]:
    raw = json.loads((PROJECT_ROOT / "data" / "delivery_zones.json").read_text(encoding="utf-8"))
    return [DeliveryZone.model_validate(item) for item in raw]


# ---------------------------------------------------------------------------
# 1. Pure slot_gate.py unit tests (priority, single question, assertion guard, rephrasing)
# ---------------------------------------------------------------------------


def test_slot_gate_strict_priority_order_and_single_question() -> None:
    zones = _load_zones()
    draft = OrderDraft(
        items=[
            OrderDraftItem(
                sku="CAKE-CHOC-20",
                name_ar="كيكة شوكولاتة بلجيكية",
                name_en="Belgian Chocolate Cake",
                quantity=1.0,
                quantity_explicit=False,
                is_custom_cake=True,
            )
        ],
        quantity_explicit=False,
    )
    assert draft.missing_slots() == [
        "quantity",
        "requested_datetime",
        "fulfillment_method",
        "customer_name",
        "cake_inscription",
    ]

    d1 = evaluate_slot_gate(draft=draft, supported_zones=zones, lang="ar")
    assert d1.action == "ASK_SLOT"
    assert d1.target_slot == "quantity"
    assert d1.message.count("؟") <= 1

    draft = draft.model_copy(
        update={
            "quantity_explicit": True,
            "items": [draft.items[0].model_copy(update={"quantity_explicit": True})],
        }
    )
    assert draft.missing_slots()[0] == "requested_datetime"
    d2 = evaluate_slot_gate(draft=draft, supported_zones=zones, lang="en")
    assert d2.target_slot == "requested_datetime"
    assert d2.message.count("?") <= 1

    draft = draft.model_copy(update={"requested_date_raw": "بكرا", "requested_time_raw": "17:00"})
    assert draft.missing_slots()[0] == "fulfillment_method"

    draft = draft.model_copy(update={"fulfillment_method": "delivery"})
    assert draft.missing_slots()[:2] == ["delivery_zone", "delivery_address"]

    draft = draft.model_copy(
        update={"delivery_zone": "عبدون", "zone_id": "ABDOUN", "delivery_fee_jod": 2.5}
    )
    assert draft.missing_slots()[0] == "delivery_address"

    draft = draft.model_copy(update={"delivery_address": "شارع 10 عمارة 5"})
    assert draft.missing_slots()[0] == "customer_name"

    draft = draft.model_copy(update={"customer_name": "ليلى"})
    assert draft.missing_slots() == ["cake_inscription"]

    draft = draft.model_copy(update={"cake_inscription": CAKE_INSCRIPTION_NONE})
    assert draft.missing_slots() == []
    d_confirm = evaluate_slot_gate(draft=draft, supported_zones=zones, lang="ar")
    assert d_confirm.action == "NEEDS_CUSTOMER_CONFIRMATION"


def test_slot_gate_raises_if_filled_slot_targeted_and_rephrases_on_repeat() -> None:
    zones = _load_zones()
    draft = OrderDraft(
        items=[
            OrderDraftItem(
                sku="CAKE-CHOC-20",
                name_ar="كيكة شوكولاتة بلجيكية",
                name_en="Belgian Chocolate Cake",
                quantity=1.0,
                quantity_explicit=True,
                is_custom_cake=True,
            )
        ],
        quantity_explicit=True,
        customer_name="سارة",
    )
    with pytest.raises(ValueError, match="already-filled slot 'customer_name'"):
        assert_slot_not_filled(draft, "customer_name")

    with pytest.raises(ValueError, match="already-filled slot 'customer_name'"):
        evaluate_slot_gate(
            draft=draft,
            supported_zones=zones,
            lang="ar",
            forced_target_slot="customer_name",
        )

    for lang in ("ar", "en"):
        first_q = render_slot_question("requested_datetime", lang=lang, ask_count=0, draft=draft)
        repeat_q = render_slot_question("requested_datetime", lang=lang, ask_count=1, draft=draft)
        assert first_q != repeat_q
        u_first = render_unsupported_zone_message("مادبا", zones, lang=lang, ask_count=0)
        u_repeat = render_unsupported_zone_message("مادبا", zones, lang=lang, ask_count=1)
        assert u_first != u_repeat


def test_pure_confirmation_matcher_distinguishes_edits() -> None:
    assert is_pure_customer_confirmation("تأكيد", has_extracted_edits=False) is True
    assert is_pure_customer_confirmation("تمام يا عمري", has_extracted_edits=False) is False
    assert is_pure_customer_confirmation("أه تمام", has_extracted_edits=False) is True
    assert is_pure_customer_confirmation("confirm", has_extracted_edits=False) is True
    assert is_pure_customer_confirmation("looks good", has_extracted_edits=False) is True
    assert is_pure_customer_confirmation("تمام بس غير الكمية لـ 3", has_extracted_edits=False) is False
    assert is_pure_customer_confirmation("yes but change to pickup", has_extracted_edits=False) is False
    assert is_pure_customer_confirmation("تأكيد", has_extracted_edits=True) is False


# ---------------------------------------------------------------------------
# 2. Name memory regression (Arabic + English + explicit correction + zone alias collision)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_name_memory_regression_arabic_and_english(tmp_path: Path) -> None:
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        # Arabic: name supplied in Turn 1 must never be re-asked and supports explicit correction
        t1 = await engine.process_message(
            thread_id="name-ar-1",
            customer_phone="0790000201",
            customer_name="عميل",
            text="اسمي ريم، بدي 1 كيكة شوكولاتة بدون كتابة",
        )
        assert t1["order_draft"]["customer_name"] == "ريم"
        assert t1["order_draft"]["awaiting_slot"] == "requested_datetime"

        t2 = await engine.process_message(
            thread_id="name-ar-1",
            customer_phone="0790000201",
            customer_name="عميل",
            text="بكرا 5 العصر",
        )
        assert t2["order_draft"]["customer_name"] == "ريم"
        assert t2["order_draft"]["awaiting_slot"] == "fulfillment_method"

        t3 = await engine.process_message(
            thread_id="name-ar-1",
            customer_phone="0790000201",
            customer_name="عميل",
            text="اسمي سارة مش ريم، توصيل لخلدا شارع وصفي التل بناء 4",
        )
        assert t3["interrupted"] is False
        assert t3["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert t3["order_draft"]["customer_name"] == "سارة"
        assert "سارة" in t3["customer_reply"]

        # Turn supplying personal name "طارق" must NOT overwrite already-filled delivery zone خلدا
        t_name_collision = await engine.process_message(
            thread_id="name-tariq-1",
            customer_phone="0790000202",
            customer_name="عميل",
            text="بدي 2 كيلو كنافة خشنة بكرا 5 العصر توصيل خلدا شارع المدينة عمارة 9",
        )
        assert t_name_collision["order_draft"]["delivery_zone"] == "خلدا"
        assert t_name_collision["order_draft"]["awaiting_slot"] == "customer_name"

        t_tariq = await engine.process_message(
            thread_id="name-tariq-1",
            customer_phone="0790000202",
            customer_name="عميل",
            text="اسمي طارق",
        )
        assert t_tariq["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert t_tariq["order_draft"]["customer_name"] == "طارق"
        assert t_tariq["order_draft"]["delivery_zone"] == "خلدا"
        assert t_tariq["pricing"]["delivery_fee_jod"] == 3.5

        # English: name in Turn 1 persists and is never re-asked
        e1 = await engine.process_message(
            thread_id="name-en-1",
            customer_phone="0790000203",
            customer_name="Guest",
            text="My name is Nadia, I want 1 Belgian Chocolate Cake no writing",
        )
        assert e1["order_draft"]["customer_name"] == "Nadia"
        assert e1["order_draft"]["awaiting_slot"] == "requested_datetime"

        e2 = await engine.process_message(
            thread_id="name-en-1",
            customer_phone="0790000203",
            customer_name="Guest",
            text="tomorrow 5pm, delivery to Abdoun, Street 12 building 4",
        )
        assert e2["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert e2["order_draft"]["customer_name"] == "Nadia"
        assert "Nadia" in e2["customer_reply"]
    finally:
        await engine.shutdown()


# ---------------------------------------------------------------------------
# 3. Location loop regression (Arabic + English)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_location_never_reasked_once_zone_and_address_given(tmp_path: Path) -> None:
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        # Arabic: zone first -> asks only address -> never asks zone again
        a1 = await engine.process_message(
            thread_id="loc-ar-1",
            customer_phone="0790000204",
            customer_name="عميل",
            text="بدي 1 كيكة شوكولاتة بكرا 5 العصر توصيل على عبدون",
        )
        assert a1["order_draft"]["delivery_zone"] == "عبدون"
        assert a1["order_draft"]["zone_id"] == "ABDOUN"
        assert a1["order_draft"]["awaiting_slot"] == "delivery_address"

        a2 = await engine.process_message(
            thread_id="loc-ar-1",
            customer_phone="0790000204",
            customer_name="عميل",
            text="عبدون، خلف السيفوي عمارة 5",
        )
        assert a2["order_draft"]["delivery_zone"] == "عبدون"
        assert a2["order_draft"]["delivery_address"] is not None
        assert a2["order_draft"]["awaiting_slot"] == "customer_name"

        a3 = await engine.process_message(
            thread_id="loc-ar-1",
            customer_phone="0790000204",
            customer_name="عميل",
            text="اسمي ليلى",
        )
        assert a3["order_draft"]["awaiting_slot"] == "cake_inscription"

        # English: zone + address provided cleanly without re-prompting location
        e1 = await engine.process_message(
            thread_id="loc-en-1",
            customer_phone="0790000205",
            customer_name="Guest",
            text="I want 1 Belgian Chocolate Cake tomorrow 5pm delivery to Abdoun",
        )
        assert e1["order_draft"]["delivery_zone"] == "عبدون"
        assert e1["order_draft"]["awaiting_slot"] == "delivery_address"

        e2 = await engine.process_message(
            thread_id="loc-en-1",
            customer_phone="0790000205",
            customer_name="Guest",
            text="Abdoun, Street 12 building 4",
        )
        assert e2["order_draft"]["delivery_address"] is not None
        assert "Street 12 building 4" in e2["order_draft"]["delivery_address"]
        assert e2["order_draft"]["awaiting_slot"] == "customer_name"
    finally:
        await engine.shutdown()


# ---------------------------------------------------------------------------
# 4. Unsupported zone gate (Arabic + English, available:false & unlisted)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unsupported_zone_gate_dynamic_areas_and_slot_preservation(tmp_path: Path) -> None:
    zones = _load_zones()
    supported_ar = format_supported_areas(zones, "ar")
    supported_en = format_supported_areas(zones, "en")

    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        # Arabic: catalog unavailable zone (إربد) and unlisted zone (مادبا)
        u1 = await engine.process_message(
            thread_id="zone-ar-1",
            customer_phone="0790000206",
            customer_name="عميل",
            text="بدي 1 كيكة شوكولاتة بكرا 5 العصر اسمي ليلى بدون كتابة توصيل لإربد",
        )
        assert u1["order_draft"]["delivery_zone"] is None
        assert u1["order_draft"]["rejected_zone_query"] == "إربد"
        assert u1["order_draft"]["awaiting_slot"] == "delivery_zone"
        assert u1["order_draft"]["customer_name"] == "ليلى"
        assert u1["order_draft"]["cake_inscription"] == CAKE_INSCRIPTION_NONE
        assert u1["order_draft"]["items"][0]["sku"] == "CAKE-CHOC-20"
        for area in supported_ar:
            assert area in u1["customer_reply"]

        u2 = await engine.process_message(
            thread_id="zone-ar-1",
            customer_phone="0790000206",
            customer_name="عميل",
            text="طيب مادبا",
        )
        assert u2["order_draft"]["delivery_zone"] is None
        assert "مادبا" in (u2["order_draft"]["rejected_zone_query"] or "")
        assert u2["order_draft"]["awaiting_slot"] == "delivery_zone"

        ok = await engine.process_message(
            thread_id="zone-ar-1",
            customer_phone="0790000206",
            customer_name="عميل",
            text="خلدا شارع 9 عمارة 2",
        )
        assert ok["order_draft"]["delivery_zone"] == "خلدا"
        assert ok["order_draft"]["rejected_zone_query"] is None
        assert ok["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert ok["pricing"]["delivery_fee_jod"] == 3.5

        # English: unavailable (Aqaba) and unlisted (Madaba)
        eu1 = await engine.process_message(
            thread_id="zone-en-1",
            customer_phone="0790000207",
            customer_name="Guest",
            text="I want 1 Belgian Chocolate Cake tomorrow 5pm my name is Omar no writing delivery to Aqaba",
        )
        assert eu1["order_draft"]["delivery_zone"] is None
        assert eu1["order_draft"]["rejected_zone_query"] == "Aqaba"
        assert eu1["order_draft"]["awaiting_slot"] == "delivery_zone"
        assert eu1["order_draft"]["customer_name"] == "Omar"
        for area in supported_en:
            assert area in eu1["customer_reply"]

        eu2 = await engine.process_message(
            thread_id="zone-en-1",
            customer_phone="0790000207",
            customer_name="Guest",
            text="Madaba",
        )
        assert eu2["order_draft"]["delivery_zone"] is None
        assert eu2["order_draft"]["awaiting_slot"] == "delivery_zone"

        e_ok = await engine.process_message(
            thread_id="zone-en-1",
            customer_phone="0790000207",
            customer_name="Guest",
            text="Khalda Street 4 building 8",
        )
        assert e_ok["order_draft"]["delivery_zone"] == "خلدا"
        assert e_ok["order_draft"]["rejected_zone_query"] is None
        assert e_ok["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
    finally:
        await engine.shutdown()


# ---------------------------------------------------------------------------
# 5. Delivery <-> Pickup flips (Arabic + English + state reducer)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_delivery_pickup_flips_clear_location_and_reroute(tmp_path: Path) -> None:
    merged = merge_order_draft(
        {
            "fulfillment_method": "delivery",
            "delivery_zone": "عبدون",
            "zone_id": "ABDOUN",
            "delivery_zone_id": "ABDOUN",
            "delivery_address": "شارع 10",
            "delivery_fee_jod": 2.5,
            "rejected_zone_query": "مادبا",
            "customer_confirmed": True,
            "summary_hash": "abc123",
        },
        {"fulfillment_method": "pickup"},
    )
    assert merged is not None
    assert merged["fulfillment_method"] == "pickup"
    assert merged["delivery_zone"] is None
    assert merged["zone_id"] is None
    assert merged["delivery_zone_id"] is None
    assert merged["delivery_address"] is None
    assert merged["delivery_fee_jod"] == 0.0
    assert merged["rejected_zone_query"] is None
    assert merged["customer_confirmed"] is False
    assert merged["summary_hash"] is None

    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        # Arabic flip from unsupported zone + address gap directly to pickup
        f1 = await engine.process_message(
            thread_id="flip-ar-1",
            customer_phone="0790000208",
            customer_name="عميل",
            text="بدي 1 كيكة شوكولاتة بكرا 5 العصر اسمي دينا بدون كتابة توصيل لعبدون",
        )
        assert f1["order_draft"]["awaiting_slot"] == "delivery_address"

        f2 = await engine.process_message(
            thread_id="flip-ar-1",
            customer_phone="0790000208",
            customer_name="عميل",
            text="لا خليها استلام من المطبخ",
        )
        assert f2["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert f2["order_draft"]["fulfillment_method"] == "pickup"
        assert f2["order_draft"]["delivery_zone"] is None
        assert f2["order_draft"]["delivery_address"] is None
        assert f2["order_draft"]["delivery_fee_jod"] == 0.0
        assert f2["pricing"]["delivery_fee_jod"] == 0.0
        assert f2["pricing"]["total_jod"] == 32.0

        # English pickup -> delivery flip re-prompts delivery_zone
        e1 = await engine.process_message(
            thread_id="flip-en-1",
            customer_phone="0790000209",
            customer_name="Guest",
            text="I want 1 Belgian Chocolate Cake tomorrow 5pm pickup my name is Lina no writing",
        )
        assert e1["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert e1["order_draft"]["fulfillment_method"] == "pickup"

        e2 = await engine.process_message(
            thread_id="flip-en-1",
            customer_phone="0790000209",
            customer_name="Guest",
            text="actually delivery",
        )
        assert e2["execution_path"] == "ORDER_SLOT_FILL"
        assert e2["order_draft"]["fulfillment_method"] == "delivery"
        assert e2["order_draft"]["awaiting_slot"] == "delivery_zone"
    finally:
        await engine.shutdown()


# ---------------------------------------------------------------------------
# 6. Cake inscription rules (NONE sentinel vs non-cake skip)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cake_inscription_none_sentinel_and_non_cake_skip(tmp_path: Path) -> None:
    non_cake_draft = OrderDraft(
        items=[
            OrderDraftItem(
                sku="KUNAFA-KHISHNA-TRAY",
                name_ar="صينية كنافة خشنة",
                name_en="Coarse Kunafa Tray",
                quantity=2.0,
                quantity_explicit=True,
                is_custom_cake=False,
            )
        ],
        quantity_explicit=True,
        requested_date_raw="بكرا",
        requested_time_raw="17:00",
        fulfillment_method="pickup",
        customer_name="عمر",
    )
    assert non_cake_draft.requires_cake_inscription() is False
    assert "cake_inscription" not in non_cake_draft.missing_slots()
    echo_non_cake = render_customer_echo_summary(
        non_cake_draft,
        [],
        PricingBreakdown(
            subtotal_jod=30.0,
            delivery_fee_jod=0.0,
            total_jod=30.0,
            deposit_required_jod=0.0,
            deposit_reason="No deposit required",
            remaining_on_delivery_jod=30.0,
        ),
        lang="en",
    )
    assert "Cake writing" not in echo_non_cake

    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        # Arabic short "لا" when awaiting_slot == cake_inscription -> "NONE"
        c1 = await engine.process_message(
            thread_id="insc-ar-1",
            customer_phone="0790000210",
            customer_name="عميل",
            text="بدي 1 كيكة شوكولاتة بكرا 5 العصر استلام من المطبخ اسمي شهد",
        )
        assert c1["order_draft"]["awaiting_slot"] == "cake_inscription"

        c2 = await engine.process_message(
            thread_id="insc-ar-1",
            customer_phone="0790000210",
            customer_name="عميل",
            text="لا",
        )
        assert c2["order_draft"]["cake_inscription"] == CAKE_INSCRIPTION_NONE
        assert c2["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert "بدون كتابة" in c2["customer_reply"]

        # Non-cake kunafa never prompts for cake_inscription
        k1 = await engine.process_message(
            thread_id="insc-kunafa-1",
            customer_phone="0790000211",
            customer_name="عميل",
            text="بدي 2 كيلو كنافة خشنة بكرا 5 العصر استلام من المطبخ اسمي رامي",
        )
        assert k1["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert "الكتابة على الكيكة" not in k1["customer_reply"]
        assert k1["order_draft"]["cake_inscription"] is None

        # English cake with "no writing"
        e1 = await engine.process_message(
            thread_id="insc-en-1",
            customer_phone="0790000212",
            customer_name="Guest",
            text="I want 1 Belgian Chocolate Cake tomorrow 5pm pickup my name is Sara",
        )
        assert e1["order_draft"]["awaiting_slot"] == "cake_inscription"

        e2 = await engine.process_message(
            thread_id="insc-en-1",
            customer_phone="0790000212",
            customer_name="Guest",
            text="no writing",
        )
        assert e2["order_draft"]["cake_inscription"] == CAKE_INSCRIPTION_NONE
        assert e2["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert "No writing" in e2["customer_reply"]
    finally:
        await engine.shutdown()


# ---------------------------------------------------------------------------
# 7. Echo summary lifecycle + post-echo edit + AsyncSqliteSaver replay + FAST_INQUIRY digression
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_echo_summary_lifecycle_edit_and_async_sqlite_replay(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    engine = MicroCraftWorkflowEngine(cfg)
    await engine.startup()
    try:
        # Turn 1: Complete Arabic order -> stops at Echo Summary BEFORE Owner HITL
        echo1 = await engine.process_message(
            thread_id="echo-life-ar",
            customer_phone="0790000213",
            customer_name="عميل",
            text="بدي 1 كيكة شوكولاتة بكرا 5 العصر توصيل لعبدون شارع 10 عمارة 5 اسمي أم لين بدون كتابة",
        )
        assert echo1["interrupted"] is False
        assert echo1["approval_card"] is None
        assert echo1["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert echo1["order_draft"]["customer_confirmed"] is False
        assert echo1["pricing"]["total_jod"] == 35.5
        assert "35.50" in echo1["customer_reply"]
        first_hash = echo1["order_draft"]["summary_hash"]
        assert first_hash is not None

        # Turn 2: Edit after summary invalidates customer_confirmed and re-echoes updated total
        echo2 = await engine.process_message(
            thread_id="echo-life-ar",
            customer_phone="0790000213",
            customer_name="عميل",
            text="تمام بس غير الكمية لـ 2",
        )
        assert echo2["interrupted"] is False
        assert echo2["approval_card"] is None
        assert echo2["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert echo2["order_draft"]["customer_confirmed"] is False
        assert echo2["pricing"]["total_jod"] == 67.5
        assert echo2["order_draft"]["summary_hash"] != first_hash

        # Turn 3: Pure confirmation dispatches Owner HITL
        hitl = await engine.process_message(
            thread_id="echo-life-ar",
            customer_phone="0790000213",
            customer_name="عميل",
            text="تأكيد",
        )
        assert hitl["interrupted"] is True
        assert hitl["approval_card"] is not None
        assert hitl["pricing"]["total_jod"] == 67.5
    finally:
        await engine.shutdown()

    # English crash/resume replay with AsyncSqliteSaver & same run_id emits NO duplicate summary
    replay_tid = "echo-replay-en"
    replay_run_id = "run-replay-echo-001"
    eng_a = MicroCraftWorkflowEngine(cfg)
    await eng_a.startup()
    try:
        r1 = await eng_a.process_message(
            thread_id=replay_tid,
            customer_phone="0790000214",
            customer_name="Guest",
            run_id=replay_run_id,
            text="I want 1 Belgian Chocolate Cake tomorrow 5pm pickup my name is Sarah no writing",
        )
        assert r1["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert "32.00" in r1["customer_reply"]
        sent_before = [
            rec
            for rec in eng_a.nodes.ledger.get_thread_records(replay_tid)
            if rec.event_type == "customer_echo_summary_sent"
        ]
        assert len(sent_before) == 1
    finally:
        await eng_a.shutdown()

    eng_b = MicroCraftWorkflowEngine(cfg)
    await eng_b.startup()
    try:
        r2 = await eng_b.process_message(
            thread_id=replay_tid,
            customer_phone="0790000214",
            customer_name="Guest",
            run_id=replay_run_id,
            text="I want 1 Belgian Chocolate Cake tomorrow 5pm pickup my name is Sarah no writing",
        )
        sent_after = [
            rec
            for rec in eng_b.nodes.ledger.get_thread_records(replay_tid)
            if rec.event_type == "customer_echo_summary_sent"
        ]
        assert len(sent_after) == 1
        assert r2["customer_reply"] == ""
        assert any(
            ev.get("echo_summary_suppressed_replay") is True for ev in r2["trace_events"]
        )

        # Confirming after recovery cleanly dispatches Owner HITL
        r3 = await eng_b.process_message(
            thread_id=replay_tid,
            customer_phone="0790000214",
            customer_name="Guest",
            text="confirm",
        )
        assert r3["interrupted"] is True
        assert r3["approval_card"] is not None
    finally:
        await eng_b.shutdown()


@pytest.mark.asyncio
async def test_mid_order_fast_inquiry_preserves_draft_and_resumes_slot(tmp_path: Path) -> None:
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        s1 = await engine.process_message(
            thread_id="digress-ar-1",
            customer_phone="0790000215",
            customer_name="عميل",
            text="بدي 1 كيكة شوكولاتة اسمي ليلى بدون كتابة",
        )
        assert s1["order_draft"]["awaiting_slot"] == "requested_datetime"

        inq = await engine.process_message(
            thread_id="digress-ar-1",
            customer_phone="0790000215",
            customer_name="عميل",
            text="قديش التوصيل للزرقاء؟",
        )
        assert inq["execution_path"] == "FAST_INQUIRY"
        assert inq["interrupted"] is False
        assert inq["order_draft"]["items"][0]["sku"] == "CAKE-CHOC-20"
        assert inq["order_draft"]["customer_name"] == "ليلى"
        assert inq["order_draft"]["cake_inscription"] == CAKE_INSCRIPTION_NONE
        assert inq["order_draft"]["awaiting_slot"] == "requested_datetime"

        # Next turn resumes smoothly without re-asking item, name, or inscription
        s2 = await engine.process_message(
            thread_id="digress-ar-1",
            customer_phone="0790000215",
            customer_name="عميل",
            text="بكرا 5 العصر",
        )
        assert s2["order_draft"]["awaiting_slot"] == "fulfillment_method"
        assert s2["order_draft"]["customer_name"] == "ليلى"
    finally:
        await engine.shutdown()


def test_compute_summary_hash_deterministic_ignores_key_order() -> None:
    d1 = OrderDraft(
        items=[
            OrderDraftItem(
                sku="CAKE-CHOC-20",
                name_ar="كيكة شوكولاتة بلجيكية",
                name_en="Belgian Chocolate Cake",
                quantity=1.0,
                quantity_explicit=True,
                is_custom_cake=True,
                allergy_exclusions=["pistachio", "walnut"],
            )
        ],
        quantity_explicit=True,
        requested_datetime="2026-12-31T17:00:00+03:00",
        fulfillment_method="delivery",
        delivery_zone="عبدون",
        zone_id="ABDOUN",
        delivery_address="شارع 10",
        customer_name="ريم",
        cake_inscription=CAKE_INSCRIPTION_NONE,
    )
    d2 = d1.model_copy(
        update={
            "items": [
                d1.items[0].model_copy(update={"allergy_exclusions": ["walnut", "pistachio"]})
            ]
        }
    )
    p = PricingBreakdown(
        subtotal_jod=32.0,
        delivery_fee_jod=3.5,
        total_jod=35.5,
        deposit_required_jod=10.65,
        deposit_reason="30% deposit required",
        remaining_on_delivery_jod=24.85,
    )
    h1 = compute_order_summary_hash(d1, p)
    h2 = compute_order_summary_hash(d2, p)
    assert h1 == h2
    assert len(h1) == 24


@pytest.mark.asyncio
async def test_executor_hydrates_omitted_llm_step_args_for_price_and_bom(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    eng = MicroCraftWorkflowEngine(cfg)
    await eng.startup()
    try:
        plan = AgentPlan(
            plan_id="plan-implicit-1",
            goal="Order cake with omitted downstream args",
            sub_goals=[SubGoal(id="sg-1", kind="order", description="1 cake", phase="ORDER_BUILD")],
            steps=[
                PlanStep(
                    id="1",
                    tool="match_menu",
                    args={
                        "items": [{"raw_name": "كيكة شوكولاتة", "quantity": 1, "quantity_explicit": True}],
                        "query_text": "بدي 1 كيكة شوكولاتة",
                    },
                    why="Match menu item",
                ),
                PlanStep(
                    id="2",
                    tool="lookup_zone_fee",
                    args={"zone_query": "عبدون"},
                    why="Lookup delivery zone",
                ),
                PlanStep(
                    id="3",
                    tool="price_order",
                    args={},
                    why="Calculate deterministic total",
                    depends_on=["1", "2"],
                ),
                PlanStep(
                    id="4",
                    tool="check_bom",
                    args={},
                    why="Verify BOM",
                    depends_on=["3"],
                ),
            ],
            model_used="test_live_llm_sim",
        )
        outputs = await eng.nodes.executor.execute_plan_steps(
            plan=plan,
            thread_id="implicit-args-1",
            run_id="run-implicit-1",
            customer_ref="0790000216",
            is_owner=False,
            watchdog=WatchdogTracker(cfg),
        )
        assert outputs["3"]["total_jod"] == 35.5
        assert "sufficient" in outputs["4"]
    finally:
        await eng.shutdown()


def test_coarena_primary_provider_deepseek_think_stripping_and_extraction(tmp_path: Path) -> None:
    assert strip_think_tags("<think>internal notes</think>\nأهلاً بك!") == "أهلاً بك!"
    captured_requests: list[tuple[str, str, dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(
            (str(request.url), str(request.headers.get("authorization", "")), body)
        )
        if body.get("response_format"):
            content = (
                "<think>تحليل الطلب باللهجة المصرية</think>\n"
                + json.dumps(
                    {
                        "items": [
                            {
                                "raw_name": "كيكة شوكولاتة",
                                "quantity": 1,
                                "quantity_explicit": True,
                                "unit": "cake",
                            }
                        ],
                        "delivery_mode": "delivery",
                        "delivery_zone_raw": "عبدون",
                        "delivery_address_notes": "شارع 10 عمارة 5",
                        "requested_date_raw": "بكرا",
                        "requested_time_raw": "5 العصر",
                        "customer_name": "ليلى",
                        "cake_inscription": "بدون كتابة",
                    },
                    ensure_ascii=False,
                )
            )
        else:
            content = "<think>رد لطيف</think>أهلاً ليلى! كيف بنقدر نساعدك اليوم؟"
        return httpx.Response(
            200,
            json={
                "model": "deepseek-v4-1-flash-1017",
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 42, "completion_tokens": 18},
            },
        )

    cfg = _settings(tmp_path).model_copy(
        update={
            "llm_primary_provider": "coarena",
            "coarena_api_key": "dummy-offline-coarena-test-value",
            "coarena_model": "deepseek-v4-1-flash-1017",
            "coarena_base_url": "https://coarena.ai/api/v1",
        }
    )
    set_coarena_transport(httpx.MockTransport(handler))
    try:
        client = CoarenaLLM(cfg)
        assert client.available is True
        assert client.endpoint == "https://coarena.ai/api/v1/chat/completions"

        matcher = MenuMatcher.from_files(
            PROJECT_ROOT / "data" / "menu_catalog.json",
            PROJECT_ROOT / "data" / "delivery_zones.json",
        )
        extractor = System2Extractor(cfg, matcher)
        res = extractor.extract("عاوز 1 كيكة بالشوكولاتة بكرا 5 العصر اسمي ليلى بدون كتابة توصيل لعبدون شارع 10 عمارة 5")
        assert res.model_used == "coarena:deepseek-v4-1-flash-1017"
        assert res.customer_name == "ليلى"
        assert res.delivery_zone_raw == "عبدون"
        assert res.cake_inscription == CAKE_INSCRIPTION_NONE

        responder = System2Responder(cfg)
        reply = responder._generate_reply(
            purpose="greet customer",
            raw_customer_text="مرحبا",
            verified_facts={"bakery": "Al-Jadoor", "reply_language": "ar"},
            fallback_reply="fallback",
            allow_welcome=True,
        )
        assert "<think>" not in reply
        assert "أهلاً ليلى" in reply
        assert len(captured_requests) >= 2
        assert captured_requests[0][0] == "https://coarena.ai/api/v1/chat/completions"
        assert captured_requests[0][1] == "Bearer dummy-offline-coarena-test-value"
        assert captured_requests[0][2]["model"] == "deepseek-v4-1-flash-1017"
    finally:
        set_coarena_transport(None)


def test_coarena_failover_to_deterministic_on_rate_limit(tmp_path: Path) -> None:
    def fail_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "rate limited"}})

    cfg = _settings(tmp_path).model_copy(
        update={
            "llm_primary_provider": "coarena",
            "coarena_api_key": "dummy-offline-coarena-test-value",
            "coarena_model": "deepseek-v4-1-flash-1017",
            "cloudflare_account_id": "",
            "cloudflare_api_token": "",
            "gemini_api_key": "",
        }
    )
    set_coarena_transport(httpx.MockTransport(fail_handler))
    set_cloudflare_transport(None)
    try:
        matcher = MenuMatcher.from_files(
            PROJECT_ROOT / "data" / "menu_catalog.json",
            PROJECT_ROOT / "data" / "delivery_zones.json",
        )
        extractor = System2Extractor(cfg, matcher)
        res = extractor.extract("بدي 1 كيكة بالشوكولاتة بكرا 5 العصر استلام من المطبخ اسمي سارة بدون كتابة")
        assert res.model_used == "deterministic_fallback"
        assert res.items and res.items[0].quantity == 1.0
        assert res.customer_name == "سارة"
        assert any(err.get("error_type") == "rate_limited" for err in extractor.last_llm_errors)
    finally:
        set_coarena_transport(None)
        set_cloudflare_transport(None)
