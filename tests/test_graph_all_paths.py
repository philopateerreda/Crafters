"""End-to-end LangGraph tests covering all 3 runtime paths and mandatory edge flows."""

from __future__ import annotations

import base64
from pathlib import Path

from contracts.schemas import OwnerDecision
from src.config import PROJECT_ROOT, Settings
from src.graph.workflow import MicroCraftWorkflowEngine


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        sqlite_db_path=str(tmp_path / "microcraft.db"),
        checkpoint_db_path=str(tmp_path / "checkpoints.db"),
        invoice_output_dir=str(tmp_path / "invoices"),
        local_fallback=True,
        system1_backend="rule",
    )


async def test_path1_fast_inquiry_no_hitl(tmp_path: Path) -> None:
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        res = await engine.process_message(
            thread_id="path1-001",
            customer_phone="0790000011",
            customer_name="أحمد",
            text="قديش كيلو المعمول؟ وبتوصلوا على طبربور؟",
        )
        assert res["interrupted"] is False
        assert res["execution_path"] == "FAST_INQUIRY"
        assert res["approval_card"] is None
        assert "10.00" in res["customer_reply"]
        assert "طبربور" in res["customer_reply"]
        steps = [t["step"] for t in res["trace_events"]]
        assert steps == ["ingest_stt", "system1_triage", "fast_inquiry"]
    finally:
        await engine.shutdown()


async def test_path2_canonical_voice_clarification_then_approve(tmp_path: Path) -> None:
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        wav_path = PROJECT_ROOT / "samples" / "canonical_voice_order.wav"
        txt_path = PROJECT_ROOT / "samples" / "canonical_voice_order.txt"
        audio_b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")
        hint = txt_path.read_text(encoding="utf-8").strip()

        # Turn 1: Audio missing delivery mode -> clarification loop
        t1 = await engine.process_message(
            thread_id="path2-voice-001",
            customer_phone="0790000010",
            customer_name="أم لين",
            message_kind="audio",
            audio_filename="canonical_voice_order.wav",
            audio_bytes_b64=audio_b64,
            transcript_hint=hint,
        )
        assert t1["interrupted"] is False
        assert t1["clarification_needed"] is True
        assert "توصيل" in t1["customer_reply"] or "استلام" in t1["customer_reply"]

        # Turn 2: Customer answers delivery zone -> Customer echo confirmation summary
        t2 = await engine.process_message(
            thread_id="path2-voice-001",
            customer_phone="0790000010",
            customer_name="أم لين",
            text="توصيل على عبدون شارع 10 عمارة 5 لو سمحتوا",
        )
        assert t2["interrupted"] is False
        assert t2["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert t2["pricing"]["total_jod"] == 35.5

        # Turn 3: Customer confirms echo summary -> Engine + HITL interrupt
        t2_confirm = await engine.process_message(
            thread_id="path2-voice-001",
            customer_phone="0790000010",
            customer_name="أم لين",
            text="تأكيد",
        )
        assert t2_confirm["interrupted"] is True
        assert t2_confirm["pricing"]["total_jod"] == 35.5
        assert t2_confirm["pricing"]["deposit_required_jod"] == 10.5
        assert t2_confirm["matched_lines"][0]["custom_inscription"] == "عيد ميلاد سعيد يا لين"

        # Turn 3: Owner approves -> writes executed
        t3 = await engine.resume_hitl(
            thread_id="path2-voice-001",
            decision=OwnerDecision(action="approve", decided_by="owner"),
        )
        assert t3["interrupted"] is False
        assert t3["order_record"]["status"] == "confirmed"
        assert t3["calendar_booking"]["order_id"] == t3["approval_card"]["approval_id"]
        pdf_path = Path(t3["invoice_result"]["pdf_path"])
        assert pdf_path.exists() and pdf_path.stat().st_size > 1000
    finally:
        await engine.shutdown()


async def test_path2_hitl_edit_and_reject_branches(tmp_path: Path) -> None:
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        # Edit flow
        echo_edit = await engine.process_message(
            thread_id="path2-edit-001",
            customer_phone="0790000014",
            customer_name="دانا",
            text="بدي كيكة شوكو لعشرين نفر بكرا العصر توصيل عبدون شارع 10 عمارة 5، بدون كتابة",
        )
        assert echo_edit["interrupted"] is False
        res = await engine.process_message(
            thread_id="path2-edit-001",
            customer_phone="0790000014",
            customer_name="دانا",
            text="تأكيد",
        )
        assert res["interrupted"] is True
        res_edit = await engine.resume_hitl(
            thread_id="path2-edit-001",
            decision=OwnerDecision(
                action="edit",
                edited_total_jod=30.0,
                edited_deposit_jod=9.0,
                edited_notes="تم تخفيض رسوم التوصيل يدوياً من المالك",
            ),
        )
        assert res_edit["pricing"]["total_jod"] == 30.0
        assert res_edit["pricing"]["remaining_on_delivery_jod"] == 21.0
        assert res_edit["order_record"]["status"] == "confirmed"

        # Reject flow -> ZERO writes
        echo_rej = await engine.process_message(
            thread_id="path2-reject-001",
            customer_phone="0790000015",
            customer_name="طارق",
            text="بدي صينية كنافة بكرا العصر توصيل طبربور شارع 10 عمارة 5",
        )
        assert echo_rej["interrupted"] is False
        res2 = await engine.process_message(
            thread_id="path2-reject-001",
            customer_phone="0790000015",
            customer_name="طارق",
            text="تأكيد",
        )
        assert res2["interrupted"] is True
        res_rej = await engine.resume_hitl(
            thread_id="path2-reject-001",
            decision=OwnerDecision(action="reject", owner_reason="الفرن ممتلئ بالكامل"),
        )
        assert res_rej["interrupted"] is False
        assert res_rej["order_record"] is None
        assert res_rej["invoice_result"] is None
        assert res_rej["calendar_booking"] is None
        assert "الفرن ممتلئ" in res_rej["customer_reply"]
    finally:
        await engine.shutdown()


async def test_path2_self_correction_and_repeat_allergy(tmp_path: Path) -> None:
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        # Self-correction
        sc_echo = await engine.process_message(
            thread_id="self-corr-001",
            customer_phone="0790000012",
            customer_name="رنا",
            text="بدي 3 صواني كنافة... لا خليهم 2، وزيدلي كيلو معمول بالتمر لبكرا العصر توصيل طبربور شارع 10 عمارة 5",
        )
        assert sc_echo["interrupted"] is False
        assert sc_echo["extraction_result"]["self_correction_resolved"] is True
        sc = await engine.process_message(
            thread_id="self-corr-001",
            customer_phone="0790000012",
            customer_name="رنا",
            text="تأكيد",
        )
        assert sc["interrupted"] is True
        qtys = {line["item_id"]: line["quantity"] for line in sc["matched_lines"]}
        assert qtys["KUNAFA-KHISHNA-TRAY"] == 2.0
        assert qtys["MAMOOL-DATE-KG"] == 1.0

        # Repeat-with-edit triggering allergy banner (seeded customer 0790000001)
        rep_echo = await engine.process_message(
            thread_id="repeat-allergy-001",
            customer_phone="0790000001",
            customer_name="أم عمر",
            text="زي طلبية الأسبوع الماضي بس بدون جوز",
        )
        assert rep_echo["interrupted"] is False
        rep = await engine.process_message(
            thread_id="repeat-allergy-001",
            customer_phone="0790000001",
            customer_name="أم عمر",
            text="تأكيد",
        )
        assert rep["interrupted"] is True
        assert rep["approval_card"]["card_type"] == "allergy_review"
        assert rep["approval_card"]["allergy_banner"] is not None
        assert "جوز" in rep["approval_card"]["allergy_banner"] or "walnut" in rep["approval_card"]["allergy_banner"]
    finally:
        await engine.shutdown()


async def test_path3_owner_ops_and_cancel_escalation(tmp_path: Path) -> None:
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        # Path 3: Owner Ops skips customer extraction
        ops = await engine.process_message(
            thread_id="owner-ops-001",
            customer_phone="0790000999",
            customer_name="المالك",
            text="جهّزلي طلبيات الخميس وقائمة المشتريات",
        )
        assert ops["interrupted"] is True
        assert ops["execution_path"] == "OWNER_OPS"
        steps = [t["step"] for t in ops["trace_events"]]
        assert "system2_extract" not in steps
        assert "owner_ops_aggregate" in steps
        ops_done = await engine.resume_hitl(
            thread_id="owner-ops-001",
            decision=OwnerDecision(action="approve"),
        )
        assert ops_done["order_record"]["status"] == "dispatched"

        # Cancel escalation (seeded confirmed customer 0790000002 with 10.5 JOD deposit)
        canc = await engine.process_message(
            thread_id="cancel-esc-001",
            customer_phone="0790000002",
            customer_name="سارة الحسن",
            text="الله يخليكي لغيلها، صار عنا ظرف",
        )
        assert canc["interrupted"] is True
        assert canc["approval_card"]["card_type"] == "cancel_escalation"
        assert canc["approval_card"]["existing_order_id"] == "ORD-THURS-002"
        assert canc["approval_card"]["existing_deposit_jod"] == 10.5
        # Verify order is NOT cancelled yet before owner approval!
        existing_before = engine.nodes.gateway._sheets_backend.read_customer_last_order("0790000002")
        assert existing_before is not None and existing_before["status"] == "confirmed"

        await engine.resume_hitl(
            thread_id="cancel-esc-001",
            decision=OwnerDecision(action="approve", edited_notes="تمت الموافقة على الإلغاء وإعادة العربون"),
        )
        existing_after = engine.nodes.gateway._sheets_backend.read_customer_last_order("0790000002")
        assert existing_after is not None and existing_after["status"] == "cancelled"
    finally:
        await engine.shutdown()
