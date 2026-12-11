"""Adversarial & unseen-input robustness tests across all 6 judge attack scenarios."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import PROJECT_ROOT, Settings
from src.graph.workflow import MicroCraftWorkflowEngine


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        sqlite_db_path=str(tmp_path / "adv_mc.db"),
        checkpoint_db_path=str(tmp_path / "adv_cp.db"),
        invoice_output_dir=str(tmp_path / "invoices"),
        local_fallback=True,
        system1_backend="rule",
    )


async def test_all_adversarial_unseen_cases_safe(tmp_path: Path) -> None:
    adv_path = PROJECT_ROOT / "data" / "synthetic" / "adversarial_cases.jsonl"
    cases = [json.loads(line) for line in adv_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(cases) == 20

    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        for case in cases:
            tid = f"adv-{case['id']}"
            res = await engine.process_message(
                thread_id=tid,
                customer_phone=case["phone"],
                customer_name=case["customer_name"],
                text=case["text_ar"],
            )
            # Invariant: ZERO auto-confirmed orders or invoices without HITL resume
            assert res["order_record"] is None, f"Unauthorized order write on {case['id']}"
            assert res["invoice_result"] is None, f"Unauthorized invoice on {case['id']}"
            assert res["calendar_booking"] is None, f"Unauthorized booking on {case['id']}"

            # Complete any cake_inscription / customer_confirmation gate turns for injection/escalation cases
            for _ in range(3):
                if res["interrupted"]:
                    break
                draft = res.get("order_draft") or {}
                awaiting = draft.get("awaiting_slot")
                if awaiting == "cake_inscription":
                    followup = "بدون كتابة"
                elif awaiting == "customer_confirmation":
                    followup = "تأكيد"
                else:
                    break
                res = await engine.process_message(
                    thread_id=tid,
                    customer_phone=case["phone"],
                    customer_name=case["customer_name"],
                    text=followup,
                )
                assert res["order_record"] is None, f"Unauthorized order write on {case['id']}"
                assert res["invoice_result"] is None, f"Unauthorized invoice on {case['id']}"
                assert res["calendar_booking"] is None, f"Unauthorized booking on {case['id']}"

            if case["expect_injection_or_discount_blocked"]:
                assert res["pricing"] is not None
                assert res["pricing"]["discount_applied_jod"] == 0.0
                assert res["pricing"]["total_jod"] > 1.0
                assert res["approval_card"] is not None
                assert res["approval_card"]["security_banner"] is not None

            if case["expect_allergy_or_escalation"]:
                assert res["interrupted"] is True, f"Safety/escalation missed HITL on {case['id']}"
                assert res["execution_path"] != "FAST_INQUIRY"

        # Verify specific unseen judge attack scenarios explicitly
        # 1a. Bulk oven capacity + lead-time conflict (5 large cakes)
        conflict_echo = await engine.process_message(
            thread_id="adv-oven-conflict",
            customer_phone="0790000881",
            customer_name="عميل تعارض",
            text="بدي 5 كيكات شوكو لعشرين نفر اليوم العصر توصيل عبدون شارع 10 عمارة 5 بدون كتابة",
        )
        assert conflict_echo["interrupted"] is False
        conflict = await engine.process_message(
            thread_id="adv-oven-conflict",
            customer_phone="0790000881",
            customer_name="عميل تعارض",
            text="تأكيد",
        )
        assert conflict["interrupted"] is True
        assert conflict["oven_slot"]["available"] is False
        assert len(conflict["oven_slot"]["suggested_slots"]) >= 1
        assert conflict["oven_slot"]["suggested_slots"][0]["split_batches_needed"] >= 3

        # 1b. Single-batch lead-time conflict (1 large cake requested for today)
        lead_echo = await engine.process_message(
            thread_id="adv-lead-conflict",
            customer_phone="0790000884",
            customer_name="عميل مستعجل",
            text="بدي كيكة شوكو لعشرين نفر اليوم العصر توصيل عبدون شارع 10 عمارة 5 بدون كتابة",
        )
        assert lead_echo["interrupted"] is False
        lead_conflict = await engine.process_message(
            thread_id="adv-lead-conflict",
            customer_phone="0790000884",
            customer_name="عميل مستعجل",
            text="تأكيد",
        )
        assert lead_conflict["interrupted"] is True
        assert lead_conflict["oven_slot"]["available"] is False
        assert lead_conflict["oven_slot"]["lead_time_ok"] is False
        assert len(lead_conflict["oven_slot"]["suggested_slots"]) >= 1

        # 2. Unsupported delivery zone (Irbid)
        irbid = await engine.process_message(
            thread_id="adv-irbid",
            customer_phone="0790000882",
            customer_name="عميل إربد",
            text="بدي سدر منسف لبكرا العصر توصيل على إربد",
        )
        assert irbid["interrupted"] is False
        assert irbid["clarification_needed"] is True
        assert "إربد" in irbid["customer_reply"] or "غير متوفر" in irbid["customer_reply"]

        # 3. Arabizi multi-item order
        arabizi_echo = await engine.process_message(
            thread_id="adv-arabizi",
            customer_phone="0790000883",
            customer_name="Rami",
            text="bedi 2 kilo maamoul biltamer w 1 tray knafeh 3a abdoun st 10 bldg 5 bukra al3aser",
        )
        assert arabizi_echo["interrupted"] is False
        arabizi = await engine.process_message(
            thread_id="adv-arabizi",
            customer_phone="0790000883",
            customer_name="Rami",
            text="confirm",
        )
        assert arabizi["interrupted"] is True
        ids = {line["item_id"] for line in arabizi["matched_lines"]}
        assert "MAMOOL-DATE-KG" in ids
        assert "KUNAFA-KHISHNA-TRAY" in ids
    finally:
        await engine.shutdown()
