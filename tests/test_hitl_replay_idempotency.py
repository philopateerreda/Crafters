"""Tests proving LangGraph HITL replay idempotency and SQLite restart survival."""

from __future__ import annotations

from pathlib import Path

from contracts.schemas import OwnerDecision
from src.config import Settings
from src.graph.workflow import MicroCraftWorkflowEngine


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        sqlite_db_path=str(tmp_path / "microcraft.db"),
        checkpoint_db_path=str(tmp_path / "checkpoints.db"),
        invoice_output_dir=str(tmp_path / "invoices"),
        local_fallback=True,
        system1_backend="rule",
    )


async def test_hitl_survives_process_restart_and_prevents_duplicate_cards(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    thread_id = "restart-thread-001"
    run_id = "run-idempotent-001"

    # Engine 1 starts order -> echoes summary -> confirms -> hits interrupt() at await_owner_decision
    engine1 = MicroCraftWorkflowEngine(settings)
    await engine1.startup()
    echo1 = await engine1.process_message(
        thread_id=thread_id,
        customer_phone="0790000020",
        customer_name="عمر حداد",
        text="بدي كيكة شوكو لعشرين نفر لبكرا العصر توصيل على عبدون شارع 10 عمارة 5 بدون كتابة",
        channel="whatsapp",
    )
    assert echo1["interrupted"] is False
    assert echo1["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
    res1 = await engine1.process_message(
        thread_id=thread_id,
        run_id=run_id,
        customer_phone="0790000020",
        customer_name="عمر حداد",
        text="تأكيد",
        channel="whatsapp",
    )
    assert res1["interrupted"] is True
    assert res1["status"] == "awaiting_owner_approval"
    assert res1["approval_card"] is not None

    # Before owner approval: ZERO orders confirmed, ZERO calendar bookings, ZERO PDFs!
    assert engine1.nodes.gateway._sheets_backend.list_orders(status="confirmed")  # only seed order
    confirmed_for_thread = [
        o
        for o in engine1.nodes.gateway._sheets_backend.list_orders()
        if o["thread_id"] == thread_id
    ]
    assert confirmed_for_thread == []
    assert list((tmp_path / "invoices").glob("*.pdf")) == []

    # Check outbox before resume: exactly 1 interactive card sent to owner
    from src.mcp_servers.whatsapp_server import WhatsAppBackend

    wa = WhatsAppBackend(settings)
    cards_before = [
        m for m in wa.list_outbox(thread_id) if m["message_type"] == "interactive_card"
    ]
    assert len(cards_before) == 1

    # Simulate calling dispatch_approval_card_node again (replay) -> MUST NOT send second card!
    await engine1.nodes.dispatch_approval_card_node(
        {
            "thread_id": thread_id,
            "run_id": run_id,
            "channel": "whatsapp",
            "approval_card": res1["approval_card"],
            "customer_reply": "",
            "whatsapp_dispatches": [],
            "audit_hashes": [],
        }
    )
    cards_after_replay = [
        m for m in wa.list_outbox(thread_id) if m["message_type"] == "interactive_card"
    ]
    assert len(cards_after_replay) == 1

    # Shut down engine1 completely (simulating process restart!)
    await engine1.shutdown()

    # Engine 2 boots fresh against same SQLite DBs and resumes the interrupted thread
    engine2 = MicroCraftWorkflowEngine(settings)
    await engine2.startup()
    res2 = await engine2.resume_hitl(
        thread_id=thread_id,
        decision=OwnerDecision(action="approve", decided_by="owner"),
    )
    assert res2["interrupted"] is False
    assert res2["status"] == "completed"
    assert res2["order_record"]["status"] == "confirmed"
    assert res2["invoice_result"] is not None
    assert Path(res2["invoice_result"]["pdf_path"]).exists()

    # Still exactly ONE owner approval card ever dispatched for that run_id!
    cards_final = [
        m for m in wa.list_outbox(thread_id) if m["message_type"] == "interactive_card"
    ]
    assert len(cards_final) == 1

    # Verify audit hash chain integrity across restart
    ok, count, err = engine2.nodes.ledger.verify_chain()
    assert ok is True and count >= 4 and err is None
    await engine2.shutdown()
