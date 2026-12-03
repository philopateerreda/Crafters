"""Integration tests for all 4 real FastMCP servers (Sheets, Calendar, Invoice PDF, WhatsApp)."""

from __future__ import annotations

from pathlib import Path

from fastmcp import Client

from contracts.mcp_contracts import (
    BookOvenSlotRequest,
    CalendarSlotCheckRequest,
    DeductInventoryRequest,
    GenerateInvoiceRequest,
    SendWhatsAppCardRequest,
    SendWhatsAppTextRequest,
    UpsertOrderRequest,
)
from contracts.schemas import MatchedOrderLine, PricingBreakdown
from src.config import Settings
from src.mcp_servers.calendar_server import CalendarBackend, calendar_mcp
from src.mcp_servers.invoice_server import InvoiceBackend, invoice_mcp
from src.mcp_servers.sheets_server import SheetsBackend, sheets_mcp
from src.mcp_servers.whatsapp_server import WhatsAppBackend, whatsapp_mcp


async def test_fastmcp_servers_tool_discovery() -> None:
    async with Client(sheets_mcp) as c1:
        names = {t.name for t in await c1.list_tools()}
        assert {"read_menu_catalog", "read_delivery_zones", "upsert_order", "deduct_inventory_bom"} <= names

    async with Client(calendar_mcp) as c2:
        names = {t.name for t in await c2.list_tools()}
        assert {"check_oven_availability", "book_oven_slot", "cancel_oven_slot"} <= names

    async with Client(invoice_mcp) as c3:
        names = {t.name for t in await c3.list_tools()}
        assert "generate_arabic_pdf_invoice" in names

    async with Client(whatsapp_mcp) as c4:
        names = {t.name for t in await c4.list_tools()}
        assert {"send_text_message", "send_interactive_approval_card", "send_document_media"} <= names


def test_backends_end_to_end_and_arabic_pdf_creation(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        sqlite_db_path=str(tmp_path / "mc.db"),
        checkpoint_db_path=str(tmp_path / "cp.db"),
        invoice_output_dir=str(tmp_path / "invoices"),
        local_fallback=True,
    )
    sheets = SheetsBackend(settings)
    calendar = CalendarBackend(settings)
    invoice = InvoiceBackend(settings)
    whatsapp = WhatsAppBackend(settings)

    line = MatchedOrderLine(
        item_id="CAKE-CHOC-20",
        name_ar="كيكة شوكولاتة بلجيكية (20 شخص)",
        name_en="Belgian Chocolate Cake (20 Servings)",
        raw_query="كيكة شوكو",
        match_score=99.0,
        quantity=1.0,
        unit="cake",
        unit_price_jod=32.0,
        line_total_jod=32.0,
        is_custom_cake=True,
        servings=20,
        custom_inscription="عيد ميلاد سعيد يا لين",
    )
    pricing = PricingBreakdown(
        subtotal_jod=32.0,
        delivery_fee_jod=3.5,
        total_jod=35.5,
        deposit_required_jod=10.5,
        deposit_reason="30% deposit",
        remaining_on_delivery_jod=25.0,
    )

    inv_res = invoice.generate_arabic_pdf(
        GenerateInvoiceRequest(
            order_id="ORD-TEST-001",
            bakery_name_ar=settings.bakery_name_ar,
            bakery_name_en=settings.bakery_name_en,
            customer_name="أم لين",
            customer_phone="0790000010",
            delivery_mode="delivery",
            delivery_zone="عبدون",
            scheduled_slot_start="2026-12-03T16:00:00+02:00",
            lines=[line],
            pricing=pricing,
            allergy_notes="بدون جوز",
        )
    )
    pdf_file = Path(inv_res.pdf_path)
    assert pdf_file.exists()
    assert inv_res.file_size_bytes > 1000
    assert pdf_file.read_bytes()[:4] == b"%PDF"

    up = sheets.upsert_order(
        UpsertOrderRequest(
            order_id="ORD-TEST-001",
            thread_id="th-1",
            customer_phone="0790000010",
            customer_name="أم لين",
            status="confirmed",
            delivery_mode="delivery",
            delivery_zone="عبدون",
            scheduled_slot_start="2026-12-03T16:00:00+02:00",
            scheduled_slot_end="2026-12-03T18:00:00+02:00",
            lines=[line],
            pricing=pricing,
            invoice_path=inv_res.pdf_path,
        )
    )
    assert up.status == "confirmed"

    cal_chk = calendar.check_oven_availability(
        CalendarSlotCheckRequest(
            slot_start="2026-12-03T16:00:00+02:00",
            slot_end="2026-12-03T18:00:00+02:00",
            required_oven_units=3,
        )
    )
    assert cal_chk.available is True
    book = calendar.book_oven_slot(
        BookOvenSlotRequest(
            order_id="ORD-TEST-001",
            customer_name="أم لين",
            slot_start="2026-12-03T16:00:00+02:00",
            slot_end="2026-12-03T18:00:00+02:00",
            required_oven_units=3,
            summary="ORD-TEST-001 Cake",
        )
    )
    assert book.order_id == "ORD-TEST-001"

    wa_card = whatsapp.send_interactive_approval_card(
        SendWhatsAppCardRequest(
            to_phone="0790000999",
            approval_id="APP-1",
            run_id="run-1",
            thread_id="th-1",
            header_text="طلب جديد",
            body_text="تفاصيل الطلب",
        )
    )
    wa_txt = whatsapp.send_text_message(
        SendWhatsAppTextRequest(
            to_phone="0790000010",
            body="تم تأكيد طلبك",
            thread_id="th-1",
        )
    )
    assert wa_card.status in {"sent", "queued_local"}
    assert wa_txt.status in {"sent", "queued_local"}

    # Test inventory deduction
    from src.config import PROJECT_ROOT
    from src.engine.inventory import InventoryEngine

    bom = InventoryEngine.from_file(PROJECT_ROOT / "data" / "recipes_bom.json")
    check = bom.check_bom([line], current_stock=sheets.read_inventory_stock())
    ded = sheets.deduct_inventory_bom(
        DeductInventoryRequest(order_id="ORD-TEST-001", requirements=check.requirements)
    )
    assert ded.deducted_count > 0
