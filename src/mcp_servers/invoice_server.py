"""FastMCP Server 3: Real Arabic RTL PDF Invoice Generator (ReportLab + arabic-reshaper + python-bidi)."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any

import arabic_reshaper
from bidi.algorithm import get_display
from fastmcp import FastMCP
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from contracts.mcp_contracts import GenerateInvoiceRequest, GenerateInvoiceResponse
from src.config import Settings, get_active_settings

FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/tahoma.ttf"),
    Path("C:/Windows/Fonts/ARIALUNI.TTF"),
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf"),
    Path("/usr/share/fonts/truetype/amiri/Amiri-Regular.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"),
]

_REGISTERED_FONT_NAME: str | None = None
_FONT_LOCK = threading.Lock()


def shape_ar(text: str) -> str:
    """Reshape and apply BiDi visual ordering for Arabic RTL rendering in ReportLab."""
    if not text:
        return ""
    reshaped = arabic_reshaper.reshape(text)
    return str(get_display(reshaped))


def ensure_arabic_font() -> str:
    """Register an Arabic-capable TTF font once and return its ReportLab font name."""
    global _REGISTERED_FONT_NAME
    if _REGISTERED_FONT_NAME is not None:
        return _REGISTERED_FONT_NAME

    with _FONT_LOCK:
        if _REGISTERED_FONT_NAME is not None:
            return _REGISTERED_FONT_NAME
        for candidate in FONT_CANDIDATES:
            if candidate.exists():
                font_name = "MicroCraftArabic"
                pdfmetrics.registerFont(TTFont(font_name, str(candidate)))
                _REGISTERED_FONT_NAME = font_name
                return font_name

        # Fallback built-in font if running on an unexpected minimal image
        _REGISTERED_FONT_NAME = "Helvetica"
        return _REGISTERED_FONT_NAME


class InvoiceBackend:
    """Generates real downloadable Arabic RTL PDF invoices for confirmed bakery orders."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.output_dir = settings.invoice_dir_path
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_arabic_pdf(self, req: GenerateInvoiceRequest) -> GenerateInvoiceResponse:
        """Render a crisp Arabic RTL PDF invoice and return file metadata & SHA-256."""
        font_name = ensure_arabic_font()
        safe_order_id = "".join(c for c in req.order_id if c.isalnum() or c in "-_")
        pdf_path = self.output_dir / f"{safe_order_id}.pdf"

        c = canvas.Canvas(str(pdf_path), pagesize=A4)
        width, height = A4
        margin_x = 45.0
        right_x = width - margin_x

        # Top header banner
        c.setFillColor(colors.HexColor("#5B2C16"))
        c.rect(0, height - 95, width, 95, fill=1, stroke=0)

        c.setFillColor(colors.white)
        c.setFont(font_name, 18)
        c.drawRightString(right_x, height - 42, shape_ar(req.bakery_name_ar))
        c.setFont(font_name, 11)
        c.drawRightString(right_x, height - 65, shape_ar("فاتورة طلبية معتمدة - من الفويس إلى الطلبية"))
        c.drawString(margin_x, height - 42, req.bakery_name_en)
        c.drawString(margin_x, height - 65, f"Invoice #{req.order_id}")

        # Customer & Order metadata box
        y = height - 125
        c.setFillColor(colors.HexColor("#FAF6F0"))
        c.setStrokeColor(colors.HexColor("#D8C3A5"))
        c.roundRect(margin_x, y - 82, width - 2 * margin_x, 86, 6, fill=1, stroke=1)

        c.setFillColor(colors.HexColor("#2C1E16"))
        c.setFont(font_name, 11)
        c.drawRightString(right_x - 12, y - 16, shape_ar(f"اسم العميل: {req.customer_name}"))
        c.drawRightString(right_x - 12, y - 36, shape_ar(f"رقم الهاتف: {req.customer_phone}"))
        mode_ar = "توصيل" if req.delivery_mode == "delivery" else "استلام من المطبخ"
        zone_str = req.delivery_zone or ("طبربور" if req.delivery_mode == "pickup" else "-")
        c.drawRightString(right_x - 12, y - 56, shape_ar(f"طريقة التسليم: {mode_ar} ({zone_str})"))
        slot_display = req.scheduled_slot_start
        if "T" in slot_display:
            date_part, time_part = slot_display.split("T", 1)
            slot_display = f"{date_part.replace('-', '/')} {time_part[:5]}"
        c.drawRightString(right_x - 12, y - 74, shape_ar(f"الموعد المعتمد: {slot_display}"))

        y -= 108

        # Allergy alert banner if present
        if req.allergy_notes:
            c.setFillColor(colors.HexColor("#FDECEA"))
            c.setStrokeColor(colors.HexColor("#C62828"))
            c.roundRect(margin_x, y - 28, width - 2 * margin_x, 30, 4, fill=1, stroke=1)
            c.setFillColor(colors.HexColor("#B71C1C"))
            c.setFont(font_name, 10)
            c.drawRightString(
                right_x - 10,
                y - 18,
                shape_ar(f"تنبيه حساسية ومكونات معتمد: {req.allergy_notes}"),
            )
            y -= 44

        # Table header
        c.setFillColor(colors.HexColor("#8D4925"))
        c.rect(margin_x, y - 24, width - 2 * margin_x, 24, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.setFont(font_name, 10)
        c.drawRightString(right_x - 10, y - 16, shape_ar("الصنف"))
        c.drawRightString(margin_x + 210, y - 16, shape_ar("الكمية"))
        c.drawRightString(margin_x + 140, y - 16, shape_ar("سعر الوحدة"))
        c.drawRightString(margin_x + 65, y - 16, shape_ar("الإجمالي (د.أ)"))
        y -= 32

        # Order lines
        c.setFillColor(colors.HexColor("#1E1E1E"))
        c.setFont(font_name, 10)
        for line in req.lines:
            c.drawRightString(right_x - 10, y - 12, shape_ar(line.name_ar[:45]))
            c.drawRightString(margin_x + 210, y - 12, f"{line.quantity:g}")
            c.drawRightString(margin_x + 140, y - 12, f"{line.unit_price_jod:.2f}")
            c.drawRightString(margin_x + 65, y - 12, f"{line.line_total_jod:.2f}")
            y -= 20
            if line.custom_inscription:
                c.setFillColor(colors.HexColor("#5B2C16"))
                c.setFont(font_name, 9)
                c.drawRightString(
                    right_x - 24,
                    y - 10,
                    shape_ar(f"الكتابة على الكيكة: {line.custom_inscription}"),
                )
                c.setFillColor(colors.HexColor("#1E1E1E"))
                c.setFont(font_name, 10)
                y -= 18
            c.setStrokeColor(colors.HexColor("#E5DCD0"))
            c.line(margin_x, y, right_x, y)
            y -= 8

        # Pricing summary box
        y -= 16
        c.setFillColor(colors.HexColor("#FAF6F0"))
        c.setStrokeColor(colors.HexColor("#D8C3A5"))
        c.roundRect(margin_x, y - 108, 250, 112, 6, fill=1, stroke=1)
        c.setFillColor(colors.HexColor("#2C1E16"))
        c.setFont(font_name, 10)

        p = req.pricing
        c.drawRightString(margin_x + 238, y - 18, shape_ar(f"المجموع الفرعي: {p.subtotal_jod:.2f} دينار"))
        c.drawRightString(margin_x + 238, y - 38, shape_ar(f"رسوم التوصيل: {p.delivery_fee_jod:.2f} دينار"))
        c.setFont(font_name, 11)
        c.drawRightString(margin_x + 238, y - 60, shape_ar(f"الإجمالي النهائي: {p.total_jod:.2f} دينار"))
        c.setFillColor(colors.HexColor("#1B5E20"))
        c.drawRightString(margin_x + 238, y - 80, shape_ar(f"العربون المطلوب: {p.deposit_required_jod:.2f} دينار"))
        c.setFillColor(colors.HexColor("#2C1E16"))
        c.drawRightString(
            margin_x + 238,
            y - 100,
            shape_ar(f"المتبقي عند التسليم: {p.remaining_on_delivery_jod:.2f} دينار"),
        )

        if req.owner_notes:
            c.setFont(font_name, 9.5)
            c.drawRightString(right_x, y - 22, shape_ar(f"ملاحظات المالك: {req.owner_notes[:60]}"))

        # Footer
        c.setFillColor(colors.HexColor("#6D5B4E"))
        c.setFont(font_name, 9)
        c.drawRightString(
            right_x,
            45,
            shape_ar("تم إصدار هذه الفاتورة إلكترونياً بعد موافقة المالك الصريحة عبر MicroCraft."),
        )
        c.drawString(margin_x, 45, "MicroCraft Deterministic Engine + Owner HITL Verified")

        c.showPage()
        c.save()

        pdf_bytes = pdf_path.read_bytes()
        sha256_digest = hashlib.sha256(pdf_bytes).hexdigest()
        return GenerateInvoiceResponse(
            order_id=req.order_id,
            pdf_path=str(pdf_path),
            pdf_url=f"/api/invoices/{safe_order_id}.pdf",
            file_size_bytes=len(pdf_bytes),
            sha256_digest=sha256_digest,
        )


invoice_mcp = FastMCP("microcraft-invoice-mcp")

_BACKEND_CACHE: dict[tuple[Any, ...], InvoiceBackend] = {}
_CACHE_LOCK = threading.Lock()


def _backend() -> InvoiceBackend:
    s = get_active_settings()
    key = (str(s.invoice_output_dir), s.bakery_name_ar, s.bakery_name_en)
    backend = _BACKEND_CACHE.get(key)
    if backend is None:
        with _CACHE_LOCK:
            backend = _BACKEND_CACHE.get(key)
            if backend is None:
                if len(_BACKEND_CACHE) > 32:
                    _BACKEND_CACHE.clear()
                backend = InvoiceBackend(s)
                _BACKEND_CACHE[key] = backend
    return backend


@invoice_mcp.tool
def generate_arabic_pdf_invoice(request: GenerateInvoiceRequest) -> GenerateInvoiceResponse:
    """Generate a real Arabic RTL PDF invoice for an owner-approved order."""
    return _backend().generate_arabic_pdf(request)


if __name__ == "__main__":
    invoice_mcp.run()
