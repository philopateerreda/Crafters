"""Deterministic Arabic RTL HTML card formatting & edit-patch parsing for Telegram HITL."""

from __future__ import annotations

import html
import re
from typing import Any

from contracts.schemas import OwnerApprovalCard, OwnerDecision

TELEGRAM_MAX_CARD_CHARS = 4096


def _build_considered_line(card: OwnerApprovalCard) -> str:
    if card.considered_summary:
        return card.considered_summary
    slot = card.oven_slot
    if slot is None:
        return ""
    chosen = slot.requested_slot_start[11:16] if len(slot.requested_slot_start) >= 16 else slot.requested_slot_start
    parts = [f"المختار: {chosen}"]
    if not slot.available and slot.conflict_reason:
        parts.append(f"تعذر: {slot.conflict_reason}")
    if slot.suggested_slots:
        alt_times = [
            s.get("slot_start", "")[11:16]
            for s in slot.suggested_slots[:2]
            if s.get("slot_start")
        ]
        if alt_times:
            parts.append("بدائل مقترحة: " + "، ".join(alt_times))
    return "؛ ".join(parts)


def _format_evidence_lines(card: OwnerApprovalCard) -> list[str]:
    """Build deterministic item/pricing/slot/BOM lines from EvidenceBundle or engine fields."""
    lines_out: list[str] = []
    if card.lines:
        lines_out.append("<b>الأصناف (من المحرك الحتمي):</b>")
        for line in card.lines:
            item_name = html.escape(line.name_ar)
            qty = f"{line.quantity:g}"
            price = f"{line.line_total_jod:.2f}"
            extra = ""
            if line.custom_inscription:
                extra = f" — كتابة: «{html.escape(line.custom_inscription)}»"
            lines_out.append(f"• {qty} × {item_name}: <b>{price}</b> د.أ{extra}")

    if card.pricing is not None:
        p = card.pricing
        zone_lbl = card.delivery_zone or card.delivery_mode
        addr_lbl = f" — {card.delivery_address}" if card.delivery_address else ""
        lines_out.append(
            f"<b>التوصيل:</b> {p.delivery_fee_jod:.2f} د.أ "
            f"({html.escape(zone_lbl + addr_lbl)})"
        )
        lines_out.append(
            f"<b>الإجمالي:</b> <b>{p.total_jod:.2f} د.أ</b> | "
            f"<b>العربون المطلوب:</b> <b>{p.deposit_required_jod:.2f} د.أ</b> "
            f"| المتبقي: {p.remaining_on_delivery_jod:.2f} د.أ"
        )
        if p.discount_applied_jod > 0:
            lines_out.append(f"<b>خصم معتمد من المالك:</b> {p.discount_applied_jod:.2f} د.أ")

    if card.oven_slot is not None:
        s = card.oven_slot
        slot_txt = html.escape(s.requested_slot_start[:16].replace("T", " "))
        avail_txt = "متاح" if s.available else "تعارض/بحاجة لترتيب"
        lines_out.append(
            f"<b>موعد الفرن:</b> {slot_txt} ({avail_txt}، {s.used_oven_units}+{s.required_oven_units}/{s.max_oven_units} وحدة)"
        )
        if s.conflict_reason:
            lines_out.append(f"⚠️ <b>ملاحظة الموعد:</b> {html.escape(s.conflict_reason)}")

    if card.inventory is not None and card.inventory.shortages:
        short_txt = "، ".join(
            f"{html.escape(sh.name_ar)} (نقص {sh.shortage_qty:g} {html.escape(sh.unit)})"
            for sh in card.inventory.shortages[:5]
        )
        lines_out.append(
            f"📦 <b>نواقص المخزون ({len(card.inventory.shortages)}):</b> {short_txt}"
        )
    elif card.procurement_items:
        proc_txt = "، ".join(
            f"{html.escape(i.name_ar)} ({i.shortage_qty:g} {html.escape(i.unit)})"
            for i in card.procurement_items[:6]
        )
        lines_out.append(f"📦 <b>قائمة المشتريات المقترحة:</b> {proc_txt}")

    if card.missing_info:
        lines_out.append(
            "❓ <b>معلومات ناقصة/غير مؤكدة:</b> "
            + html.escape("، ".join(card.missing_info))
        )

    return lines_out


def render_telegram_approval_card_html(card: OwnerApprovalCard) -> str:
    """Render deterministic Arabic RTL HTML approval card guaranteed <= 4096 chars."""
    header = (
        f"🧁 <b>بطاقة موافقة المالك</b> (v{card.card_version})\n"
        f"<b>النوع:</b> {html.escape(card.card_type)} | "
        f"<b>العميل:</b> {html.escape(card.customer_name)} ({html.escape(card.customer_phone)})"
    )
    footer = f"<b>معرّف الاعتماد:</b> <code>{html.escape(card.approval_id)}</code>"

    banners: list[str] = []
    if card.allergy_banner:
        banners.append(f"🚨 <b>تنبيه حساسية:</b> {html.escape(card.allergy_banner)}")
    if card.security_banner:
        banners.append(f"🛡️ <b>تنبيه أمان:</b> {html.escape(card.security_banner)}")
    if card.existing_order_id:
        banners.append(
            f"📄 <b>طلب حالي:</b> <code>{html.escape(card.existing_order_id)}</code> "
            f"(عربون: {card.existing_deposit_jod:.2f} د.أ)"
        )

    evidence_lines = _format_evidence_lines(card)
    if not evidence_lines and card.summary_ar:
        evidence_lines = [html.escape(card.summary_ar[:800])]

    considered = _build_considered_line(card)
    considered_line = f"🔎 <b>تمت دراسة:</b> {html.escape(considered)}" if considered else ""
    trace_line = (
        f"🤖 <b>ما فعله الوكيل:</b> {html.escape(card.plan_trace_summary)}"
        if card.plan_trace_summary
        else ""
    )

    # Assemble in priority order; trim non-critical sections if total > 4096
    optional_sections = [s for s in [considered_line, trace_line] if s]
    core_sections = [header, *banners, *evidence_lines]

    def _join(core: list[str], opt: list[str]) -> str:
        body = "\n".join([*core, *opt, footer])
        return body

    rendered = _join(core_sections, optional_sections)
    if len(rendered) <= TELEGRAM_MAX_CARD_CHARS:
        return rendered

    # Step 1: drop trace summary, then considered line
    while optional_sections and len(rendered) > TELEGRAM_MAX_CARD_CHARS:
        optional_sections.pop()
        rendered = _join(core_sections, optional_sections)
    if len(rendered) <= TELEGRAM_MAX_CARD_CHARS:
        return rendered

    # Step 2: truncate non-header evidence lines cleanly while keeping approval_id & banners
    must_keep = [header, *banners]
    budget = TELEGRAM_MAX_CARD_CHARS - len("\n".join([*must_keep, footer])) - 30
    trimmed_evidence: list[str] = []
    used = 0
    for line in evidence_lines:
        if used + len(line) + 1 <= max(budget, 120):
            trimmed_evidence.append(line)
            used += len(line) + 1
        else:
            trimmed_evidence.append("• ... (تم اختصار التفاصيل للحفاظ على حد تيليجرام)")
            break
    rendered = "\n".join([*must_keep, *trimmed_evidence, footer])
    return rendered[:TELEGRAM_MAX_CARD_CHARS]


def telegram_card_keyboard(approval_id: str) -> list[list[dict[str, str]]]:
    """Return Telegram inline keyboard ensuring every callback_data <= 64 bytes."""
    buttons = [
        {"text": "✅ اعتماد", "callback_data": f"hitl:{approval_id}:a"},
        {"text": "✏️ تعديل", "callback_data": f"hitl:{approval_id}:e"},
        {"text": "❌ رفض", "callback_data": f"hitl:{approval_id}:r"},
    ]
    for btn in buttons:
        if len(btn["callback_data"].encode("utf-8")) > 64:
            raise ValueError(f"callback_data exceeds 64 bytes: {btn['callback_data']}")
    return [buttons]


def render_finalized_card_html(
    original_card: OwnerApprovalCard,
    status_label: str,
    actor: str,
    note: str | None = None,
) -> str:
    """Render updated card text after decision/supersede/expiry (with buttons removed)."""
    base = render_telegram_approval_card_html(original_card)
    stamp = f"\n\n📌 <b>الحالة النهائية:</b> {html.escape(status_label)} ({html.escape(actor)})"
    if note:
        stamp += f"\n📝 {html.escape(note)}"
    if len(base) + len(stamp) <= TELEGRAM_MAX_CARD_CHARS:
        return base + stamp
    return base[: TELEGRAM_MAX_CARD_CHARS - len(stamp) - 4] + "..." + stamp


def parse_telegram_edit_reply(text: str, card: OwnerApprovalCard) -> OwnerDecision:
    """Parse an owner's ForceReply edit message into a typed OwnerDecision."""
    raw = text.strip()
    total_val: float | None = None
    deposit_val: float | None = None
    slot_val: str | None = None
    delivery_val: str | None = None

    total_m = re.search(r"(?:سعر|إجمالي|اجمالي|total)\s*[:=]?\s*(\d+(?:\.\d+)?)", raw, re.IGNORECASE)
    if total_m:
        total_val = float(total_m.group(1))
    dep_m = re.search(r"(?:عربون|deposit)\s*[:=]?\s*(\d+(?:\.\d+)?)", raw, re.IGNORECASE)
    if dep_m:
        deposit_val = float(dep_m.group(1))
    slot_m = re.search(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2})", raw)
    if slot_m:
        slot_val = slot_m.group(1).replace(" ", "T")
        if "+03:00" not in slot_val and "+02:00" not in slot_val:
            slot_val += "+03:00"
    if any(w in raw for w in ["استلام", "pickup"]):
        delivery_val = "pickup"
    elif any(w in raw for w in ["توصيل", "delivery"]):
        delivery_val = "delivery"

    return OwnerDecision(
        action="edit",
        edited_total_jod=total_val,
        edited_deposit_jod=deposit_val,
        edited_slot_start=slot_val,
        edited_delivery_mode=delivery_val,  # type: ignore[arg-type]
        edited_notes=raw,
        edit_instruction=raw,
        decided_by="owner_telegram",
    )


def summarize_card_diff_payload(payload: dict[str, Any]) -> str:
    """Safe compact ASCII/Arabic trace string for audit logs."""
    return str(payload.get("approval_id", ""))
