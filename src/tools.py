"""Minimal, flat OpenAI tool definitions and deterministic Python executors."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from src.engine import (
    InventoryBOM,
    MenuCatalog,
    OvenScheduler,
    calculate_pricing,
    detect_allergy_keywords,
    quantize_jod,
)
from src.models import ApprovalCard, DeliveryMode, OrderLine
from src.store import Store


@dataclass
class ToolContext:
    thread_id: str
    channel: str
    customer_ref: str
    is_owner: bool = False
    on_approval_created: Callable[[ApprovalCard], Awaitable[None]] | None = None


CUSTOMER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_menu",
            "description": "Search bakery menu items and JOD prices. Pass an empty query to list the full menu.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Item name/keyword in Arabic or English, or empty for full menu."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_delivery_zone",
            "description": "Check delivery availability and fee (JOD) for an area, or list all supported areas if empty.",
            "parameters": {
                "type": "object",
                "properties": {
                    "zone": {"type": "string", "description": "Area name in Arabic or English (e.g. عبدون, Abdoun), or empty to list all."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "quote_order",
            "description": "Calculate exact JOD total, delivery fee, 30% deposit, ingredient stock, and oven slot availability.",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "item_id": {"type": "string", "description": "Catalog item_id or exact item name."},
                                "quantity": {"type": "number", "description": "Quantity (positive number)."},
                            },
                            "required": ["item_id", "quantity"],
                        },
                    },
                    "delivery_mode": {"type": "string", "enum": ["delivery", "pickup"]},
                    "zone": {"type": "string", "description": "Delivery area name (required when delivery_mode is delivery)."},
                    "date": {"type": "string", "description": "Requested date (e.g. بكرا, tomorrow, 2026-12-15)."},
                    "time": {"type": "string", "description": "Requested time (e.g. العصر, 16:00, 4pm)."},
                },
                "required": ["items", "delivery_mode"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_order_for_approval",
            "description": "Submit a customer-confirmed order for Owner HITL approval and get an approval_id. Reuses the latest quoted items/zone/date/time automatically if omitted.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_name": {"type": "string", "description": "Customer name."},
                    "address": {"type": "string", "description": "Street/building address (required for delivery)."},
                    "inscription": {"type": "string", "description": "Optional writing on custom cake."},
                    "allergy_notes": {"type": "string"},
                    "notes": {"type": "string"},
                    "items": {
                        "type": "array",
                        "description": "Optional if already quoted via quote_order.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "item_id": {"type": "string"},
                                "quantity": {"type": "number"},
                                "inscription": {"type": "string"},
                            },
                            "required": ["item_id", "quantity"],
                        },
                    },
                    "delivery_mode": {"type": "string", "enum": ["delivery", "pickup"]},
                    "zone": {"type": "string"},
                    "date": {"type": "string"},
                    "time": {"type": "string"},
                },
                "required": ["customer_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_owner",
            "description": "Escalate allergy safety questions, cancellations, refunds, or complaints to the bakery owner.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "enum": ["allergy", "cancel_or_refund", "complaint", "other"]},
                    "summary": {"type": "string", "description": "Brief summary of the customer's issue."},
                    "order_id": {"type": "string", "description": "Optional related order ID."},
                },
                "required": ["reason", "summary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Check the customer's latest order status and any pending approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Optional specific order ID."}
                },
            },
        },
    },
]

OWNER_ONLY_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_owner_summary",
        "description": "Get bakery owner operations summary: confirmed orders, oven bookings, pending approvals, and low-stock BOM shortages.",
        "parameters": {"type": "object", "properties": {}},
    },
}


class BakeryTools:
    """Deterministic tool executor enforcing zero LLM arithmetic and zero direct write authority."""

    def __init__(
        self,
        *,
        catalog: MenuCatalog,
        bom: InventoryBOM,
        scheduler: OvenScheduler,
        store: Store,
    ) -> None:
        self.catalog = catalog
        self.bom = bom
        self.scheduler = scheduler
        self.store = store
        self._catalog_by_id = {item.item_id: item for item in catalog.items}

    def schemas(self, *, is_owner: bool = False) -> list[dict[str, Any]]:
        return [*CUSTOMER_TOOLS, OWNER_ONLY_TOOL] if is_owner else list(CUSTOMER_TOOLS)

    def _build_lines(self, raw_items: list[Any]) -> tuple[list[OrderLine], list[str]]:
        lines: list[OrderLine] = []
        unknown: list[str] = []
        for entry in raw_items:
            if not isinstance(entry, dict):
                unknown.append("invalid item object (expected {item_id, quantity})")
                continue
            ref = str(entry.get("item_id") or "").strip()
            try:
                qty = float(entry.get("quantity") or 0)
            except (TypeError, ValueError):
                qty = 0.0
            if not ref or qty <= 0:
                unknown.append(ref or "(invalid item)")
                continue
            item = self.catalog.resolve_item(ref)
            if item is None:
                unknown.append(ref)
                continue
            line_total = float(quantize_jod(item.price_jod * qty))
            insc = str(entry.get("inscription") or "").strip() or None
            lines.append(
                OrderLine(
                    item_id=item.item_id,
                    name_ar=item.name_ar,
                    name_en=item.name_en,
                    quantity=qty,
                    unit=item.unit,
                    unit_price_jod=item.price_jod,
                    line_total_jod=line_total,
                    is_custom_cake=item.is_custom_cake,
                    inscription=insc,
                    contains_allergens=list(item.contains_allergens),
                )
            )
        return lines, unknown

    async def execute(
        self, name: str, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[dict[str, Any], ApprovalCard | None]:
        if name == "get_menu":
            return self._get_menu(args), None
        if name == "check_delivery_zone":
            return self._check_delivery_zone(args), None
        if name == "quote_order":
            return self._quote_order(args, ctx), None
        if name == "submit_order_for_approval":
            return await self._submit_order(args, ctx)
        if name == "escalate_to_owner":
            return await self._escalate(args, ctx)
        if name == "get_order_status":
            return self._get_order_status(args, ctx), None
        if name == "get_owner_summary":
            if not ctx.is_owner:
                return {"ok": False, "error": "Owner permission required."}, None
            return self._get_owner_summary(), None
        return {"ok": False, "error": f"Unknown tool: {name}"}, None

    def _get_menu(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        items = self.catalog.search_menu(query)
        if not items:
            cats = sorted({i.category for i in self.catalog.items})
            return {"found": False, "message": f"No items matched '{query}'.", "categories": cats}
        if not query or len(items) > 10:
            return {
                "found": True,
                "count": len(items),
                "items": [
                    {
                        "item_id": i.item_id,
                        "name_ar": i.name_ar,
                        "category": i.category,
                        "price_jod": i.price_jod,
                        "is_custom_cake": i.is_custom_cake,
                    }
                    for i in items
                ],
            }
        return {
            "found": True,
            "count": len(items),
            "items": [
                {
                    "item_id": i.item_id,
                    "name_ar": i.name_ar,
                    "name_en": i.name_en,
                    "category": i.category,
                    "price_jod": i.price_jod,
                    "unit": i.unit,
                    "is_custom_cake": i.is_custom_cake,
                    "allergens": i.contains_allergens,
                }
                for i in items
            ],
        }

    def _check_delivery_zone(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("zone") or "").strip()
        supported = [
            {"zone_id": z.zone_id, "name_ar": z.name_ar, "name_en": z.name_en, "fee_jod": z.fee_jod}
            for z in self.catalog.supported_zones()
        ]
        if not query:
            return {
                "pickup": "Free kitchen pickup from Tabarbour (0.00 JOD)",
                "supported_zones": supported,
            }
        zone = self.catalog.resolve_zone(query)
        if zone is None:
            return {
                "available": False,
                "message": f"Delivery to '{query}' is not supported. Free pickup from Tabarbour is available.",
                "supported_zones": supported,
            }
        return {
            "zone_id": zone.zone_id,
            "name_ar": zone.name_ar,
            "name_en": zone.name_en,
            "fee_jod": zone.fee_jod,
            "available": zone.available,
            "estimated_minutes": zone.estimated_minutes,
            **({"supported_zones": supported} if not zone.available else {}),
        }

    def _quote_order(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        raw_items = args.get("items") or []
        if not isinstance(raw_items, list) or not raw_items:
            return {"ok": False, "error": "At least one item is required."}
        lines, unknown = self._build_lines(raw_items)
        if unknown:
            return {"ok": False, "error": f"Unknown menu item(s): {', '.join(unknown)}. Call get_menu first."}

        mode: DeliveryMode = "pickup" if str(args.get("delivery_mode")) == "pickup" else "delivery"
        zone = None
        if mode == "delivery":
            zone_q = str(args.get("zone") or "").strip()
            if not zone_q:
                return {"ok": False, "error": "Delivery zone is required for delivery orders."}
            zone = self.catalog.resolve_zone(zone_q)
            if zone is None or not zone.available:
                supported = [z.name_ar for z in self.catalog.supported_zones()]
                return {
                    "ok": False,
                    "error": f"Delivery to '{zone_q}' is unavailable. Supported areas: {', '.join(supported)} (or free Tabarbour pickup).",
                }

        pricing = calculate_pricing(lines, mode, zone)
        stock = self.store.get_inventory()
        inv = self.bom.check_bom(lines, stock)
        bookings = self.store.list_oven_bookings()
        slot = self.scheduler.evaluate_slot(
            lines,
            self._catalog_by_id,
            date_raw=args.get("date"),
            time_raw=args.get("time"),
            bookings=bookings,
        )
        allergens = sorted({a for line in lines for a in line.contains_allergens})
        quote_payload = {
            "ok": True,
            "items": [
                {
                    "item_id": line.item_id,
                    "name_ar": line.name_ar,
                    "quantity": line.quantity,
                    "unit_price_jod": line.unit_price_jod,
                    "line_total_jod": line.line_total_jod,
                    "is_custom_cake": line.is_custom_cake,
                }
                for line in lines
            ],
            "delivery_mode": mode,
            "delivery_zone": zone.name_ar if zone else "استلام من المطبخ (طبربور)",
            "zone_id": zone.zone_id if zone else None,
            "date": args.get("date") or slot.slot_start[:10],
            "time": args.get("time") or slot.slot_start[11:16],
            "pricing": pricing.model_dump(),
            "inventory_sufficient": inv.sufficient,
            "inventory_shortages": [s.model_dump() for s in inv.shortages],
            "oven_slot": {
                "slot_start": slot.slot_start,
                "slot_end": slot.slot_end,
                "available": True,
                "required_units": slot.required_units,
            },
            "allergens": allergens,
        }
        self.store.save_thread_quote(ctx.thread_id, quote_payload)
        return quote_payload

    async def _submit_order(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[dict[str, Any], ApprovalCard | None]:
        customer_name = str(args.get("customer_name") or "").strip()
        if len(customer_name) < 2:
            return {"ok": False, "error": "Customer name is required."}, None

        saved_quote = self.store.get_thread_quote(ctx.thread_id) or {}
        raw_items = args.get("items") or saved_quote.get("items") or []
        if not isinstance(raw_items, list) or not raw_items:
            return {"ok": False, "error": "At least one item is required. Call quote_order first."}, None

        top_inscription = str(args.get("inscription") or "").strip() or None
        lines, unknown = self._build_lines(raw_items)
        if unknown:
            return {"ok": False, "error": f"Unknown menu item(s): {', '.join(unknown)}."}, None
        if top_inscription:
            lines = [
                line.model_copy(update={"inscription": line.inscription or top_inscription})
                if line.is_custom_cake
                else line
                for line in lines
            ]

        raw_mode = args.get("delivery_mode") or saved_quote.get("delivery_mode") or "delivery"
        mode: DeliveryMode = "pickup" if str(raw_mode) == "pickup" else "delivery"
        zone = None
        address = str(args.get("address") or "").strip() or None
        if mode == "delivery":
            zone_q = str(args.get("zone") or saved_quote.get("zone_id") or saved_quote.get("delivery_zone") or "").strip()
            zone = self.catalog.resolve_zone(zone_q)
            if zone is None or not zone.available:
                return {"ok": False, "error": f"Delivery zone '{zone_q}' is unavailable."}, None
            if not address:
                return {"ok": False, "error": "Street/building delivery address is required for delivery."}, None

        pricing = calculate_pricing(lines, mode, zone)
        stock = self.store.get_inventory()
        inv = self.bom.check_bom(lines, stock)
        bookings = self.store.list_oven_bookings()
        slot = self.scheduler.evaluate_slot(
            lines,
            self._catalog_by_id,
            date_raw=args.get("date") or saved_quote.get("date"),
            time_raw=args.get("time") or saved_quote.get("time"),
            bookings=bookings,
        )

        allergy_notes = str(args.get("allergy_notes") or "").strip()
        notes = str(args.get("notes") or "").strip() or None
        detected = detect_allergy_keywords(f"{allergy_notes} {notes or ''}")
        allergy_warning = allergy_notes or (", ".join(detected) if detected else None)

        approval_id = f"ORD-{uuid.uuid4().hex[:8].upper()}"
        items_text = "\n".join(
            f"• {line.quantity:g}× {line.name_ar} ({line.line_total_jod:.2f} د.أ)"
            + (f" — كتابة: {line.inscription}" if line.inscription else "")
            for line in lines
        )
        delivery_str = (
            f"توصيل إلى {zone.name_ar} — {address}"
            if mode == "delivery" and zone
            else "استلام من المطبخ (طبربور)"
        )
        summary_ar = (
            f"العميل: {customer_name}\n"
            f"{items_text}\n"
            f"التسليم: {delivery_str}\n"
            f"الموعد: {slot.slot_start.replace('T', ' ')[:16]}\n"
            f"الإجمالي: {pricing.total_jod:.2f} د.أ (توصيل {pricing.delivery_fee_jod:.2f} د.أ)\n"
            f"العربون المطلوب: {pricing.deposit_required_jod:.2f} د.أ"
        )
        if not inv.sufficient:
            shortage_str = "، ".join(f"{s.name_ar} ({s.shortage_qty:g} {s.unit})" for s in inv.shortages)
            summary_ar += f"\n⚠️ نواقص مخزون: {shortage_str}"
        if slot.conflict_reason:
            summary_ar += f"\nℹ️ ملاحظة الفرن: {slot.conflict_reason}"

        card = self.store.create_approval(
            ApprovalCard(
                approval_id=approval_id,
                thread_id=ctx.thread_id,
                channel=ctx.channel,
                card_type="order",
                summary_ar=summary_ar,
                customer_name=customer_name,
                customer_ref=ctx.customer_ref,
                delivery_mode=mode,
                delivery_zone=zone.name_ar if zone else None,
                delivery_address=address,
                lines=lines,
                pricing=pricing,
                inventory=inv,
                oven_slot=slot,
                allergy_warning=allergy_warning,
                notes=notes,
            )
        )
        self.store.clear_thread_quote(ctx.thread_id)
        if ctx.on_approval_created is not None:
            await ctx.on_approval_created(card)

        return {
            "ok": True,
            "approval_id": card.approval_id,
            "status": "awaiting_owner_approval",
            "total_jod": pricing.total_jod,
            "deposit_required_jod": pricing.deposit_required_jod,
            "slot_start": slot.slot_start,
        }, card

    async def _escalate(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[dict[str, Any], ApprovalCard | None]:
        reason = str(args.get("reason") or "other")
        summary = str(args.get("summary") or "").strip() or reason
        order_id = str(args.get("order_id") or "").strip() or None
        approval_id = f"ESC-{uuid.uuid4().hex[:8].upper()}"
        allergy_warning = summary if reason == "allergy" else None
        summary_ar = f"تصعيد للمالك ({reason}):\n{summary}" + (f"\nالطلب: {order_id}" if order_id else "")

        card = self.store.create_approval(
            ApprovalCard(
                approval_id=approval_id,
                thread_id=ctx.thread_id,
                channel=ctx.channel,
                card_type="escalation",
                summary_ar=summary_ar,
                customer_ref=ctx.customer_ref,
                allergy_warning=allergy_warning,
                notes=order_id,
            )
        )
        self.store.clear_thread_quote(ctx.thread_id)
        if ctx.on_approval_created is not None:
            await ctx.on_approval_created(card)

        return {
            "ok": True,
            "approval_id": card.approval_id,
            "status": "awaiting_owner_approval",
        }, card

    def _get_order_status(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        order_id = str(args.get("order_id") or "").strip() or None
        order = self.store.get_customer_order(ctx.customer_ref, order_id=order_id)
        pending = self.store.get_latest_pending_for_thread(ctx.thread_id)
        return {
            "order": order,
            "pending_approval": (
                {
                    "approval_id": pending.approval_id,
                    "card_type": pending.card_type,
                    "status": pending.status,
                    "summary_ar": pending.summary_ar,
                }
                if pending
                else None
            ),
        }

    def _get_owner_summary(self) -> dict[str, Any]:
        confirmed = self.store.list_orders(status="confirmed")
        bookings = self.store.list_oven_bookings()
        pending = self.store.list_pending_approvals()
        all_lines = [
            OrderLine.model_validate(line) for o in confirmed for line in o.get("lines", [])
        ]
        stock = self.store.get_inventory()
        bom_check = self.bom.check_bom(all_lines, stock) if all_lines else None
        return {
            "confirmed_orders_count": len(confirmed),
            "confirmed_orders": [
                {
                    "order_id": o["order_id"],
                    "customer_name": o["customer_name"],
                    "slot_start": o["slot_start"],
                    "total_jod": o["pricing"]["total_jod"],
                }
                for o in confirmed[:15]
            ],
            "active_oven_bookings": len(bookings),
            "pending_approvals_count": len(pending),
            "pending_approvals": [
                {"approval_id": p.approval_id, "card_type": p.card_type, "customer_name": p.customer_name}
                for p in pending[:10]
            ],
            "bom_shortages": [s.model_dump() for s in bom_check.shortages] if bom_check else [],
            "procurement_cost_jod": bom_check.procurement_cost_jod if bom_check else 0.0,
        }
