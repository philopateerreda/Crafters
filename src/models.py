"""Minimal Pydantic data models for MicroCraft."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DeliveryMode = Literal["delivery", "pickup"]
ApprovalStatus = Literal["pending", "approved", "rejected"]
CardType = Literal["order", "escalation"]


class MenuItem(BaseModel):
    item_id: str
    name_ar: str
    name_en: str
    category: str
    unit: str
    price_jod: float
    prep_hours: float = 4.0
    oven_units: int = 1
    is_custom_cake: bool = False
    contains_allergens: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)


class DeliveryZone(BaseModel):
    zone_id: str
    name_ar: str
    name_en: str
    fee_jod: float
    available: bool = True
    estimated_minutes: int = 35
    aliases: list[str] = Field(default_factory=list)


class OrderLine(BaseModel):
    item_id: str
    name_ar: str
    name_en: str
    quantity: float = Field(gt=0)
    unit: str
    unit_price_jod: float
    line_total_jod: float
    is_custom_cake: bool = False
    inscription: str | None = None
    contains_allergens: list[str] = Field(default_factory=list)


class Pricing(BaseModel):
    subtotal_jod: float
    delivery_fee_jod: float
    total_jod: float
    deposit_required_jod: float
    deposit_reason: str
    remaining_jod: float


class IngredientNeed(BaseModel):
    ingredient_id: str
    name_ar: str
    name_en: str
    unit: str
    required_qty: float
    available_qty: float
    shortage_qty: float
    unit_cost_jod: float


class InventoryCheck(BaseModel):
    sufficient: bool
    shortages: list[IngredientNeed] = Field(default_factory=list)
    requirements: list[IngredientNeed] = Field(default_factory=list)
    procurement_cost_jod: float = 0.0


class OvenSlot(BaseModel):
    slot_start: str
    slot_end: str
    available: bool
    required_units: int
    used_units: int
    max_units: int
    lead_time_ok: bool
    min_lead_hours: float
    conflict_reason: str | None = None
    suggested_slots: list[dict[str, Any]] = Field(default_factory=list)


class ApprovalCard(BaseModel):
    approval_id: str
    thread_id: str
    channel: str = "console"
    card_type: CardType = "order"
    status: ApprovalStatus = "pending"
    summary_ar: str
    customer_name: str = ""
    customer_ref: str = ""
    delivery_mode: DeliveryMode | None = None
    delivery_zone: str | None = None
    delivery_address: str | None = None
    lines: list[OrderLine] = Field(default_factory=list)
    pricing: Pricing | None = None
    inventory: InventoryCheck | None = None
    oven_slot: OvenSlot | None = None
    allergy_warning: str | None = None
    notes: str | None = None
    created_at: str = ""


class ToolCallTrace(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None


class TurnResult(BaseModel):
    thread_id: str
    reply: str
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    approval_card: ApprovalCard | None = None
    quote: dict[str, Any] | None = None
    transcript: str | None = None
    model_used: str = ""
    latency_ms: float = 0.0
