"""Typed FastMCP request/response contracts for external tool servers."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from contracts.schemas import (
    DeliveryMode,
    IngredientRequirement,
    MatchedOrderLine,
    PricingBreakdown,
)


class UpsertOrderRequest(BaseModel):
    """Request to insert or update a bakery order in Sheets / SQLite mirror."""

    order_id: str
    thread_id: str
    customer_phone: str
    customer_name: str
    status: str
    delivery_mode: DeliveryMode
    delivery_zone: str | None = None
    delivery_address: str | None = None
    scheduled_slot_start: str | None = None
    scheduled_slot_end: str | None = None
    lines: list[MatchedOrderLine]
    pricing: PricingBreakdown
    allergy_flag: bool = False
    allergy_notes: str | None = None
    owner_notes: str | None = None
    invoice_path: str | None = None


class UpsertOrderResponse(BaseModel):
    """Result from persisting an order record."""

    order_id: str
    status: str
    backend: str
    sheet_row_id: str
    updated_at: str


class DeductInventoryRequest(BaseModel):
    """Request to deduct BOM ingredients for an approved order."""

    order_id: str
    requirements: list[IngredientRequirement]


class DeductInventoryResponse(BaseModel):
    """Result from deducting inventory."""

    order_id: str
    deducted_count: int
    backend: str
    low_stock_alerts: list[str] = Field(default_factory=list)


class CalendarSlotCheckRequest(BaseModel):
    """Check oven capacity for a requested 2-hour production window."""

    slot_start: str
    slot_end: str
    required_oven_units: int = Field(ge=1)


class CalendarSlotCheckResponse(BaseModel):
    """Oven slot occupancy response."""

    slot_start: str
    slot_end: str
    used_oven_units: int
    max_oven_units: int
    available: bool
    existing_bookings: list[dict[str, Any]] = Field(default_factory=list)


class BookOvenSlotRequest(BaseModel):
    """Book an oven slot in Google Calendar / local mirror after owner approval."""

    order_id: str
    customer_name: str
    slot_start: str
    slot_end: str
    required_oven_units: int = Field(ge=1)
    summary: str
    description: str = ""


class BookOvenSlotResponse(BaseModel):
    """Booked calendar event confirmation."""

    event_id: str
    order_id: str
    slot_start: str
    slot_end: str
    backend: str
    calendar_link: str


class GenerateInvoiceRequest(BaseModel):
    """Generate a real Arabic RTL PDF invoice for a confirmed order."""

    order_id: str
    bakery_name_ar: str
    bakery_name_en: str
    customer_name: str
    customer_phone: str
    delivery_mode: DeliveryMode
    delivery_zone: str | None = None
    scheduled_slot_start: str
    lines: list[MatchedOrderLine]
    pricing: PricingBreakdown
    allergy_notes: str | None = None
    owner_notes: str | None = None


class GenerateInvoiceResponse(BaseModel):
    """Generated Arabic PDF invoice file metadata."""

    order_id: str
    pdf_path: str
    pdf_url: str
    file_size_bytes: int
    sha256_digest: str


class SendWhatsAppTextRequest(BaseModel):
    """Send a WhatsApp text message via Meta Cloud API / local outbox."""

    to_phone: str
    body: str
    thread_id: str


class SendWhatsAppCardRequest(BaseModel):
    """Send an interactive Owner Approval Card via WhatsApp Cloud API / local outbox."""

    to_phone: str
    approval_id: str
    run_id: str
    thread_id: str
    header_text: str
    body_text: str
    buttons: list[dict[str, str]] = Field(default_factory=list)


class SendWhatsAppDocumentRequest(BaseModel):
    """Send an Arabic PDF invoice via WhatsApp media API / local outbox."""

    to_phone: str
    document_path: str
    caption: str
    filename: str
    thread_id: str


class SendWhatsAppMessageResponse(BaseModel):
    """WhatsApp message dispatch result."""

    message_id: str
    to_phone: str
    status: str
    backend: str
    dispatched_at: str
