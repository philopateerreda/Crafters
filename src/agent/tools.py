"""Typed tool registry wrapping read/compute/write tools with metadata & phase-scoped schemas."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from contracts.schemas import (
    DeliveryMode,
    DeliveryZone,
    ExtractedItem,
    MatchedOrderLine,
    MenuCatalogItem,
)
from src.engine.inventory import InventoryEngine
from src.engine.menu_matcher import MenuMatcher
from src.engine.pricing import PricingEngine
from src.engine.scheduler import OvenScheduler

if TYPE_CHECKING:
    from src.graph.mcp_gateway import MCPToolGateway

SideEffectKind = Literal["read", "compute", "write"]


# --- Typed Pydantic Argument Schemas for Planner-Visible Read/Compute Tools ---

class EmptyArgs(BaseModel):
    """Empty arguments schema."""


class ReadLastOrderArgs(BaseModel):
    customer_phone: str


class ListOrdersArgs(BaseModel):
    status: str | None = None


class LookupZoneArgs(BaseModel):
    zone_query: str


class MatchMenuArgs(BaseModel):
    items: list[ExtractedItem] = Field(default_factory=list)
    query_text: str = ""


class PriceOrderArgs(BaseModel):
    lines: list[MatchedOrderLine]
    delivery_mode: DeliveryMode = "unknown"
    zone_id: str | None = None


class CheckBomArgs(BaseModel):
    lines: list[MatchedOrderLine]


class ParseDatetimeArgs(BaseModel):
    date_raw: str | None = None
    time_raw: str | None = None


class FindOvenSlotsArgs(BaseModel):
    lines: list[MatchedOrderLine]
    date_raw: str | None = None
    time_raw: str | None = None


class NearestSlotsArgs(BaseModel):
    lines: list[MatchedOrderLine]
    date_raw: str | None = None
    time_raw: str | None = None
    limit: int = 3


class CheckOvenAvailabilityArgs(BaseModel):
    slot_start: str
    slot_end: str
    required_oven_units: int = 1


class WriteProposedArgs(BaseModel):
    """Schema marker for write tools (never planner-invocable)."""

    payload: dict[str, Any] = Field(default_factory=dict)


class ToolSpec(BaseModel):
    """Metadata describing a registered tool."""

    name: str
    description: str
    args_schema: type[BaseModel]
    side_effect: SideEffectKind
    requires_approval: bool = False
    version: str = "2.0.0"
    enabled: bool = True

    model_config = {"arbitrary_types_allowed": True}


def stable_args_hash(args: dict[str, Any]) -> str:
    serialized = json.dumps(args, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


class ToolRegistry:
    """Central registry separating read/compute tools from owner-gated write tools."""

    def __init__(
        self,
        *,
        gateway: MCPToolGateway,
        menu_matcher: MenuMatcher,
        inventory_engine: InventoryEngine,
        scheduler: OvenScheduler,
    ) -> None:
        self.gateway = gateway
        self.menu_matcher = menu_matcher
        self.inventory_engine = inventory_engine
        self.scheduler = scheduler
        self._specs: dict[str, ToolSpec] = {}
        self._handlers: dict[str, Callable[[dict[str, Any]], Awaitable[Any]]] = {}
        self._register_all()

    def _register(
        self,
        spec: ToolSpec,
        handler: Callable[[dict[str, Any]], Awaitable[Any]] | None = None,
    ) -> None:
        self._specs[spec.name] = spec
        if handler is not None:
            self._handlers[spec.name] = handler

    def _register_all(self) -> None:
        # --- READ TOOLS ---
        self._register(
            ToolSpec(
                name="read_menu_catalog",
                description="Read authoritative menu items, prices (JOD), and allergens.",
                args_schema=EmptyArgs,
                side_effect="read",
            ),
            self._exec_read_menu_catalog,
        )
        self._register(
            ToolSpec(
                name="lookup_zone_fee",
                description="Match a Jordanian delivery zone and return authoritative fee/availability.",
                args_schema=LookupZoneArgs,
                side_effect="read",
            ),
            self._exec_lookup_zone_fee,
        )
        self._register(
            ToolSpec(
                name="read_inventory",
                description="Read current bakery ingredient stock quantities.",
                args_schema=EmptyArgs,
                side_effect="read",
            ),
            self._exec_read_inventory,
        )
        self._register(
            ToolSpec(
                name="read_customer_last_order",
                description="Read the current customer's most recent order for repeat/edit/cancel context.",
                args_schema=ReadLastOrderArgs,
                side_effect="read",
            ),
            self._exec_read_customer_last_order,
        )
        self._register(
            ToolSpec(
                name="list_oven_bookings",
                description="List currently confirmed 2-hour oven production bookings.",
                args_schema=EmptyArgs,
                side_effect="read",
            ),
            self._exec_list_oven_bookings,
        )
        self._register(
            ToolSpec(
                name="check_oven_availability",
                description="Check live oven unit capacity for a specific ISO slot_start..slot_end.",
                args_schema=CheckOvenAvailabilityArgs,
                side_effect="read",
            ),
            self._exec_check_oven_availability,
        )
        self._register(
            ToolSpec(
                name="list_orders",
                description="Owner-only read of orders in the ledger.",
                args_schema=ListOrdersArgs,
                side_effect="read",
            ),
            self._exec_list_orders,
        )

        # --- COMPUTE TOOLS (Deterministic Python Engine) ---
        self._register(
            ToolSpec(
                name="match_menu",
                description="Deterministically fuzzy-match Arabic/English/Arabizi items against authoritative menu catalog.",
                args_schema=MatchMenuArgs,
                side_effect="compute",
            ),
            self._exec_match_menu,
        )
        self._register(
            ToolSpec(
                name="price_order",
                description="Deterministically calculate subtotal, delivery fee, total, 30% deposit tier, and remaining JOD.",
                args_schema=PriceOrderArgs,
                side_effect="compute",
            ),
            self._exec_price_order,
        )
        self._register(
            ToolSpec(
                name="check_bom",
                description="Deterministically expand recipe BOMs and compare against live inventory.",
                args_schema=CheckBomArgs,
                side_effect="compute",
            ),
            self._exec_check_bom,
        )
        self._register(
            ToolSpec(
                name="parse_arabic_datetime",
                description="Deterministically parse Arabic/English date and time phrases into Asia/Amman 2h window.",
                args_schema=ParseDatetimeArgs,
                side_effect="compute",
            ),
            self._exec_parse_datetime,
        )
        self._register(
            ToolSpec(
                name="find_oven_slots",
                description="Evaluate oven capacity + lead time for requested slot and return alternatives if conflicted.",
                args_schema=FindOvenSlotsArgs,
                side_effect="compute",
            ),
            self._exec_find_oven_slots,
        )
        self._register(
            ToolSpec(
                name="nearest_slots",
                description="Find nearest available 2-hour oven slots or split-batch schedules.",
                args_schema=NearestSlotsArgs,
                side_effect="compute",
            ),
            self._exec_nearest_slots,
        )

        # --- WRITE TOOLS (NEVER EXPOSED TO PLANNER; ProposedAction-only post-HITL) ---
        for wname, desc in [
            ("upsert_order", "Insert or update order record in Sheets/SQLite after owner approval."),
            ("book_oven_slot", "Book oven production slot in Calendar/SQLite after owner approval."),
            ("deduct_inventory_bom", "Deduct recipe BOM stock after owner approval."),
            ("generate_invoice", "Generate Arabic RTL PDF invoice after owner approval."),
            ("cancel_oven_slot", "Cancel oven booking after owner approval."),
            ("record_procurement_list", "Persist procurement list after owner approval."),
            ("send_order_confirmation", "Send final customer confirmation & PDF after owner approval."),
        ]:
            self._register(
                ToolSpec(
                    name=wname,
                    description=desc,
                    args_schema=WriteProposedArgs,
                    side_effect="write",
                    requires_approval=True,
                ),
                handler=None,
            )

    def get_spec(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def set_tool_enabled(self, name: str, enabled: bool) -> bool:
        spec = self._specs.get(name)
        if spec is None:
            return False
        self._specs[name] = spec.model_copy(update={"enabled": enabled})
        return True

    def list_specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def planner_tool_schemas(self, allowed_names: frozenset[str] | set[str]) -> list[dict[str, Any]]:
        """Return JSON schemas ONLY for enabled read/compute tools in the active phase."""
        schemas: list[dict[str, Any]] = []
        for name in sorted(allowed_names):
            spec = self._specs.get(name)
            if spec is None or not spec.enabled or spec.side_effect == "write":
                continue
            schemas.append(
                {
                    "name": spec.name,
                    "description": spec.description,
                    "side_effect": spec.side_effect,
                    "parameters": spec.args_schema.model_json_schema(),
                }
            )
        return schemas

    async def invoke(self, name: str, args: dict[str, Any]) -> Any:
        spec = self._specs.get(name)
        if spec is None:
            raise KeyError(f"Unknown tool: {name}")
        if spec.side_effect == "write":
            raise PermissionError(f"Write tool {name} cannot be invoked via planner ToolRegistry")
        if not spec.enabled:
            raise RuntimeError(f"Tool {name} is currently disabled by owner kill switch")
        handler = self._handlers.get(name)
        if handler is None:
            raise RuntimeError(f"No handler registered for tool {name}")
        validated = spec.args_schema.model_validate(args)
        return await handler(validated.model_dump())

    # --- Concrete Async Implementations ---

    async def _exec_read_menu_catalog(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        return await self.gateway.read_menu_catalog()

    async def _exec_lookup_zone_fee(self, args: dict[str, Any]) -> dict[str, Any]:
        zones_raw = await self.gateway.read_delivery_zones()
        matcher = MenuMatcher(
            catalog_items=self.menu_matcher.catalog,
            delivery_zones=[DeliveryZone.model_validate(z) for z in zones_raw],
        )
        zone = matcher.match_zone(args["zone_query"])
        if zone is None:
            inquiries = matcher.search_zones_for_inquiry(args["zone_query"])
            return {
                "found": False,
                "zone": None,
                "suggestions": [z.model_dump() for z in inquiries],
            }
        return {"found": True, "zone": zone.model_dump(), "suggestions": []}

    async def _exec_read_inventory(self, args: dict[str, Any]) -> dict[str, float]:
        return await self.gateway.read_inventory()

    async def _exec_read_customer_last_order(self, args: dict[str, Any]) -> dict[str, Any] | None:
        return await self.gateway.read_customer_last_order(args["customer_phone"])

    async def _exec_list_oven_bookings(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        return await self.gateway.list_oven_bookings()

    async def _exec_check_oven_availability(self, args: dict[str, Any]) -> dict[str, Any]:
        bookings = await self.gateway.list_oven_bookings()
        slot_start_str = str(args["slot_start"])
        from datetime import datetime

        slot_start = datetime.fromisoformat(slot_start_str)
        used = self.scheduler._used_units_in_window(slot_start, bookings)
        req_units = int(args["required_oven_units"])
        max_units = self.scheduler.max_oven_units
        return {
            "slot_start": slot_start_str,
            "slot_end": args["slot_end"],
            "used_oven_units": used,
            "max_oven_units": max_units,
            "available": (used + req_units) <= max_units,
        }

    async def _exec_list_orders(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        return await self.gateway.list_orders(status=args.get("status"))

    async def _exec_match_menu(self, args: dict[str, Any]) -> dict[str, Any]:
        catalog_raw = await self.gateway.read_menu_catalog()
        zones_raw = await self.gateway.read_delivery_zones()
        matcher = MenuMatcher(
            catalog_items=[MenuCatalogItem.model_validate(i) for i in catalog_raw],
            delivery_zones=[DeliveryZone.model_validate(z) for z in zones_raw],
        )
        extracted = [ExtractedItem.model_validate(i) for i in args.get("items", [])]
        if extracted:
            matched, unmatched = matcher.match_items(extracted)
            suggestions = (
                [c.model_dump() for c in matcher.search_menu_for_inquiry(unmatched[0], top_k=3)]
                if unmatched
                else []
            )
            return {
                "matched_lines": [m.model_dump() for m in matched],
                "unmatched": unmatched,
                "alternatives": suggestions,
            }
        q = str(args.get("query_text") or "")
        found = matcher.search_menu_for_inquiry(q, top_k=4)
        return {
            "matched_lines": [],
            "unmatched": [] if found else ([q] if q else []),
            "inquiry_matches": [c.model_dump() for c in found],
        }

    async def _exec_price_order(self, args: dict[str, Any]) -> dict[str, Any]:
        lines = [MatchedOrderLine.model_validate(item) for item in args["lines"]]
        zone_id = args.get("zone_id")
        zone = self.menu_matcher.get_zone(zone_id) if zone_id else None
        pricing = PricingEngine.calculate(
            lines=lines,
            delivery_mode=args["delivery_mode"],
            zone=zone,
        )
        return pricing.model_dump()

    async def _exec_check_bom(self, args: dict[str, Any]) -> dict[str, Any]:
        lines = [MatchedOrderLine.model_validate(item) for item in args["lines"]]
        stock = await self.gateway.read_inventory()
        res = self.inventory_engine.check_bom(lines, current_stock=stock)
        return res.model_dump()

    async def _exec_parse_datetime(self, args: dict[str, Any]) -> dict[str, Any]:
        start, end = self.scheduler.parse_requested_window(
            date_raw=args.get("date_raw"),
            time_raw=args.get("time_raw"),
        )
        return {"slot_start": start.isoformat(), "slot_end": end.isoformat()}

    async def _exec_find_oven_slots(self, args: dict[str, Any]) -> dict[str, Any]:
        lines = [MatchedOrderLine.model_validate(item) for item in args["lines"]]
        bookings = await self.gateway.list_oven_bookings()
        cat_lookup = {item.item_id: item for item in self.menu_matcher.catalog}
        res = self.scheduler.evaluate_slot(
            lines=lines,
            catalog_lookup=cat_lookup,
            date_raw=args.get("date_raw"),
            time_raw=args.get("time_raw"),
            existing_bookings=bookings,
        )
        return res.model_dump()

    async def _exec_nearest_slots(self, args: dict[str, Any]) -> dict[str, Any]:
        lines = [MatchedOrderLine.model_validate(item) for item in args["lines"]]
        bookings = await self.gateway.list_oven_bookings()
        cat_lookup = {item.item_id: item for item in self.menu_matcher.catalog}
        now = self.scheduler.current_time()
        start, _ = self.scheduler.parse_requested_window(
            args.get("date_raw"), args.get("time_raw"), reference_now=now
        )
        req_units, min_lead = self.scheduler.compute_requirements(lines, cat_lookup)
        from datetime import timedelta

        slots = self.scheduler._find_nearest_available_slots(
            start_from=max(start, now + timedelta(hours=min_lead)),
            req_units=req_units,
            min_lead_hours=min_lead,
            existing_bookings=bookings,
            now=now,
            limit=int(args.get("limit") or 3),
        )
        return {"suggested_slots": slots, "required_oven_units": req_units, "min_lead_hours": min_lead}
