"""Deterministic recipe Bill-of-Materials (BOM) and inventory engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from contracts.schemas import IngredientRequirement, InventoryCheckResult, MatchedOrderLine


class InventoryEngine:
    """Expands menu items into ingredient BOM requirements and detects shortages."""

    def __init__(
        self,
        ingredients_meta: dict[str, dict[str, Any]],
        recipes: dict[str, dict[str, float]],
    ) -> None:
        self.ingredients_meta = ingredients_meta
        self.recipes = recipes

    @classmethod
    def from_file(cls, bom_path: str | Path) -> InventoryEngine:
        """Load ingredient metadata and BOM recipe mappings from JSON."""
        data = json.loads(Path(bom_path).read_text(encoding="utf-8"))
        ingredients_meta = {
            ing["ingredient_id"]: ing for ing in data.get("ingredients", [])
        }
        recipes = {
            item_id: {k: float(v) for k, v in bom.items()}
            for item_id, bom in data.get("recipes", {}).items()
        }
        return cls(ingredients_meta=ingredients_meta, recipes=recipes)

    def default_stock_levels(self) -> dict[str, float]:
        """Return initial ingredient stock levels from configuration."""
        return {
            ing_id: float(meta["initial_stock"])
            for ing_id, meta in self.ingredients_meta.items()
        }

    def check_bom(
        self,
        lines: list[MatchedOrderLine],
        current_stock: dict[str, float] | None = None,
    ) -> InventoryCheckResult:
        """Expand lines via recipes_bom.json and compare against current stock."""
        stock = current_stock if current_stock is not None else self.default_stock_levels()
        totals: dict[str, float] = {}

        for line in lines:
            recipe = self.recipes.get(line.item_id, {})
            for ing_id, qty_per_unit in recipe.items():
                totals[ing_id] = totals.get(ing_id, 0.0) + (float(qty_per_unit) * float(line.quantity))

        requirements: list[IngredientRequirement] = []
        shortages: list[IngredientRequirement] = []
        procurement_cost = 0.0

        for ing_id in sorted(totals.keys()):
            req_qty = round(totals[ing_id], 3)
            meta = self.ingredients_meta.get(
                ing_id,
                {
                    "name_ar": ing_id,
                    "name_en": ing_id,
                    "unit": "unit",
                    "reorder_threshold": 0.0,
                    "unit_cost_jod": 0.0,
                    "initial_stock": 0.0,
                },
            )
            avail_qty = round(float(stock.get(ing_id, meta.get("initial_stock", 0.0))), 3)
            shortage = round(max(0.0, req_qty - avail_qty), 3)
            unit_cost = float(meta.get("unit_cost_jod", 0.0))

            req = IngredientRequirement(
                ingredient_id=ing_id,
                name_ar=str(meta["name_ar"]),
                name_en=str(meta["name_en"]),
                unit=str(meta["unit"]),
                required_qty=req_qty,
                available_qty=avail_qty,
                shortage_qty=shortage,
                reorder_threshold=float(meta.get("reorder_threshold", 0.0)),
                unit_cost_jod=unit_cost,
            )
            requirements.append(req)
            if shortage > 0.0:
                shortages.append(req)
                procurement_cost += shortage * unit_cost

        return InventoryCheckResult(
            sufficient=len(shortages) == 0,
            requirements=requirements,
            shortages=shortages,
            procurement_estimated_cost_jod=round(procurement_cost, 2),
        )

    def aggregate_procurement_for_orders(
        self,
        orders_lines: list[list[MatchedOrderLine]],
        current_stock: dict[str, float] | None = None,
        include_reorder_buffer: bool = True,
    ) -> InventoryCheckResult:
        """Aggregate BOM needs across multiple confirmed orders for Owner Ops."""
        flattened: list[MatchedOrderLine] = []
        for order_lines in orders_lines:
            flattened.extend(order_lines)

        base_check = self.check_bom(flattened, current_stock=current_stock)
        if not include_reorder_buffer:
            return base_check

        # Also flag any used ingredient that drops below reorder_threshold after execution
        stock = current_stock if current_stock is not None else self.default_stock_levels()
        augmented_shortages: list[IngredientRequirement] = []
        procurement_cost = 0.0
        for req in base_check.requirements:
            remaining_after = round(req.available_qty - req.required_qty, 3)
            if req.shortage_qty > 0.0 or remaining_after < req.reorder_threshold:
                needed_to_buy = max(
                    req.shortage_qty,
                    round((req.reorder_threshold - remaining_after) + req.reorder_threshold * 0.5, 2),
                )
                augmented = req.model_copy(update={"shortage_qty": round(needed_to_buy, 3)})
                augmented_shortages.append(augmented)
                procurement_cost += needed_to_buy * req.unit_cost_jod
            else:
                # Include any already low-stock item in current_stock for owner awareness
                _ = stock

        return InventoryCheckResult(
            sufficient=(len(augmented_shortages) == 0),
            requirements=base_check.requirements,
            shortages=augmented_shortages,
            procurement_estimated_cost_jod=round(procurement_cost, 2),
        )
