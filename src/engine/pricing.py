"""Deterministic JOD pricing and deposit calculation engine."""

from __future__ import annotations

from contracts.schemas import DeliveryMode, DeliveryZone, MatchedOrderLine, PricingBreakdown

DEPOSIT_THRESHOLD_JOD = 25.0
DEPOSIT_RATE = 0.30


class PricingEngine:
    """Pure-Python deterministic order pricing & deposit tier calculator.

    LLMs NEVER perform arithmetic or grant discounts; all numbers derive strictly
    from authoritative catalog prices and delivery zone fees.
    """

    @staticmethod
    def round_to_half_jod(amount: float) -> float:
        """Round an amount in JOD to the nearest 0.5 JOD."""
        return round(amount * 2.0) / 2.0

    @classmethod
    def calculate(
        cls,
        lines: list[MatchedOrderLine],
        delivery_mode: DeliveryMode,
        zone: DeliveryZone | None = None,
    ) -> PricingBreakdown:
        """Compute deterministic subtotal, delivery fee, total, and required deposit."""
        subtotal = round(sum(round(line.unit_price_jod * line.quantity, 2) for line in lines), 2)

        if delivery_mode == "delivery" and zone is not None:
            delivery_fee = round(float(zone.fee_jod), 2)
        else:
            delivery_fee = 0.0

        total = round(subtotal + delivery_fee, 2)

        has_custom_cake = any(line.is_custom_cake for line in lines)
        if total >= DEPOSIT_THRESHOLD_JOD or has_custom_cake:
            raw_deposit = total * DEPOSIT_RATE
            deposit = cls.round_to_half_jod(raw_deposit)
            if has_custom_cake and total < DEPOSIT_THRESHOLD_JOD:
                reason = "30% deposit required for custom cake orders (rounded to nearest 0.5 JOD)"
            elif has_custom_cake:
                reason = (
                    "30% deposit required for custom cake & order >= 25 JOD "
                    "(rounded to nearest 0.5 JOD)"
                )
            else:
                reason = "30% deposit required for orders >= 25 JOD (rounded to nearest 0.5 JOD)"
        else:
            deposit = 0.0
            reason = "No advance deposit required (standard order under 25 JOD)"

        remaining = round(max(0.0, total - deposit), 2)
        return PricingBreakdown(
            subtotal_jod=subtotal,
            delivery_fee_jod=delivery_fee,
            total_jod=total,
            deposit_required_jod=deposit,
            deposit_reason=reason,
            remaining_on_delivery_jod=remaining,
            discount_applied_jod=0.0,
        )
