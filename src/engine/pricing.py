"""Deterministic JOD pricing and deposit calculation engine."""

from __future__ import annotations

from contracts.schemas import DeliveryMode, DeliveryZone, MatchedOrderLine, PricingBreakdown
from src.engine.money import quantize_jod, round_to_half_jod, to_decimal

DEPOSIT_THRESHOLD_JOD = 25.0
DEPOSIT_RATE = 0.30


class PricingEngine:
    """Pure-Python deterministic order pricing & deposit tier calculator.

    LLMs NEVER perform arithmetic or grant discounts; all numbers derive strictly
    from authoritative catalog prices and delivery zone fees. Arithmetic is done in
    Decimal (JOD = 3 decimals), then exposed as floats at the contract boundary.
    """

    @staticmethod
    def round_to_half_jod(amount: float) -> float:
        """Round an amount in JOD to the nearest 0.5 JOD (financial half-up)."""
        return round_to_half_jod(amount)

    @classmethod
    def calculate(
        cls,
        lines: list[MatchedOrderLine],
        delivery_mode: DeliveryMode,
        zone: DeliveryZone | None = None,
    ) -> PricingBreakdown:
        """Compute deterministic subtotal, delivery fee, total, and required deposit."""
        subtotal_dec = quantize_jod(
            sum(
                (quantize_jod(to_decimal(line.unit_price_jod) * to_decimal(line.quantity)) for line in lines),
                start=to_decimal(0),
            )
        )

        if delivery_mode == "delivery" and zone is not None:
            delivery_fee_dec = quantize_jod(zone.fee_jod)
        else:
            delivery_fee_dec = to_decimal(0)

        total_dec = quantize_jod(subtotal_dec + delivery_fee_dec)
        total = float(total_dec)

        has_custom_cake = any(line.is_custom_cake for line in lines)
        if total >= DEPOSIT_THRESHOLD_JOD or has_custom_cake:
            raw_deposit = total_dec * to_decimal(DEPOSIT_RATE)
            deposit = round_to_half_jod(raw_deposit)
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

        remaining = float(quantize_jod(max(to_decimal(0), total_dec - to_decimal(deposit))))
        return PricingBreakdown(
            subtotal_jod=float(subtotal_dec),
            delivery_fee_jod=float(delivery_fee_dec),
            total_jod=total,
            deposit_required_jod=deposit,
            deposit_reason=reason,
            remaining_on_delivery_jod=remaining,
            discount_applied_jod=0.0,
        )
