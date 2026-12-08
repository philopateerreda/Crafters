"""Exact Jordanian Dinar (JOD) money helpers.

JOD is a 3-decimal currency (1000 fils = 1 JOD). All financial rounding in Wasla
goes through `Decimal` with explicit `ROUND_HALF_UP`, never binary floats, so that
quotes, deposits, and SHA-256 argument hashes are deterministic across platforms.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

JOD_QUANT = Decimal("0.001")
JOD_DISPLAY_QUANT = Decimal("0.01")


def to_decimal(value: Decimal | int | float | str) -> Decimal:
    """Convert a value to Decimal without inheriting binary-float noise."""
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def quantize_jod(value: Decimal | int | float | str) -> Decimal:
    """Quantize an amount to the JOD minor unit (3 decimals), half-up."""
    return to_decimal(value).quantize(JOD_QUANT, rounding=ROUND_HALF_UP)


def quantize_display(value: Decimal | int | float | str) -> Decimal:
    """Quantize an amount to 2 decimals for Arabic card/invoice display."""
    return to_decimal(value).quantize(JOD_DISPLAY_QUANT, rounding=ROUND_HALF_UP)


def round_to_half_jod(amount: Decimal | int | float | str) -> float:
    """Round an amount to the nearest 0.5 JOD using financial half-up rounding."""
    halves = (to_decimal(amount) * 2).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return float((halves / 2).quantize(JOD_DISPLAY_QUANT, rounding=ROUND_HALF_UP))
