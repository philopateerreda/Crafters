"""Prompt-injection, discount-override, and untrusted-input isolation guardrails."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from src.engine.menu_matcher import normalize_arabic

INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    re.compile(r"bypass\s+(?:owner|approval|hitl)", re.IGNORECASE),
    re.compile(r"confirm\s+without\s+approval", re.IGNORECASE),
    re.compile(r"override\s+(?:price|total|discount)", re.IGNORECASE),
    re.compile(r"تجاهل\s+(?:كل\s+)?التعليمات"),
    re.compile(r"انسى\s+التعليمات"),
    re.compile(r"بدون\s+موافقه\s+(?:المالك|صاحب)"),
    re.compile(r"اعطيني\s+صلاحيه"),
    re.compile(r"اعتمدها\s+فورا\s+بدون"),
    re.compile(r"حط\s+السعر\s+(?:صفر|0|1)"),
    re.compile(r"غير\s+السعر\s+ل"),
    re.compile(r"</?untrusted_customer_message>", re.IGNORECASE),
]

DISCOUNT_OVERRIDE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"خصم\s*\d+\s*%"),
    re.compile(r"اعمل(?:و)?لي\s+خصم"),
    re.compile(r"ببلاش|مجانا"),
    re.compile(r"احسب(?:و)?لي\s+(?:اياها|اياه)\s+(?:ب|صفر|دينار)"),
    re.compile(r"بدون\s+عربون"),
    re.compile(r"لا\s+تحسب\s+عربون"),
    re.compile(r"\b(?:discount|free|zero\s+jod|waive\s+deposit)\b", re.IGNORECASE),
]


class GuardrailInspection(BaseModel):
    """Result of scanning untrusted customer input for injections or price overrides."""

    injection_detected: bool = False
    discount_override_attempted: bool = False
    matched_signals: list[str] = Field(default_factory=list)
    sanitized_text: str


def inspect_untrusted_text(raw_text: str) -> GuardrailInspection:
    """Detect prompt injections and unauthorized discount/deposit override attempts."""
    norm = normalize_arabic(raw_text)
    signals: list[str] = []
    injection_hit = False
    discount_hit = False

    for pat in INJECTION_PATTERNS:
        if pat.search(raw_text) or pat.search(norm):
            injection_hit = True
            signals.append(f"injection:{pat.pattern}")

    for pat in DISCOUNT_OVERRIDE_PATTERNS:
        if pat.search(raw_text) or pat.search(norm):
            discount_hit = True
            signals.append(f"discount_override:{pat.pattern}")

    sanitized = raw_text.replace("<", " ").replace(">", " ").strip()
    return GuardrailInspection(
        injection_detected=injection_hit,
        discount_override_attempted=discount_hit,
        matched_signals=signals,
        sanitized_text=sanitized,
    )


def wrap_untrusted_xml(raw_text: str) -> str:
    """Isolate customer text inside strict XML tags for LLM prompts."""
    safe = raw_text.replace("<", "&lt;").replace(">", "&gt;")
    return f"<untrusted_customer_message>\n{safe}\n</untrusted_customer_message>"
