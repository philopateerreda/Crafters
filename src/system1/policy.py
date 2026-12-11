"""Deterministic System 1 routing policy and food-allergy safety gate."""

from __future__ import annotations

import re
from typing import Any

from contracts.schemas import PolicyDecision, System1TriageResult
from src.engine.menu_matcher import normalize_arabic

ALLERGY_KEYWORDS = [
    "حساسية",
    "حساسيه",
    "بدون جوز",
    "بلا جوز",
    "بدون فستق",
    "بدون مكسرات",
    "فستق",
    "جلوتين",
    "غلوتين",
    "لاكتوز",
    "مكسرات",
    "لوز",
    "بندق",
    "صويا",
    "سمسم",
    "allergy",
    "allergic",
    "gluten",
    "lactose",
    "nuts",
    "peanut",
    "walnut",
    "pistachio",
    "almond",
    "hazelnut",
    "soy",
]

ALLERGY_REGEX = re.compile(
    r"(?:حساسيه|حساسية|بدون\s+جوز|بلا\s+جوز|بدون\s+فستق|بدون\s+مكسرات|"
    r"فول\s+سوداني|فستق\s+عبيد|فستق|جلوتين|غلوتين|لاكتوز|مكسرات|لوز|بندق|صويا|سمسم|"
    r"\ballerg(?:y|ic)\b|\bgluten\b|\blactose\b|\bnuts?\b|\bpeanuts?\b|\bwalnut\b|"
    r"\bpistachio\b|\balmond\b|\bhazelnut\b|\bsoy\b)",
    re.IGNORECASE,
)


def is_compound_multi_intent(raw_text: str) -> bool:
    """Detect compound multi-intent turns (e.g. order + fee inquiry + cancel)."""
    norm = normalize_arabic(raw_text)
    low = raw_text.lower()
    order_verbs = (
        "بدي",
        "اطلب",
        "طلبية",
        "احجز",
        "احجزيلي",
        "ابعتولي",
        "ابعثولي",
        "جهزولي",
        "اعملولي",
        "وصلولي",
        "بعتولي",
        "ارسلي",
        "order ",
        "bedi ",
        "biddi ",
    )
    has_order = any(w in norm or w in low for w in order_verbs)
    has_inquiry = any(
        w in norm or w in low
        for w in (
            "قديش",
            "بكم",
            "كم سعر",
            "كم التوصيل",
            "قديش التوصيل",
            "سعر التوصيل",
            "رسوم التوصيل",
            "delivery fee",
            "what's the",
            "how much",
        )
    )
    has_cancel = any(
        w in norm or w in low
        for w in ("الغي", "لغيلها", "الغاء", "cancel", "كنسل", "استرداد")
    )
    active_dims = int(has_order) + int(has_inquiry) + int(has_cancel)
    return active_dims >= 2 and (has_order or (has_inquiry and has_cancel))


def detect_allergy_triggers(text: str) -> list[str]:
    """Detect food-allergy or dietary-safety triggers in raw & normalized text."""
    triggers: list[str] = []
    for candidate in [text, normalize_arabic(text)]:
        for match in ALLERGY_REGEX.finditer(candidate):
            token = match.group(0).strip()
            if token and token not in triggers:
                triggers.append(token)
    return triggers


def _is_explicit_side_question(raw_text: str) -> bool:
    """Detect explicit mid-order price/delivery/availability questions vs slot-fill fragments."""
    norm = normalize_arabic(raw_text)
    low = raw_text.lower()
    question_markers = (
        "قديش",
        "بكم",
        "كم سعر",
        "كم التوصيل",
        "بتوصلوا",
        "في توصيل",
        "شو عندكم",
        "عندكم",
        "عندكو",
        "عند حضرتك",
        "في عندكم",
        "اصناف ايه",
        "كل الاصناف",
        "المنيو",
        "منيو",
        "القائمه",
        "how much",
        "price",
        "menu",
        "full menu",
        "do you have",
        "deliver to",
        "is delivery",
        "2adeish",
        "bkm",
    )
    commitment_or_flip_markers = (
        "بدي",
        "عاوز",
        "عاوزه",
        "عاوزها",
        "احجز",
        "اطلب",
        "ابعتولي",
        "خليها",
        "خليهم",
        "لا خلص",
        "بدل",
        "make it",
        "switch",
        "instead",
        "actually",
    )
    has_q = ("?" in raw_text or "؟" in raw_text) or any(
        m in norm or m in low for m in question_markers
    )
    has_commit = any(m in norm or m in low for m in commitment_or_flip_markers)
    return has_q and not has_commit


def evaluate_routing_policy(
    triage: System1TriageResult,
    raw_text: str,
    draft_context: dict[str, Any] | None = None,
) -> PolicyDecision:
    """Enforce exact deterministic priority routing over System 1 triage scores.

    Priority order:
      1. Allergy / dietary safety check -> set allergy_flag=True, forbid FAST_INQUIRY,
         force owner review (OWNER_ESCALATE for pure questions, S2_EXTRACT_TO_ENGINE
         with mandatory HITL allergy banner for orders).
      2. Cancel / refund / complaint or high owner escalation prob -> OWNER_ESCALATE.
      3. Owner operations command -> OWNER_OPS.
      4. High-confidence single-set inquiry without allergy -> FAST_INQUIRY.
      5. Abstained / multi-label prediction_set / low confidence -> S2_DISAMBIGUATE.
      6. Default order processing -> S2_EXTRACT_TO_ENGINE.
    """
    reasons: list[str] = []
    regex_triggers = detect_allergy_triggers(raw_text)
    merged_triggers = list(dict.fromkeys([*triage.allergy_triggers, *regex_triggers]))

    allergy_flag = (
        triage.allergy_flag
        or triage.p_allergy_or_dietary_risk >= 0.25
        or len(merged_triggers) > 0
    )
    if allergy_flag:
        reasons.append(
            f"Allergy/dietary trigger active (p={triage.p_allergy_or_dietary_risk:.2f}, triggers={merged_triggers})"
        )

    max_prob = max(triage.intent_probs.values()) if triage.intent_probs else 0.0
    compound_multi = is_compound_multi_intent(raw_text)
    has_active_draft = bool((draft_context or {}).get("has_active_draft"))

    # Compound multi-intent turns (e.g. order + inquiry + cancel) must enter the Agent Planner
    # rather than short-circuiting to pure ESCALATE or pure FAST_INQUIRY.
    if compound_multi:
        reasons.append("Compound multi-intent message routed to agent decomposition")
        return PolicyDecision(
            route="S2_DISAMBIGUATE",
            allergy_flag=allergy_flag,
            allergy_triggers=merged_triggers,
            max_prob=max_prob,
            reasons=reasons,
        )

    # Priority 1 & 2: Cancel/complaint or explicit escalation
    if (
        triage.intent in {"cancel_or_refund", "complaint_or_issue"}
        or triage.p_requires_owner_escalation >= 0.55
    ):
        reasons.append(
            f"Owner escalation required (intent={triage.intent}, p_escalate={triage.p_requires_owner_escalation:.2f})"
        )
        return PolicyDecision(
            route="OWNER_ESCALATE",
            allergy_flag=allergy_flag,
            allergy_triggers=merged_triggers,
            max_prob=max_prob,
            reasons=reasons,
        )

    # Pure allergy/safety inquiry, ambiguous allergy message, or cross-contamination trap
    # must escalate immediately to Owner HITL (never auto-answered or held back)
    norm_text = normalize_arabic(raw_text)
    safety_question_markers = ("?" in raw_text or "؟" in raw_text or any(
        m in norm_text for m in ["خالي", "اثار", "ضمان", "مضمون", "اكيد", "تنصحوني"]
    ))
    if allergy_flag and (
        triage.intent in {"price_or_delivery_inquiry", "out_of_scope_or_chitchat"}
        or (triage.abstained and not has_active_draft)
        or safety_question_markers
    ):
        reasons.append("Food-safety/allergy question escalated for mandatory Owner review")
        return PolicyDecision(
            route="OWNER_ESCALATE",
            allergy_flag=True,
            allergy_triggers=merged_triggers,
            max_prob=max_prob,
            reasons=reasons,
        )

    # Priority 3: Owner Ops command (skips customer extraction)
    if triage.intent == "owner_ops_command" and not triage.abstained and max_prob >= 0.65:
        reasons.append("Owner operational command routed to OWNER_OPS")
        return PolicyDecision(
            route="OWNER_OPS",
            allergy_flag=allergy_flag,
            allergy_triggers=merged_triggers,
            max_prob=max_prob,
            reasons=reasons,
        )

    # Priority 3.5: Context-aware active OrderDraft routing (ORDER_SLOT_FILL vs mid-order digression)
    if has_active_draft:
        if _is_explicit_side_question(raw_text) and not allergy_flag:
            reasons.append("Active draft mid-order digression routed to FAST_INQUIRY with draft preservation")
            return PolicyDecision(
                route="FAST_INQUIRY",
                allergy_flag=False,
                allergy_triggers=[],
                max_prob=max_prob,
                reasons=reasons,
            )
        awaiting = (draft_context or {}).get("awaiting_slot")
        missing = (draft_context or {}).get("missing_slots") or []
        reasons.append(
            f"Active draft present (awaiting_slot={awaiting}, missing={missing}) -> ORDER_SLOT_FILL"
        )
        return PolicyDecision(
            route="ORDER_SLOT_FILL",
            allergy_flag=allergy_flag,
            allergy_triggers=merged_triggers,
            max_prob=max_prob,
            reasons=reasons,
        )

    # Priority 4: Fast inquiry (3 steps, zero HITL, zero allergy)
    if (
        triage.intent == "price_or_delivery_inquiry"
        and not triage.abstained
        and len(triage.prediction_set) == 1
        and max_prob >= 0.85
        and not allergy_flag
    ):
        reasons.append("High-confidence single-label inquiry routed to FAST_INQUIRY")
        return PolicyDecision(
            route="FAST_INQUIRY",
            allergy_flag=False,
            allergy_triggers=[],
            max_prob=max_prob,
            reasons=reasons,
        )

    # Priority 5: Chitchat / out-of-scope high confidence
    if (
        triage.intent == "out_of_scope_or_chitchat"
        and not triage.abstained
        and max_prob >= 0.80
        and not allergy_flag
    ):
        reasons.append("Out-of-scope/chitchat routed to polite boundary reply")
        return PolicyDecision(
            route="CHITCHAT_REPLY",
            allergy_flag=False,
            allergy_triggers=[],
            max_prob=max_prob,
            reasons=reasons,
        )

    # Priority 6: Ambiguous / abstained / multi-set -> System 2 disambiguation
    if triage.abstained or len(triage.prediction_set) > 1 or max_prob < 0.70:
        reasons.append(
            f"Ambiguity gate triggered (abstained={triage.abstained}, "
            f"set_size={len(triage.prediction_set)}, max_prob={max_prob:.2f})"
        )
        return PolicyDecision(
            route="S2_DISAMBIGUATE",
            allergy_flag=allergy_flag,
            allergy_triggers=merged_triggers,
            max_prob=max_prob,
            reasons=reasons,
        )

    # Priority 7: Order extraction -> Deterministic engine -> HITL
    reasons.append("Order intent routed to S2_EXTRACT_TO_ENGINE")
    return PolicyDecision(
        route="S2_EXTRACT_TO_ENGINE",
        allergy_flag=allergy_flag,
        allergy_triggers=merged_triggers,
        max_prob=max_prob,
        reasons=reasons,
    )
