"""Unit tests for Tier 1 System 1 router, priority policy, and calibration metrics."""

from __future__ import annotations

from contracts.schemas import System1TriageResult
from src.config import Settings
from src.system1.calibration import compute_brier_score, compute_ece, compute_macro_f1
from src.system1.policy import evaluate_routing_policy
from src.system1.router import ALL_INTENTS, System1Router


def test_fast_inquiry_route_when_confident_and_no_allergy() -> None:
    settings = Settings(system1_backend="rule")
    router = System1Router(settings)
    text = "قديش كيلو المعمول؟ وبتوصلوا على طبربور؟"
    triage = router.classify(text)
    decision = evaluate_routing_policy(triage, text)
    assert triage.intent == "price_or_delivery_inquiry"
    assert not decision.allergy_flag
    assert decision.route == "FAST_INQUIRY"


def test_allergy_priority_overrides_fast_inquiry() -> None:
    # Even if System 1 mislabels as high-conf inquiry, allergy regex / risk forces owner review!
    triage = System1TriageResult(
        intent="price_or_delivery_inquiry",
        intent_probs={"price_or_delivery_inquiry": 0.95},
        prediction_set=["price_or_delivery_inquiry"],
        abstained=False,
        p_allergy_or_dietary_risk=0.05,
    )
    decision = evaluate_routing_policy(triage, "عندكم كيكة خالية من الجلوتين أو المكسرات؟")
    assert decision.allergy_flag is True
    assert decision.route == "OWNER_ESCALATE"


def test_allergy_risk_prob_threshold_triggers_flag() -> None:
    triage = System1TriageResult(
        intent="new_order",
        intent_probs={"new_order": 0.90},
        prediction_set=["new_order"],
        abstained=False,
        p_allergy_or_dietary_risk=0.25,
    )
    decision = evaluate_routing_policy(triage, "بدي صينية كنافة بكرا")
    assert decision.allergy_flag is True
    assert decision.route == "S2_EXTRACT_TO_ENGINE"


def test_cancel_and_complaint_escalate_to_owner() -> None:
    settings = Settings(system1_backend="rule")
    router = System1Router(settings)
    for text in ["الله يخليكي لغيلها، صار عنا ظرف", "الطلب وصل بارد وعندي شكوى"]:
        triage = router.classify(text)
        decision = evaluate_routing_policy(triage, text)
        assert decision.route == "OWNER_ESCALATE"


def test_owner_ops_command_skips_customer_extraction() -> None:
    settings = Settings(system1_backend="rule")
    router = System1Router(settings)
    text = "جهّزلي طلبيات الخميس وقائمة المشتريات"
    triage = router.classify(text)
    decision = evaluate_routing_policy(triage, text)
    assert triage.intent == "owner_ops_command"
    assert decision.route == "OWNER_OPS"


def test_conformal_multi_set_triggers_disambiguate() -> None:
    triage = System1TriageResult(
        intent="new_order",
        intent_probs={"new_order": 0.52, "price_or_delivery_inquiry": 0.44},
        prediction_set=["new_order", "price_or_delivery_inquiry"],
        abstained=False,
    )
    decision = evaluate_routing_policy(triage, "بدي اعرف عن المعمول")
    assert decision.route == "S2_DISAMBIGUATE"


def test_calibration_metrics() -> None:
    probs = [
        {"new_order": 0.9, "price_or_delivery_inquiry": 0.1},
        {"new_order": 0.2, "price_or_delivery_inquiry": 0.8},
    ]
    gold = ["new_order", "price_or_delivery_inquiry"]
    brier = compute_brier_score(probs, gold, ALL_INTENTS)
    ece, bins = compute_ece([0.9, 0.8], [True, True])
    f1 = compute_macro_f1(gold, gold, ALL_INTENTS)
    assert 0.0 <= brier < 0.1
    assert 0.0 <= ece <= 0.2
    assert len(bins) >= 1
    assert f1 == 1.0
