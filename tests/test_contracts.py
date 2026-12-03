"""Unit tests for Pydantic v2 contracts and MCP schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from contracts.schemas import (
    ExtractedItem,
    OwnerDecision,
    System1TriageResult,
    System2ExtractionResult,
)


def test_system1_triage_probability_clamping() -> None:
    triage = System1TriageResult(
        intent="new_order",
        intent_probs={"new_order": 1.25, "cancel_or_refund": -0.1},
        prediction_set=["new_order"],
        p_allergy_or_dietary_risk=0.05,
    )
    assert triage.intent_probs["new_order"] == 1.0
    assert triage.intent_probs["cancel_or_refund"] == 0.0


def test_extracted_item_rejects_non_positive_quantity() -> None:
    with pytest.raises(ValidationError):
        ExtractedItem(raw_name="معمول", quantity=0.0)


def test_system2_extraction_roundtrip() -> None:
    ext = System2ExtractionResult(
        items=[ExtractedItem(raw_name="كيكة شوكو", quantity=1, servings=20)],
        delivery_mode="delivery",
        delivery_zone_raw="عبدون",
        requested_date_raw="بكرا",
        requested_time_raw="العصر",
    )
    restored = System2ExtractionResult.model_validate_json(ext.model_dump_json())
    assert restored.items[0].servings == 20
    assert restored.delivery_zone_raw == "عبدون"


def test_owner_decision_actions() -> None:
    dec = OwnerDecision(action="edit", edited_total_jod=30.0, edited_deposit_jod=10.0)
    assert dec.action == "edit"
    with pytest.raises(ValidationError):
        OwnerDecision(action="auto_confirm")  # type: ignore[arg-type]
