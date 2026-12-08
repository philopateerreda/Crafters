"""LangGraph state definition and custom OrderDraft merge reducer for MicroCraft."""

from __future__ import annotations

import hashlib
from typing import Annotated, Any, TypedDict

CHAT_HISTORY_LIMIT = 20
TRACE_EVENTS_LIMIT = 50


def _bounded_add(limit: int):
    """LangGraph reducer: append then keep only the newest `limit` entries."""

    def reducer(left: list[Any] | None, right: list[Any] | None) -> list[Any]:
        return (list(left or []) + list(right or []))[-limit:]

    return reducer


def compute_reply_hash(text: str) -> str:
    """Deterministic SHA-256 digest of a normalized assistant reply for anti-repetition."""
    norm = " ".join((text or "").strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16] if norm else ""


_ORDER_DRAFT_DEFAULTS: dict[str, Any] = {
    "items": [],
    "ambiguous_item_query": None,
    "ambiguous_candidates": [],
    "fulfillment_method": None,
    "delivery_zone": None,
    "delivery_zone_id": None,
    "delivery_address": None,
    "requested_datetime": None,
    "requested_date_raw": None,
    "requested_time_raw": None,
    "customer_name": None,
    "customer_phone": None,
    "allergy_flag": False,
    "allergy_notes": None,
    "allergy_triggers": [],
    "injection_detected": False,
    "discount_request_ignored": False,
    "awaiting_slot": None,
    "last_bot_reply_hash": None,
    "last_bot_reply": None,
    "quantity_explicit": True,
}


def merge_order_draft(
    left: dict[str, Any] | None,
    right: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """LangGraph custom reducer merging incremental OrderDraft updates without slot amnesia.

    Contract:
    - `right is None`: preserves `left` untouched.
    - `right.get("reset_draft")`: clears the draft to `None`.
    - Non-null fields from `right` merge into `left`; `None` NEVER overwrites existing values.
    - Switching `fulfillment_method` to `"pickup"` clears `delivery_zone`, `delivery_zone_id`,
      and `delivery_address`.
    - `allergy_flag` is sticky `True` once triggered anywhere in the thread.
    - Confirmed `items` merge by `sku` (updating targeted item/quantity on self-correction) or
      replace cleanly when `replace_items=True`.
    """
    if right is None:
        return left
    if right.get("reset_draft"):
        return None

    base: dict[str, Any] = {**_ORDER_DRAFT_DEFAULTS, **(left or {})}

    # 1. Fulfillment method & delivery fields (pickup explicitly clears zone + address)
    new_method = right.get("fulfillment_method")
    if new_method in {"delivery", "pickup"}:
        base["fulfillment_method"] = new_method
    if base.get("fulfillment_method") == "pickup":
        base["delivery_zone"] = None
        base["delivery_zone_id"] = None
        base["delivery_address"] = None
    else:
        for field in ("delivery_zone", "delivery_zone_id", "delivery_address"):
            val = right.get(field)
            if val is not None and str(val).strip() != "":
                base[field] = val

    # 2. Items & ambiguous item tracking
    if right.get("clear_items"):
        base["items"] = []
    elif right.get("items"):
        incoming_items = [dict(it) for it in right["items"] if isinstance(it, dict)]
        if right.get("replace_items"):
            base["items"] = incoming_items
        else:
            merged_items: list[dict[str, Any]] = [dict(it) for it in (base.get("items") or [])]
            idx_by_sku = {str(it.get("sku")): idx for idx, it in enumerate(merged_items) if it.get("sku")}
            for inc in incoming_items:
                sku = str(inc.get("sku") or "")
                if sku and sku in idx_by_sku:
                    cur = dict(merged_items[idx_by_sku[sku]])
                    for k, v in inc.items():
                        if v is not None and (not isinstance(v, list) or len(v) > 0 or k not in cur):
                            cur[k] = v
                    merged_items[idx_by_sku[sku]] = cur
                else:
                    merged_items.append(inc)
                    if sku:
                        idx_by_sku[sku] = len(merged_items) - 1
            base["items"] = merged_items
        # Confirmed catalog item resolves prior ambiguous query unless explicitly kept
        if not right.get("ambiguous_item_query"):
            base["ambiguous_item_query"] = None
            base["ambiguous_candidates"] = []

    if right.get("ambiguous_item_query"):
        base["ambiguous_item_query"] = right["ambiguous_item_query"]
    if right.get("ambiguous_candidates"):
        base["ambiguous_candidates"] = list(right["ambiguous_candidates"])

    if right.get("clear_awaiting_slot"):
        base["awaiting_slot"] = None

    # 3. Non-null scalar fields (None never overwrites collected slots)
    for field in (
        "requested_datetime",
        "requested_date_raw",
        "requested_time_raw",
        "customer_name",
        "customer_phone",
        "awaiting_slot",
        "last_bot_reply_hash",
        "last_bot_reply",
    ):
        val = right.get(field)
        if val is not None and str(val).strip() != "":
            base[field] = val

    if "quantity_explicit" in right and right["quantity_explicit"] is not None:
        base["quantity_explicit"] = bool(right["quantity_explicit"])

    # 4. Sticky allergy & security flags + merged notes/triggers
    base["allergy_flag"] = bool(base.get("allergy_flag")) or bool(right.get("allergy_flag"))
    merged_triggers = list(
        dict.fromkeys([*(base.get("allergy_triggers") or []), *(right.get("allergy_triggers") or [])])
    )
    if merged_triggers:
        base["allergy_triggers"] = merged_triggers
    base["injection_detected"] = bool(base.get("injection_detected")) or bool(
        right.get("injection_detected")
    )
    base["discount_request_ignored"] = bool(base.get("discount_request_ignored")) or bool(
        right.get("discount_request_ignored")
    )
    new_allergy_notes = right.get("allergy_notes")
    if new_allergy_notes is not None and str(new_allergy_notes).strip():
        old_notes = str(base.get("allergy_notes") or "").strip()
        cand_notes = str(new_allergy_notes).strip()
        if not old_notes:
            base["allergy_notes"] = cand_notes
        elif cand_notes not in old_notes:
            base["allergy_notes"] = f"{old_notes}؛ {cand_notes}"

    for cmd_key in ("clear_items", "replace_items", "clear_awaiting_slot", "reset_draft"):
        base.pop(cmd_key, None)
    return base


class MicroCraftState(TypedDict, total=False):
    """Durable checkpointed state passed through MicroCraft's LangGraph StateGraph."""

    thread_id: str
    run_id: str
    turn_count: int
    channel: str
    chat_id: str | None
    is_owner: bool
    message_kind: str
    customer_phone: str
    customer_name: str
    raw_input_text: str
    audio_filename: str | None
    audio_bytes_b64: str | None
    transcript_hint: str | None
    stt_provider_override: str | None

    stt_result: dict[str, Any] | None
    triage_result: dict[str, Any] | None
    policy_decision: dict[str, Any] | None
    extraction_result: dict[str, Any] | None
    pending_clarification_state: dict[str, Any] | None
    order_draft: Annotated[dict[str, Any] | None, merge_order_draft]

    clarification_needed: bool
    execution_path: str
    customer_reply: str

    matched_lines: list[dict[str, Any]]
    unmatched_queries: list[str]
    delivery_zone: dict[str, Any] | None
    pricing: dict[str, Any] | None
    inventory_check: dict[str, Any] | None
    oven_slot: dict[str, Any] | None
    existing_order: dict[str, Any] | None
    procurement_items: list[dict[str, Any]]

    approval_card: dict[str, Any] | None
    hitl_dispatched: bool
    owner_decision: dict[str, Any] | None

    order_record: dict[str, Any] | None
    calendar_booking: dict[str, Any] | None
    invoice_result: dict[str, Any] | None
    whatsapp_dispatches: list[dict[str, Any]]
    audit_hashes: list[str]

    # Phase B Agent Subgraph State
    active_plan_id: str | None
    agent_plan: dict[str, Any] | None
    evidence_bundle: dict[str, Any] | None
    dry_run_report: dict[str, Any] | None
    verification_report: dict[str, Any] | None
    planner_mode: str | None
    active_phases: list[str]
    multi_intent_summary: str | None
    simulate_crash_after_effect: str | None

    chat_history: Annotated[list[dict[str, str]], _bounded_add(CHAT_HISTORY_LIMIT)]
    trace_events: Annotated[list[dict[str, Any]], _bounded_add(TRACE_EVENTS_LIMIT)]
