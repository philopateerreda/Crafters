"""LangGraph state definition and custom OrderDraft merge reducer for MicroCraft."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, TypedDict

from contracts.schemas import CAKE_INSCRIPTION_NONE, is_valid_customer_name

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
    "zone_id": None,
    "delivery_zone_id": None,
    "delivery_fee_jod": 0.0,
    "delivery_address": None,
    "rejected_zone_query": None,
    "requested_datetime": None,
    "requested_date_raw": None,
    "requested_time_raw": None,
    "customer_name": None,
    "customer_phone": None,
    "cake_inscription": None,
    "allergy_flag": False,
    "allergy_notes": None,
    "allergy_triggers": [],
    "injection_detected": False,
    "discount_request_ignored": False,
    "cancel_requested": False,
    "awaiting_slot": None,
    "last_bot_reply_hash": None,
    "last_bot_reply": None,
    "quantity_explicit": True,
    "customer_confirmed": False,
    "summary_hash": None,
    "last_echoed_summary_hash": None,
    "asked_slots": [],
    "slot_ask_counts": {},
}


def _order_signature(draft: dict[str, Any]) -> str:
    """Canonical digest of order-affecting fields for confirmation invalidation."""
    payload = {
        "items": draft.get("items") or [],
        "fulfillment_method": draft.get("fulfillment_method"),
        "delivery_zone": draft.get("delivery_zone"),
        "zone_id": draft.get("zone_id") or draft.get("delivery_zone_id"),
        "delivery_fee_jod": float(draft.get("delivery_fee_jod") or 0.0),
        "delivery_address": draft.get("delivery_address"),
        "requested_datetime": draft.get("requested_datetime"),
        "requested_date_raw": draft.get("requested_date_raw"),
        "requested_time_raw": draft.get("requested_time_raw"),
        "customer_name": draft.get("customer_name"),
        "cake_inscription": draft.get("cake_inscription"),
        "allergy_flag": bool(draft.get("allergy_flag")),
        "allergy_notes": draft.get("allergy_notes"),
        "allergy_triggers": draft.get("allergy_triggers") or [],
        "quantity_explicit": bool(draft.get("quantity_explicit", True)),
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)


def merge_order_draft(
    left: dict[str, Any] | None,
    right: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """LangGraph custom reducer merging incremental OrderDraft updates without slot amnesia.

    Contract:
    - `right is None`: preserves `left` untouched.
    - `right.get("reset_draft")`: clears the draft to `None`.
    - Non-null fields from `right` merge into `left`; `None` NEVER overwrites existing values.
    - Switching `fulfillment_method` to `"pickup"` clears `delivery_zone`, `zone_id`,
      `delivery_zone_id`, `delivery_address`, `delivery_fee_jod`, and `rejected_zone_query`.
    - `allergy_flag` is sticky `True` once triggered anywhere in the thread.
    - Any mutation to order-affecting fields resets `customer_confirmed = False` and
      invalidates `summary_hash`.
    """
    if right is None:
        return left
    if right.get("reset_draft"):
        return None

    base: dict[str, Any] = {**_ORDER_DRAFT_DEFAULTS, **(left or {})}
    if base.get("zone_id") and not base.get("delivery_zone_id"):
        base["delivery_zone_id"] = base["zone_id"]
    elif base.get("delivery_zone_id") and not base.get("zone_id"):
        base["zone_id"] = base["delivery_zone_id"]

    before_sig = _order_signature(base)
    left_summary_hash = base.get("summary_hash")

    # 1. Fulfillment method & delivery fields (pickup explicitly clears zone + address + fee)
    new_method = right.get("fulfillment_method")
    if new_method in {"delivery", "pickup"}:
        base["fulfillment_method"] = new_method
    if base.get("fulfillment_method") == "pickup":
        base["delivery_zone"] = None
        base["zone_id"] = None
        base["delivery_zone_id"] = None
        base["delivery_address"] = None
        base["delivery_fee_jod"] = 0.0
        base["rejected_zone_query"] = None
    else:
        for field in ("delivery_zone", "zone_id", "delivery_zone_id", "delivery_address"):
            val = right.get(field)
            if val is not None and str(val).strip() != "":
                base[field] = val
        if right.get("zone_id") and str(right["zone_id"]).strip():
            base["delivery_zone_id"] = right["zone_id"]
        elif right.get("delivery_zone_id") and str(right["delivery_zone_id"]).strip():
            base["zone_id"] = right["delivery_zone_id"]

        if "delivery_fee_jod" in right and right["delivery_fee_jod"] is not None:
            has_zone_update = bool(
                (right.get("delivery_zone") and str(right["delivery_zone"]).strip())
                or (right.get("zone_id") and str(right["zone_id"]).strip())
                or (right.get("delivery_zone_id") and str(right["delivery_zone_id"]).strip())
            )
            fee_val = float(right["delivery_fee_jod"])
            if has_zone_update or fee_val > 0.0:
                base["delivery_fee_jod"] = fee_val

        if right.get("clear_rejected_zone_query") or (
            right.get("delivery_zone")
            and str(right["delivery_zone"]).strip()
            and not right.get("rejected_zone_query")
        ):
            base["rejected_zone_query"] = None
        elif right.get("rejected_zone_query") and str(right["rejected_zone_query"]).strip():
            base["rejected_zone_query"] = str(right["rejected_zone_query"]).strip()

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

    if right.get("clear_ambiguous_item"):
        base["ambiguous_item_query"] = None
        base["ambiguous_candidates"] = []
    if right.get("ambiguous_item_query") and right.get("ambiguous_candidates"):
        base["ambiguous_item_query"] = right["ambiguous_item_query"]
        base["ambiguous_candidates"] = list(right["ambiguous_candidates"])
    elif right.get("ambiguous_candidates"):
        base["ambiguous_candidates"] = list(right["ambiguous_candidates"])
    if base.get("ambiguous_item_query") and not base.get("ambiguous_candidates"):
        base["ambiguous_item_query"] = None

    if right.get("clear_awaiting_slot"):
        base["awaiting_slot"] = None
    if right.get("clear_requested_datetime"):
        base["requested_datetime"] = None

    # 3. Cake inscription (sync with custom cake items)
    if right.get("cake_inscription") is not None and str(right["cake_inscription"]).strip() != "":
        base["cake_inscription"] = str(right["cake_inscription"]).strip()
    elif not base.get("cake_inscription"):
        for it in base.get("items") or []:
            ci = str(it.get("custom_inscription") or "").strip()
            if ci:
                base["cake_inscription"] = ci
                break
    if base.get("cake_inscription"):
        synced_items: list[dict[str, Any]] = []
        for it in base.get("items") or []:
            item_copy = dict(it)
            sku_upper = str(item_copy.get("sku") or "").upper()
            if item_copy.get("is_custom_cake") or sku_upper.startswith("CAKE-"):
                item_copy["custom_inscription"] = (
                    None
                    if base["cake_inscription"] == CAKE_INSCRIPTION_NONE
                    else base["cake_inscription"]
                )
            synced_items.append(item_copy)
        base["items"] = synced_items

    # 4. Non-null scalar fields (None never overwrites collected slots)
    new_name = right.get("customer_name")
    if new_name is not None and str(new_name).strip() != "":
        cand_name = str(new_name).strip()
        if is_valid_customer_name(cand_name) or not is_valid_customer_name(base.get("customer_name")):
            base["customer_name"] = cand_name

    for field in (
        "requested_datetime",
        "requested_date_raw",
        "requested_time_raw",
        "customer_phone",
        "awaiting_slot",
        "last_bot_reply_hash",
        "last_bot_reply",
        "last_echoed_summary_hash",
    ):
        val = right.get(field)
        if val is not None and str(val).strip() != "":
            base[field] = val

    if "quantity_explicit" in right and right["quantity_explicit"] is not None:
        base["quantity_explicit"] = bool(right["quantity_explicit"])

    # 5. Sticky allergy, cancel & security flags + merged notes/triggers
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
    base["cancel_requested"] = bool(base.get("cancel_requested")) or bool(
        right.get("cancel_requested")
    )
    new_allergy_notes = right.get("allergy_notes")
    if new_allergy_notes is not None and str(new_allergy_notes).strip():
        old_notes = str(base.get("allergy_notes") or "").strip()
        cand_notes = str(new_allergy_notes).strip()
        if not old_notes:
            base["allergy_notes"] = cand_notes
        elif cand_notes not in old_notes:
            base["allergy_notes"] = f"{old_notes}؛ {cand_notes}"

    # 6. Asked slots & ask counts (idempotent across LangGraph reducer passes)
    counts: dict[str, int] = {
        str(k): int(v) for k, v in (base.get("slot_ask_counts") or {}).items()
    }
    for k, v in (right.get("slot_ask_counts") or {}).items():
        ks = str(k)
        counts[ks] = max(counts.get(ks, 0), int(v))

    asked = list(base.get("asked_slots") or [])
    right_asked = right.get("asked_slots")
    if isinstance(right_asked, list) and len(right_asked) > len(asked):
        asked = list(right_asked)

    rec_slot = right.get("record_asked_slot")
    if rec_slot and str(rec_slot).strip():
        s_key = str(rec_slot).strip()
        asked = [*asked, s_key][-30:]
        counts[s_key] = counts.get(s_key, 0) + 1

    base["asked_slots"] = asked
    base["slot_ask_counts"] = counts

    # 7. Confirmation invalidation on order-affecting mutations
    after_sig = _order_signature(base)
    mutated = bool(left) and (after_sig != before_sig)
    if mutated:
        base["customer_confirmed"] = False
        if right.get("summary_hash") and right.get("summary_hash") != left_summary_hash:
            base["summary_hash"] = right["summary_hash"]
        else:
            base["summary_hash"] = None
    else:
        if "customer_confirmed" in right and right["customer_confirmed"] is not None:
            base["customer_confirmed"] = bool(right["customer_confirmed"])
        if right.get("clear_confirmation"):
            base["customer_confirmed"] = False
            base["summary_hash"] = None
        if right.get("summary_hash"):
            base["summary_hash"] = right["summary_hash"]

    for cmd_key in (
        "clear_items",
        "replace_items",
        "clear_awaiting_slot",
        "clear_rejected_zone_query",
        "clear_requested_datetime",
        "clear_confirmation",
        "record_asked_slot",
        "reset_draft",
    ):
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
