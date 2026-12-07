"""LangGraph state definition for MicroCraft."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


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

    chat_history: Annotated[list[dict[str, str]], operator.add]
    trace_events: Annotated[list[dict[str, Any]], operator.add]
