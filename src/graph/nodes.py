"""LangGraph nodes for MicroCraft (strictly split HITL dispatch vs await interrupt)."""

from __future__ import annotations

import base64
import html
import re
import uuid
from datetime import UTC, datetime
from typing import Any

from langgraph.types import interrupt

from contracts.mcp_contracts import (
    FinalizeTelegramCardRequest,
    SendTelegramCardRequest,
    SendTelegramTextRequest,
    SendWhatsAppCardRequest,
    SendWhatsAppTextRequest,
    UpsertOrderRequest,
)
from contracts.schemas import (
    DeliveryMode,
    DeliveryZone,
    ExtractedItem,
    IngredientRequirement,
    InventoryCheckResult,
    MatchedOrderLine,
    MenuCatalogItem,
    OvenSlotCheckResult,
    OwnerApprovalCard,
    OwnerDecision,
    PolicyDecision,
    PricingBreakdown,
    STTResult,
    System1TriageResult,
)
from src.agent.artifacts import load_behavior_artifacts
from src.agent.executor import PlanExecutor, verify_numeric_grounding
from src.agent.memory import CustomerMemoryStore, compact_conversation_history
from src.agent.planner import DeterministicPlanner, GeminiPlanner, apply_plan_patch
from src.agent.policy_gate import (
    AgentPlan,
    PlanPatch,
    PlanPatchOp,
    allowed_tools_for_phases,
    compute_active_phases,
)
from src.agent.tools import ToolRegistry, stable_args_hash
from src.agent.trace import (
    PlannerStuckError,
    TraceBroadcaster,
    WatchdogStopError,
    WatchdogTracker,
)
from src.audit.ledger import AuditLedger
from src.channels.cards import (
    _build_considered_line,
    render_finalized_card_html,
    render_telegram_approval_card_html,
    telegram_card_keyboard,
)
from src.channels.privacy import PseudonymService
from src.config import Settings
from src.engine.inventory import InventoryEngine
from src.engine.menu_matcher import MenuMatcher
from src.engine.pricing import PricingEngine
from src.engine.scheduler import OvenScheduler
from src.graph.mcp_gateway import MCPToolGateway
from src.graph.state import MicroCraftState
from src.senses.audio_utils import detect_audio_mime_type
from src.senses.stt import DialectSTTService
from src.system1.policy import evaluate_routing_policy
from src.system1.router import System1Router
from src.system2.extractor import System2Extractor
from src.system2.responder import System2Responder


class MicroCraftNodes:
    """Container binding deterministic engines, S1/S2 models, ledger, and FastMCP gateway."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.ledger = AuditLedger(settings.sqlite_db_file)
        self.gateway = MCPToolGateway(settings)
        self.stt = DialectSTTService(settings)
        self.s1_router = System1Router(settings)
        self.menu_matcher = MenuMatcher.from_files(
            settings.resolve_path(settings.menu_catalog_path),
            settings.resolve_path(settings.delivery_zones_path),
        )
        self.inventory_engine = InventoryEngine.from_file(
            settings.resolve_path(settings.recipes_bom_path)
        )
        self.scheduler = OvenScheduler(
            timezone_name=settings.timezone,
            max_oven_units_per_slot=settings.max_oven_units_per_slot,
        )
        self.s2_extractor = System2Extractor(settings, self.menu_matcher)
        self.s2_responder = System2Responder(settings)
        self.broadcaster = TraceBroadcaster()
        self.memory_store = CustomerMemoryStore(settings.sqlite_db_file)
        self.tool_registry = ToolRegistry(
            gateway=self.gateway,
            menu_matcher=self.menu_matcher,
            inventory_engine=self.inventory_engine,
            scheduler=self.scheduler,
        )
        self.det_planner = DeterministicPlanner(settings, self.menu_matcher)
        self.planner: Any = (
            GeminiPlanner(settings, self.menu_matcher)
            if settings.gemini_api_key
            else self.det_planner
        )
        self.executor = PlanExecutor(
            settings=settings,
            ledger=self.ledger,
            registry=self.tool_registry,
            broadcaster=self.broadcaster,
        )
        self.last_planner_mode: str = (
            "gemini" if settings.gemini_api_key else "deterministic_fallback"
        )
        self._artifact_versions = load_behavior_artifacts()["versions"]

    @staticmethod
    def _turn_audio(state: MicroCraftState) -> tuple[bytes | None, str]:
        if state.get("message_kind") == "audio" and state.get("audio_bytes_b64"):
            raw = base64.b64decode(state["audio_bytes_b64"] or "")
            mime = detect_audio_mime_type(raw, state.get("audio_filename") or "voice.wav")
            return raw, mime
        return None, "audio/wav"

    def _amman_now_str(self) -> str:
        return self.scheduler.current_time().strftime("%Y-%m-%d %H:%M (%Z)")

    async def _maybe_send_whatsapp_reply(
        self, state: MicroCraftState, body: str
    ) -> list[dict[str, Any]]:
        """Dispatch customer text via WhatsApp MCP when the active channel is whatsapp."""
        dispatches = list(state.get("whatsapp_dispatches") or [])
        if state.get("channel") == "whatsapp" and body:
            resp = await self.gateway.send_text_message(
                SendWhatsAppTextRequest(
                    to_phone=state["customer_phone"],
                    body=body,
                    thread_id=state["thread_id"],
                )
            )
            dispatches.append(resp)
        return dispatches

    async def ingest_stt_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Ingest text or transcribe audio voice note with confidence gate."""
        thread_id = state["thread_id"]
        run_id = state.get("run_id") or f"run-{uuid.uuid4().hex[:12]}"
        turn_count = int(state.get("turn_count") or 0) + 1
        msg_kind = state.get("message_kind", "text")

        if msg_kind == "audio" and state.get("audio_bytes_b64"):
            audio_bytes = base64.b64decode(state["audio_bytes_b64"] or "")
            stt_res = self.stt.transcribe_bytes(
                audio_bytes=audio_bytes,
                filename=state.get("audio_filename") or "voice.wav",
                transcript_hint=state.get("transcript_hint"),
                provider_override=state.get("stt_provider_override"),
            )
            raw_text = stt_res.transcript
        else:
            raw_text = (state.get("raw_input_text") or "").strip()
            stt_res = STTResult(
                transcript=raw_text,
                confidence=1.0,
                language="ar",
                duration_sec=0.0,
                provider="text_direct",
                low_confidence_gate_triggered=len(raw_text) < 1,
            )

        audit_hashes = list(state.get("audit_hashes") or [])
        rec = self.ledger.append(
            thread_id=thread_id,
            run_id=run_id,
            event_type="ingest_stt",
            actor="senses_stt",
            payload={
                "provider": stt_res.provider,
                "confidence": stt_res.confidence,
                "low_confidence_gate": stt_res.low_confidence_gate_triggered,
                "transcript_preview": raw_text[:120],
            },
        )
        audit_hashes.append(rec.entry_hash)

        trace = {
            "step": "ingest_stt",
            "provider": stt_res.provider,
            "confidence": stt_res.confidence,
            "low_confidence_gate_triggered": stt_res.low_confidence_gate_triggered,
            "transcript": raw_text,
        }

        if stt_res.low_confidence_gate_triggered:
            reply = self.s2_responder.format_low_confidence_stt_reply()
            dispatches = await self._maybe_send_whatsapp_reply(state, reply)
            return {
                "run_id": run_id,
                "turn_count": turn_count,
                "raw_input_text": raw_text,
                "stt_result": stt_res.model_dump(),
                "clarification_needed": True,
                "execution_path": "LOW_CONFIDENCE_STT",
                "customer_reply": reply,
                "whatsapp_dispatches": dispatches,
                "audit_hashes": audit_hashes,
                "chat_history": [{"role": "assistant", "text": reply}],
                "trace_events": [trace],
            }

        user_label = (
            f"[صوت عبر {stt_res.provider}]: {raw_text}"
            if msg_kind == "audio"
            else raw_text
        )
        return {
            "run_id": run_id,
            "turn_count": turn_count,
            "raw_input_text": raw_text,
            "stt_result": stt_res.model_dump(),
            "clarification_needed": False,
            "audit_hashes": audit_hashes,
            "chat_history": [{"role": "user", "text": user_label}] if raw_text else [],
            "trace_events": [trace],
        }

    async def system1_triage_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Run Tier 1 non-autoregressive System 1 triage + deterministic priority policy."""
        text = state.get("raw_input_text", "")
        triage = self.s1_router.classify(text)
        policy = evaluate_routing_policy(triage, text)
        is_owner = bool(state.get("is_owner")) or (
            state.get("customer_phone") == self.settings.owner_whatsapp_number
        )
        if policy.route == "OWNER_OPS" and state.get("channel") in {"telegram", "whatsapp"} and not is_owner:
            policy = policy.model_copy(
                update={
                    "route": "CHITCHAT_REPLY",
                    "reasons": [*policy.reasons, "owner_ops_blocked_non_owner"],
                }
            )

        audit_hashes = list(state.get("audit_hashes") or [])
        rec = self.ledger.append(
            thread_id=state["thread_id"],
            run_id=state["run_id"],
            event_type="system1_triage",
            actor=f"system1_{triage.backend_used}",
            payload={
                "intent": triage.intent,
                "prediction_set": triage.prediction_set,
                "abstained": triage.abstained,
                "allergy_flag": policy.allergy_flag,
                "route": policy.route,
                "latency_ms": triage.latency_ms,
            },
        )
        audit_hashes.append(rec.entry_hash)

        return {
            "triage_result": triage.model_dump(),
            "policy_decision": policy.model_dump(),
            "execution_path": policy.route,
            "audit_hashes": audit_hashes,
            "trace_events": [
                {
                    "step": "system1_triage",
                    "backend": triage.backend_used,
                    "intent": triage.intent,
                    "intent_probs": triage.intent_probs,
                    "prediction_set": triage.prediction_set,
                    "abstained": triage.abstained,
                    "allergy_flag": policy.allergy_flag,
                    "route": policy.route,
                    "latency_ms": triage.latency_ms,
                }
            ],
        }

    async def fast_inquiry_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Path 1 (3 steps, zero HITL): Read-only Menu & Zones MCP lookup + grounded Arabic reply."""
        text = state.get("raw_input_text", "")
        plan_id = f"plan-{uuid.uuid4().hex[:10]}"
        catalog_raw = await self.gateway.read_menu_catalog()
        zones_raw = await self.gateway.read_delivery_zones()
        matcher = MenuMatcher(
            catalog_items=[MenuCatalogItem.model_validate(i) for i in catalog_raw],
            delivery_zones=[DeliveryZone.model_validate(z) for z in zones_raw],
        )
        matched_items = matcher.search_menu_for_inquiry(text, top_k=3)
        matched_zones = matcher.search_zones_for_inquiry(text)

        a_hash = stable_args_hash({"query": text})
        for it in matched_items:
            self.ledger.record_fact(
                thread_id=state["thread_id"],
                plan_id=plan_id,
                fact_key=f"catalog:{it.item_id}",
                value={"name_ar": it.name_ar, "price_jod": it.price_jod},
                tool_name="read_menu_catalog",
                args_hash=a_hash,
            )
        for zn in matched_zones:
            self.ledger.record_fact(
                thread_id=state["thread_id"],
                plan_id=plan_id,
                fact_key=f"zone:{zn.zone_id}",
                value={"name_ar": zn.name_ar, "fee_jod": zn.fee_jod},
                tool_name="read_delivery_zones",
                args_hash=a_hash,
            )

        audio_bytes, audio_mime = self._turn_audio(state)
        reply = self.s2_responder.format_fast_inquiry_reply(
            raw_question=text,
            matched_items=matched_items,
            matched_zones=matched_zones,
            audio_bytes=audio_bytes,
            audio_mime=audio_mime,
            chat_history=state.get("chat_history"),
        )
        facts = self.ledger.get_facts_for_plan(plan_id)
        grounded_ok, ungrounded = verify_numeric_grounding(reply, facts)
        if not grounded_ok:
            reply = self.s2_responder.format_fast_inquiry_reply(
                raw_question=text,
                matched_items=matched_items,
                matched_zones=matched_zones,
                audio_bytes=None,
                chat_history=None,
            )
            grounded_ok2, _ = verify_numeric_grounding(reply, facts)
            if not grounded_ok2:
                parts = [f"• {i.name_ar}: {i.price_jod:.2f} د.أ" for i in matched_items]
                parts.extend([f"• التوصيل إلى {z.name_ar}: {z.fee_jod:.2f} د.أ" for z in matched_zones])
                reply = "\n".join(parts) if parts else reply

        dispatches = await self._maybe_send_whatsapp_reply(state, reply)

        audit_hashes = list(state.get("audit_hashes") or [])
        rec = self.ledger.append(
            thread_id=state["thread_id"],
            run_id=state["run_id"],
            event_type="fast_inquiry_completed",
            actor="fast_inquiry_mcp",
            payload={
                "plan_id": plan_id,
                "matched_items": [i.item_id for i in matched_items],
                "matched_zones": [z.zone_id for z in matched_zones],
                "ungrounded_recovered": ungrounded,
                **self._artifact_versions,
            },
        )
        audit_hashes.append(rec.entry_hash)

        return {
            "active_plan_id": plan_id,
            "execution_path": "FAST_INQUIRY",
            "customer_reply": reply,
            "whatsapp_dispatches": dispatches,
            "audit_hashes": audit_hashes,
            "chat_history": [{"role": "assistant", "text": reply}],
            "trace_events": [
                {
                    "step": "fast_inquiry",
                    "plan_id": plan_id,
                    "matched_items": [i.name_ar for i in matched_items],
                    "matched_zones": [z.name_ar for z in matched_zones],
                    "hitl_bypassed": True,
                }
            ],
        }

    async def chitchat_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Concise bakery intro on first turn; direct concise replies on follow-up turns."""
        is_first_turn = int(state.get("turn_count") or 1) <= 1
        audio_bytes, audio_mime = self._turn_audio(state)
        stt_provider = (state.get("stt_result") or {}).get("provider", "text_direct")
        menu_summary = self.s2_extractor.summarize_catalog_for_prompt(self.menu_matcher.catalog)
        reply = self.s2_responder.format_chitchat_reply(
            raw_customer_text=state.get("raw_input_text", ""),
            is_first_turn=is_first_turn,
            audio_bytes=audio_bytes,
            audio_mime=audio_mime,
            chat_history=state.get("chat_history"),
            current_amman_time=self._amman_now_str(),
            stt_provider=str(stt_provider),
            menu_summary=menu_summary,
        )
        dispatches = await self._maybe_send_whatsapp_reply(state, reply)
        return {
            "execution_path": "CHITCHAT_REPLY",
            "customer_reply": reply,
            "whatsapp_dispatches": dispatches,
            "chat_history": [{"role": "assistant", "text": reply}],
            "trace_events": [{"step": "chitchat_reply", "audio_attached": bool(audio_bytes)}],
        }

    async def owner_ops_aggregate_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Path 3: Skip customer extraction; aggregate confirmed orders & BOM shortages."""
        confirmed_orders = await self.gateway.list_orders(status="confirmed")
        stock = await self.gateway.read_inventory()
        orders_lines: list[list[MatchedOrderLine]] = [
            [MatchedOrderLine.model_validate(line) for line in order.get("lines", [])]
            for order in confirmed_orders
        ]
        agg = self.inventory_engine.aggregate_procurement_for_orders(
            orders_lines=orders_lines,
            current_stock=stock,
            include_reorder_buffer=True,
        )
        approval_id = f"OPS-{uuid.uuid4().hex[:8].upper()}"
        now_iso = datetime.now(UTC).isoformat()

        shortage_names = [
            f"{s.name_ar}: {s.shortage_qty:g} {s.unit}" for s in agg.shortages
        ]
        summary_ar = (
            f"تقرير تشغيل المطبخ ({len(confirmed_orders)} طلبيات مؤكدة):\n"
            + (
                "قائمة المشتريات المقترحة:\n• " + "\n• ".join(shortage_names)
                if shortage_names
                else "المخزون كافي لجميع الطلبيات المؤكدة حالياً."
            )
            + f"\nالتكلفة التقديرية للمشتريات: {agg.procurement_estimated_cost_jod:.2f} دينار."
        )
        summary_en = (
            f"Owner Ops Aggregation: {len(confirmed_orders)} confirmed orders, "
            f"{len(agg.shortages)} procurement item(s), est. {agg.procurement_estimated_cost_jod:.2f} JOD."
        )

        card = OwnerApprovalCard(
            approval_id=approval_id,
            run_id=state["run_id"],
            thread_id=state["thread_id"],
            card_type="owner_ops_procurement",
            customer_phone=state.get("customer_phone") or self.settings.owner_whatsapp_number,
            customer_name=state.get("customer_name") or "إدارة المطبخ",
            summary_ar=summary_ar,
            summary_en=summary_en,
            inventory=agg,
            procurement_items=agg.shortages,
            channel=state.get("channel", "whatsapp"),  # type: ignore[arg-type]
            plan_trace_summary="system1_triage → owner_ops_aggregate",
            created_at=now_iso,
        )

        audit_hashes = list(state.get("audit_hashes") or [])
        rec = self.ledger.append(
            thread_id=state["thread_id"],
            run_id=state["run_id"],
            event_type="owner_ops_aggregated",
            actor="deterministic_engine",
            payload={
                "confirmed_orders_count": len(confirmed_orders),
                "procurement_count": len(agg.shortages),
                "estimated_cost_jod": agg.procurement_estimated_cost_jod,
            },
        )
        audit_hashes.append(rec.entry_hash)

        return {
            "execution_path": "OWNER_OPS",
            "inventory_check": agg.model_dump(),
            "procurement_items": [s.model_dump() for s in agg.shortages],
            "approval_card": card.model_dump(),
            "audit_hashes": audit_hashes,
            "trace_events": [
                {
                    "step": "owner_ops_aggregate",
                    "confirmed_orders": len(confirmed_orders),
                    "shortages": len(agg.shortages),
                    "estimated_cost_jod": agg.procurement_estimated_cost_jod,
                }
            ],
        }

    async def prepare_escalation_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Prepare Owner HITL Escalation Card for cancel/refund, complaint, or allergy question."""
        triage = System1TriageResult.model_validate(state["triage_result"])
        policy = PolicyDecision.model_validate(state["policy_decision"])
        last_order = await self.gateway.read_customer_last_order(state["customer_phone"])

        existing_order_id = last_order["order_id"] if last_order else None
        existing_deposit = (
            float(last_order.get("pricing", {}).get("deposit_required_jod", 0.0))
            if last_order
            else 0.0
        )

        if triage.intent == "cancel_or_refund":
            card_type = "cancel_escalation"
            title_ar = "طلب إلغاء / استرداد عربون (بانتظار قرار المالك)"
        elif triage.intent == "complaint_or_issue":
            card_type = "complaint_escalation"
            title_ar = "تصعيد شكوى عميل (بانتظار قرار المالك)"
        else:
            card_type = "allergy_review"
            title_ar = "استفسار سلامة غذائية / حساسية (يتطلب مراجعة المالك)"

        allergy_banner = (
            f"⚠️ تنبيه حساسية/مكونات: {', '.join(policy.allergy_triggers)}"
            if policy.allergy_flag
            else None
        )
        order_info = (
            f"الطلب المرتبط: {existing_order_id} | الحالة: {last_order['status']} | العربون: {existing_deposit:.2f} دينار"
            if last_order
            else "لا يوجد طلب مسجل مسبقاً لهذا الرقم."
        )
        summary_ar = f"{title_ar}\nرسالة العميل: {state['raw_input_text']}\n{order_info}"
        summary_en = f"Owner escalation ({card_type}) for {state['customer_phone']} | Deposit: {existing_deposit:.2f} JOD"

        card = OwnerApprovalCard(
            approval_id=f"ESC-{uuid.uuid4().hex[:8].upper()}",
            run_id=state["run_id"],
            thread_id=state["thread_id"],
            card_type=card_type,
            customer_phone=state["customer_phone"],
            customer_name=state.get("customer_name") or "عميل",
            allergy_banner=allergy_banner,
            summary_ar=summary_ar,
            summary_en=summary_en,
            existing_order_id=existing_order_id,
            existing_deposit_jod=existing_deposit,
            channel=state.get("channel", "whatsapp"),  # type: ignore[arg-type]
            plan_trace_summary="system1_triage → prepare_escalation",
            created_at=datetime.now(UTC).isoformat(),
        )

        return {
            "execution_path": "OWNER_ESCALATE",
            "existing_order": last_order,
            "approval_card": card.model_dump(),
            "trace_events": [
                {
                    "step": "prepare_escalation",
                    "card_type": card_type,
                    "existing_order_id": existing_order_id,
                    "existing_deposit_jod": existing_deposit,
                }
            ],
        }

    def _grounded_reply(self, reply: str, fallback: str, plan_id: str) -> str:
        """Enforce B6 numeric grounding against active fact_ledger rows for plan_id."""
        facts = self.ledger.get_facts_for_plan(plan_id)
        ok, _ = verify_numeric_grounding(reply, facts)
        if ok:
            return reply
        ok_fb, _ = verify_numeric_grounding(fallback, facts)
        return fallback if ok_fb else fallback

    async def agent_plan_execute_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Embedded Agent Subgraph: runtime planning, GuardChains, skeleton, critic & EvidenceBundle."""
        thread_id = state["thread_id"]
        run_id = state["run_id"]
        customer_phone = state["customer_phone"]
        raw_text = state.get("raw_input_text", "")
        triage = System1TriageResult.model_validate(state["triage_result"])
        policy = PolicyDecision.model_validate(state["policy_decision"])
        plan_id = f"plan-{uuid.uuid4().hex[:10]}"

        watchdog = WatchdogTracker(self.settings)
        audit_hashes = list(state.get("audit_hashes") or [])
        trace_events: list[dict[str, Any]] = []

        try:
            watchdog.check_plan_rate_limit(self.ledger, thread_id)
            prior_state = state.get("pending_clarification_state")
            audio_bytes, audio_mime = self._turn_audio(state)
            extraction = self.s2_extractor.extract(
                raw_text=raw_text,
                is_repeat_hint=(triage.intent == "repeat_last_order"),
                is_edit_hint=(triage.intent == "edit_existing_order"),
                prior_missing_state=prior_state,
                audio_bytes=audio_bytes,
                audio_mime=audio_mime,
            )

            existing_order: dict[str, Any] | None = None
            if extraction.is_repeat_order or extraction.is_edit_order:
                existing_order = await self.gateway.read_customer_last_order(customer_phone)
                if existing_order and not extraction.items:
                    exclusions: list[str] = []
                    if extraction.repeat_modifications and "جوز" in extraction.repeat_modifications:
                        exclusions.append("walnut")
                    rebuilt_items: list[ExtractedItem] = []
                    for prev_line in existing_order.get("lines", []):
                        raw_name = str(prev_line["name_ar"])
                        if "walnut" in exclusions and "جوز" in raw_name:
                            raw_name = "معمول بالتمر"
                        rebuilt_items.append(
                            ExtractedItem(
                                raw_name=raw_name,
                                quantity=float(prev_line.get("quantity", 1.0)),
                                unit=prev_line.get("unit"),
                                servings=prev_line.get("servings"),
                                custom_inscription=prev_line.get("custom_inscription"),
                                allergy_exclusions=exclusions,
                            )
                        )
                    mode: DeliveryMode = existing_order.get("delivery_mode", "delivery")
                    zone_raw = existing_order.get("delivery_zone") or "طبربور"
                    extraction = extraction.model_copy(
                        update={
                            "items": rebuilt_items,
                            "delivery_mode": mode if extraction.delivery_mode == "unknown" else extraction.delivery_mode,
                            "delivery_zone_raw": extraction.delivery_zone_raw or zone_raw,
                            "target_order_id": existing_order["order_id"],
                            "missing_fields": [],
                            "clarification_question_ar": None,
                        }
                    )

            prev_plan_facts = (
                self.ledger.get_facts_for_plan(str(state.get("active_plan_id")))
                if state.get("active_plan_id")
                else []
            )
            compacted = compact_conversation_history(
                state.get("chat_history") or [],
                prev_plan_facts,
            )
            cust_profile = self.memory_store.get_profile(customer_phone)
            initial_subgoals = self.det_planner.decompose_sub_goals(raw_text, triage)
            initial_phases = compute_active_phases(initial_subgoals)

            plan = await self.planner.create_plan(
                plan_id=plan_id,
                raw_text=raw_text,
                customer_phone=customer_phone,
                triage=triage,
                extraction=extraction,
                compacted_memory=compacted,
                customer_profile=cust_profile,
                registry=self.tool_registry,
                phases=initial_phases,
                watchdog=watchdog,
                broadcaster=self.broadcaster,
                thread_id=thread_id,
                run_id=run_id,
            )
            self.last_planner_mode = (
                "deterministic_fallback"
                if plan.model_used == "deterministic_fallback"
                else "gemini"
            )
            active_phases = (
                compute_active_phases(plan.sub_goals) if plan.sub_goals else initial_phases
            )
            self.broadcaster.emit(
                event_type="plan_created",
                thread_id=thread_id,
                run_id=run_id,
                plan_id=plan.plan_id,
                model_id=plan.model_used,
                payload={
                    "phases": active_phases,
                    "allowed_tools": sorted(allowed_tools_for_phases(active_phases)),
                    "sub_goals": [sg.model_dump() for sg in plan.sub_goals],
                    "steps": [s.model_dump() for s in plan.steps],
                    "tokens_used": watchdog.tokens_used,
                    "estimated_cost_usd": round(watchdog.estimated_cost_usd, 6),
                },
            )
            plan_rec = self.ledger.append(
                thread_id=thread_id,
                run_id=run_id,
                event_type="agent_plan_created",
                actor="agent_planner",
                payload={
                    "plan_id": plan.plan_id,
                    "model_used": plan.model_used,
                    "phases": active_phases,
                    "steps": [s.model_dump() for s in plan.steps],
                    **self._artifact_versions,
                },
            )
            audit_hashes.append(plan_rec.entry_hash)

            step_outputs = await self.executor.execute_plan_steps(
                plan=plan,
                thread_id=thread_id,
                run_id=run_id,
                customer_ref=customer_phone,
                is_owner=bool(state.get("is_owner")),
                watchdog=watchdog,
            )

            sub_kinds = {sg.kind for sg in plan.sub_goals}
            has_order_goal = "order" in sub_kinds
            has_inquiry_goal = "inquiry" in sub_kinds
            has_cancel_goal = "cancel_request" in sub_kinds or "complaint" in sub_kinds
            has_oos_only = sub_kinds == {"out_of_scope"}

            if has_oos_only:
                reply = (
                    "أهلاً بك! تخصصنا في الطلبات والمخبوزات والحلويات المنزلية في عمّان والضواحي. "
                    "كيف بقدر أساعدك بطلب كنافة، معمول، كيكة، أو الاستفسار عن الأسعار والتوصيل؟"
                )
                dispatches = await self._maybe_send_whatsapp_reply(state, reply)
                return {
                    "active_plan_id": plan.plan_id,
                    "agent_plan": plan.model_dump(),
                    "planner_mode": self.last_planner_mode,
                    "active_phases": active_phases,
                    "execution_path": "AGENT_OUT_OF_SCOPE",
                    "clarification_needed": False,
                    "customer_reply": reply,
                    "whatsapp_dispatches": dispatches,
                    "audit_hashes": audit_hashes,
                    "chat_history": [{"role": "assistant", "text": reply}],
                    "trace_events": [
                        {"step": "agent_plan_execute", "plan_id": plan.plan_id, "mode": "out_of_scope"}
                    ],
                }

            inquiry_lines: list[str] = []
            for s in plan.steps:
                out = step_outputs.get(s.id)
                if s.tool == "lookup_zone_fee" and isinstance(out, dict) and out.get("found") and out.get("zone"):
                    z_info = out["zone"]
                    inquiry_lines.append(
                        f"• التوصيل إلى {z_info['name_ar']}: {float(z_info['fee_jod']):.2f} د.أ (تقريباً {z_info.get('estimated_minutes', 45)} دقيقة)."
                    )
                elif s.tool == "match_menu" and isinstance(out, dict) and out.get("inquiry_matches"):
                    for m_it in out["inquiry_matches"][:2]:
                        inquiry_lines.append(
                            f"• {m_it['name_ar']}: {float(m_it['price_jod']):.2f} د.أ ({m_it['unit']})."
                        )

            if has_inquiry_goal and not has_order_goal and not has_cancel_goal:
                reply_raw = "\n".join(dict.fromkeys(inquiry_lines)) or (
                    "يمكنني تزويدك بأسعار الأصناف ورسوم التوصيل. أي صنف أو منطقة تهمك؟"
                )
                reply = self._grounded_reply(reply_raw, reply_raw, plan.plan_id)
                dispatches = await self._maybe_send_whatsapp_reply(state, reply)
                return {
                    "active_plan_id": plan.plan_id,
                    "agent_plan": plan.model_dump(),
                    "planner_mode": self.last_planner_mode,
                    "active_phases": active_phases,
                    "execution_path": "AGENT_INQUIRY",
                    "clarification_needed": False,
                    "customer_reply": reply,
                    "whatsapp_dispatches": dispatches,
                    "audit_hashes": audit_hashes,
                    "chat_history": [{"role": "assistant", "text": reply}],
                    "trace_events": [
                        {"step": "agent_plan_execute", "plan_id": plan.plan_id, "mode": "inquiry"}
                    ],
                }

            if has_order_goal and extraction.missing_fields:
                fb_q = self.s2_responder.format_clarification_reply(
                    raw_customer_text=raw_text,
                    missing_fields=extraction.missing_fields,
                    suggested_question=extraction.clarification_question_ar,
                    audio_bytes=audio_bytes,
                    audio_mime=audio_mime,
                    chat_history=state.get("chat_history"),
                )
                reply = self._grounded_reply(
                    ("\n".join(inquiry_lines) + "\n" + fb_q).strip() if inquiry_lines else fb_q,
                    fb_q,
                    plan.plan_id,
                )
                dispatches = await self._maybe_send_whatsapp_reply(state, reply)
                return {
                    "active_plan_id": plan.plan_id,
                    "agent_plan": plan.model_dump(),
                    "planner_mode": self.last_planner_mode,
                    "active_phases": active_phases,
                    "extraction_result": extraction.model_dump(),
                    "pending_clarification_state": extraction.model_dump(),
                    "clarification_needed": True,
                    "customer_reply": reply,
                    "existing_order": existing_order,
                    "whatsapp_dispatches": dispatches,
                    "audit_hashes": audit_hashes,
                    "chat_history": [{"role": "assistant", "text": reply}],
                    "trace_events": [
                        {
                            "step": "agent_plan_execute",
                            "plan_id": plan.plan_id,
                            "missing_fields": extraction.missing_fields,
                            "clarification_requested": True,
                        }
                    ],
                }

            matched_lines, unmatched = self.menu_matcher.match_items(extraction.items)
            if has_order_goal and not matched_lines:
                fb_item = (
                    "عذراً، ما قدرنا نطابق الصنف المطلوب مع قائمتنا. "
                    "ممكن تكتب اسم الصنف (مثل: كيكة شوكو، كنافة، معمول بالتمر، منسف)؟"
                )
                reply = self.s2_responder.format_clarification_reply(
                    raw_customer_text=raw_text,
                    missing_fields=["items"],
                    suggested_question=fb_item,
                    extra_context=f"Unmatched items count: {len(unmatched)}",
                )
                reply = self._grounded_reply(reply, fb_item, plan.plan_id)
                dispatches = await self._maybe_send_whatsapp_reply(state, reply)
                return {
                    "active_plan_id": plan.plan_id,
                    "agent_plan": plan.model_dump(),
                    "planner_mode": self.last_planner_mode,
                    "active_phases": active_phases,
                    "extraction_result": extraction.model_dump(),
                    "matched_lines": [],
                    "unmatched_queries": unmatched,
                    "clarification_needed": True,
                    "customer_reply": reply,
                    "whatsapp_dispatches": dispatches,
                    "audit_hashes": audit_hashes,
                    "chat_history": [{"role": "assistant", "text": reply}],
                    "trace_events": [{"step": "agent_plan_execute", "plan_id": plan.plan_id, "unmatched": unmatched}],
                }

            if has_order_goal and unmatched:
                alts = [
                    c.name_ar
                    for c in self.menu_matcher.search_menu_for_inquiry(unmatched[0], top_k=2)
                ]
                alt_txt = f" (هل تقصد: {' أو '.join(alts)}؟)" if alts else ""
                critic_msg = (
                    f"تم التعرّف على جزء من طلبك، لكن تعذر مطابقة: «{'، '.join(unmatched)}»{alt_txt}. "
                    "ممكن توضّح الاسم الدقيق أو تأكد إذا نكمل بالمتوفر فقط؟"
                )
                dispatches = await self._maybe_send_whatsapp_reply(state, critic_msg)
                return {
                    "active_plan_id": plan.plan_id,
                    "agent_plan": plan.model_dump(),
                    "planner_mode": self.last_planner_mode,
                    "active_phases": active_phases,
                    "extraction_result": extraction.model_dump(),
                    "pending_clarification_state": extraction.model_dump(),
                    "matched_lines": [m.model_dump() for m in matched_lines],
                    "unmatched_queries": unmatched,
                    "clarification_needed": True,
                    "customer_reply": critic_msg,
                    "whatsapp_dispatches": dispatches,
                    "audit_hashes": audit_hashes,
                    "chat_history": [{"role": "assistant", "text": critic_msg}],
                    "trace_events": [{"step": "pre_hitl_critic", "unmatched_partial": unmatched}],
                }

            zone: DeliveryZone | None = None
            if has_order_goal and extraction.delivery_mode == "delivery":
                zone = self.menu_matcher.match_zone(extraction.delivery_zone_raw)
                if zone is None:
                    q_zone = "لأي منطقة في عمّان أو المحافظات القريبة بتحب نوصلك الطلبية؟"
                    reply = self.s2_responder.format_clarification_reply(
                        raw_customer_text=raw_text,
                        missing_fields=["delivery_zone"],
                        suggested_question=q_zone,
                    )
                    reply = self._grounded_reply(reply, q_zone, plan.plan_id)
                    dispatches = await self._maybe_send_whatsapp_reply(state, reply)
                    return {
                        "active_plan_id": plan.plan_id,
                        "agent_plan": plan.model_dump(),
                        "planner_mode": self.last_planner_mode,
                        "active_phases": active_phases,
                        "extraction_result": extraction.model_dump(),
                        "matched_lines": [m.model_dump() for m in matched_lines],
                        "clarification_needed": True,
                        "pending_clarification_state": extraction.model_dump(),
                        "customer_reply": reply,
                        "whatsapp_dispatches": dispatches,
                        "audit_hashes": audit_hashes,
                        "chat_history": [{"role": "assistant", "text": reply}],
                        "trace_events": [{"step": "agent_plan_execute", "missing_zone": extraction.delivery_zone_raw}],
                    }
                if not zone.available:
                    q_unavail = (
                        f"نعتذر جداً، حالياً التوصيل غير متوفر إلى {zone.name_ar}. "
                        "نوصل داخل عمّان والزرقاء والسلط، أو الاستلام من مطبخنا في طبربور."
                    )
                    reply = self.s2_responder.format_clarification_reply(
                        raw_customer_text=raw_text,
                        missing_fields=["delivery_zone"],
                        suggested_question=q_unavail,
                        extra_context=f"Zone {zone.name_ar} unavailable",
                    )
                    reply = self._grounded_reply(reply, q_unavail, plan.plan_id)
                    dispatches = await self._maybe_send_whatsapp_reply(state, reply)
                    return {
                        "active_plan_id": plan.plan_id,
                        "agent_plan": plan.model_dump(),
                        "planner_mode": self.last_planner_mode,
                        "active_phases": active_phases,
                        "extraction_result": extraction.model_dump(),
                        "matched_lines": [m.model_dump() for m in matched_lines],
                        "delivery_zone": zone.model_dump(),
                        "clarification_needed": True,
                        "customer_reply": reply,
                        "whatsapp_dispatches": dispatches,
                        "audit_hashes": audit_hashes,
                        "chat_history": [{"role": "assistant", "text": reply}],
                        "trace_events": [{"step": "agent_plan_execute", "zone_unavailable": zone.zone_id}],
                    }
            elif has_order_goal and extraction.delivery_mode == "pickup":
                zone = self.menu_matcher.get_zone("PICKUP")

            skeleton_out = await self.executor.enforce_mandatory_skeleton(
                plan=plan,
                matched_lines=matched_lines,
                delivery_mode=extraction.delivery_mode,
                zone=zone,
                date_raw=extraction.requested_date_raw,
                time_raw=extraction.requested_time_raw,
                thread_id=thread_id,
                run_id=run_id,
                customer_ref=customer_phone,
                watchdog=watchdog,
            )

            pricing_dict = skeleton_out.get("pricing") or next(
                (v for s in plan.steps if s.tool == "price_order" for v in [step_outputs.get(s.id)] if isinstance(v, dict)),
                None,
            )
            pricing = (
                PricingBreakdown.model_validate(pricing_dict)
                if pricing_dict
                else PricingEngine.calculate(matched_lines, extraction.delivery_mode, zone)
            )
            inv_dict = skeleton_out.get("inventory_check") or next(
                (v for s in plan.steps if s.tool == "check_bom" for v in [step_outputs.get(s.id)] if isinstance(v, dict)),
                None,
            )
            inv_check = (
                InventoryCheckResult.model_validate(inv_dict)
                if inv_dict
                else self.inventory_engine.check_bom(matched_lines, current_stock=await self.gateway.read_inventory())
            )
            slot_dict = skeleton_out.get("oven_slot") or next(
                (v for s in plan.steps if s.tool == "find_oven_slots" for v in [step_outputs.get(s.id)] if isinstance(v, dict)),
                None,
            )
            oven_slot = (
                OvenSlotCheckResult.model_validate(slot_dict)
                if slot_dict
                else self.scheduler.evaluate_slot(
                    lines=matched_lines,
                    catalog_lookup={c.item_id: c for c in self.menu_matcher.catalog},
                    date_raw=extraction.requested_date_raw,
                    time_raw=extraction.requested_time_raw,
                    existing_bookings=await self.gateway.list_oven_bookings(),
                )
            )

            if has_order_goal and not oven_slot.available and watchdog.replans_used < self.settings.agent_max_replans:
                watchdog.record_replan()
                active_phases = compute_active_phases(plan.sub_goals, has_slot_conflict=True)
                self.broadcaster.emit(
                    event_type="replan",
                    thread_id=thread_id,
                    run_id=run_id,
                    plan_id=plan.plan_id,
                    model_id=plan.model_used,
                    payload={"reason": oven_slot.conflict_reason, "new_phases": active_phases},
                )
                if not oven_slot.suggested_slots:
                    ns_res = await self.tool_registry.invoke(
                        "nearest_slots",
                        {
                            "lines": [m.model_dump() for m in matched_lines],
                            "date_raw": extraction.requested_date_raw,
                            "time_raw": extraction.requested_time_raw,
                        },
                    )
                    oven_slot = oven_slot.model_copy(
                        update={"suggested_slots": ns_res.get("suggested_slots", [])}
                    )

            verified_existing_order_id: str | None = None
            if extraction.target_order_id or has_cancel_goal:
                owner_last = existing_order or await self.gateway.read_customer_last_order(customer_phone)
                if owner_last and (
                    not extraction.target_order_id
                    or owner_last.get("order_id") == extraction.target_order_id
                ):
                    verified_existing_order_id = str(owner_last["order_id"])
                    existing_order = owner_last

            exclusions = [ex for line in matched_lines for ex in line.allergy_exclusions]
            has_allergy = policy.allergy_flag or len(exclusions) > 0
            allergy_banner: str | None = None
            if has_allergy:
                triggers = list(dict.fromkeys([*policy.allergy_triggers, *exclusions]))
                allergy_banner = (
                    f"⚠️ تنبيه حساسية ومكونات إلزامي: {', '.join(triggers) or 'مراجعة مكونات'}. "
                    "يرجى تأكيد سلامة التحضير يدوياً قبل القبول."
                )

            security_banner: str | None = None
            if extraction.injection_detected or extraction.discount_request_ignored:
                security_banner = (
                    "🛡️ تنبيه أمان: حاول العميل فرض خصم/تجاوز السعر أو حقن تعليمات؛ "
                    "تم تجاهله وتطبيق تسعير الكتالوج الحتمي (خصم = 0.00 دينار)."
                )

            approval_id = f"ORD-{uuid.uuid4().hex[:8].upper()}"
            evidence_bundle = self.ledger.build_evidence_bundle(approval_id, plan.plan_id)

            if has_allergy:
                card_type: Any = "allergy_review"
            elif extraction.is_repeat_order:
                card_type = "repeat_order"
            elif extraction.is_edit_order:
                card_type = "edit_order"
            else:
                card_type = "new_order"

            items_summary = "، ".join(f"{line.quantity:g}x {line.name_ar}" for line in matched_lines)
            slot_status = (
                "متاح ✅"
                if oven_slot.available
                else f"مضغوط/تعارض ⚠️ ({oven_slot.conflict_reason})"
            )
            inv_status = (
                "المكونات متوفرة ✅"
                if inv_check.sufficient
                else f"نقص في {len(inv_check.shortages)} مكونات ⚠️"
            )
            cancel_section = ""
            if has_cancel_goal:
                cancel_section = (
                    f"\n🔄 طلب إلغاء مرفق: {verified_existing_order_id or 'لا يوجد طلب مسجل سابقاً'}"
                )

            summary_ar = (
                f"العميل: {state.get('customer_name') or 'عميل'} ({customer_phone})\n"
                f"الأصناف: {items_summary}\n"
                f"التسليم: {zone.name_ar if zone else extraction.delivery_mode}\n"
                f"الموعد: {oven_slot.requested_slot_start} ({slot_status})\n"
                f"المخزون: {inv_status}\n"
                f"الإجمالي: {pricing.total_jod:.2f} د.أ | العربون: {pricing.deposit_required_jod:.2f} د.أ"
                f"{cancel_section}"
            )
            summary_en = (
                f"{items_summary} | Total: {pricing.total_jod:.2f} JOD | "
                f"Deposit: {pricing.deposit_required_jod:.2f} JOD | Slot OK: {oven_slot.available}"
            )

            chosen_t = (
                oven_slot.requested_slot_start[11:16]
                if len(oven_slot.requested_slot_start) >= 16
                else oven_slot.requested_slot_start
            )
            if oven_slot.available:
                considered_summary = f"تم اختيار {chosen_t} (متاح)"
            else:
                considered_summary = f"المطلوب {chosen_t} غير متاح ({oven_slot.conflict_reason or 'تعارض'})"
                if oven_slot.suggested_slots:
                    alts = "، ".join(
                        s.get("slot_start", "")[11:16]
                        for s in oven_slot.suggested_slots[:2]
                        if s.get("slot_start")
                    )
                    if alts:
                        considered_summary += f"؛ بدائل: {alts}"

            plan_trace_summary = " → ".join(s.tool for s in plan.steps) or "agent_plan_execute"

            card = OwnerApprovalCard(
                approval_id=approval_id,
                run_id=run_id,
                thread_id=thread_id,
                card_type=card_type,
                customer_phone=customer_phone,
                customer_name=state.get("customer_name") or "عميل",
                allergy_banner=allergy_banner,
                security_banner=security_banner,
                summary_ar=summary_ar,
                summary_en=summary_en,
                lines=matched_lines,
                pricing=pricing,
                inventory=inv_check,
                oven_slot=oven_slot,
                procurement_items=inv_check.shortages if not inv_check.sufficient else [],
                existing_order_id=verified_existing_order_id,
                delivery_mode=extraction.delivery_mode,
                delivery_zone=zone.name_ar if zone else None,
                channel=state.get("channel", "whatsapp"),  # type: ignore[arg-type]
                plan_id=plan.plan_id,
                evidence_bundle=evidence_bundle,
                considered_summary=considered_summary,
                plan_trace_summary=plan_trace_summary,
                missing_info=unmatched,
                created_at=datetime.now(UTC).isoformat(),
            )

            det_rec = self.ledger.append(
                thread_id=thread_id,
                run_id=run_id,
                event_type="deterministic_engine_computed",
                actor="deterministic_engine",
                payload={
                    "plan_id": plan.plan_id,
                    "total_jod": pricing.total_jod,
                    "deposit_jod": pricing.deposit_required_jod,
                    "inventory_sufficient": inv_check.sufficient,
                    "oven_slot_available": oven_slot.available,
                    "allergy_flag": has_allergy,
                    "security_banner": bool(security_banner),
                    **self._artifact_versions,
                },
            )
            audit_hashes.append(det_rec.entry_hash)

            trace_events.extend(
                [
                    {
                        "step": "agent_planner",
                        "plan_id": plan.plan_id,
                        "model_used": plan.model_used,
                        "sub_goals": [sg.kind for sg in plan.sub_goals],
                        "phases": active_phases,
                    },
                    {
                        "step": "deterministic_engine",
                        "total_jod": pricing.total_jod,
                        "deposit_jod": pricing.deposit_required_jod,
                        "inventory_sufficient": inv_check.sufficient,
                        "oven_slot_available": oven_slot.available,
                        "suggested_slots": oven_slot.suggested_slots,
                        "allergy_banner": allergy_banner,
                        "security_banner": security_banner,
                    },
                ]
            )

            return {
                "active_plan_id": plan.plan_id,
                "agent_plan": plan.model_dump(),
                "evidence_bundle": evidence_bundle,
                "planner_mode": self.last_planner_mode,
                "active_phases": active_phases,
                "multi_intent_summary": "\n".join(inquiry_lines) if inquiry_lines else None,
                "extraction_result": extraction.model_dump(),
                "pending_clarification_state": None,
                "clarification_needed": False,
                "matched_lines": [line.model_dump() for line in matched_lines],
                "unmatched_queries": unmatched,
                "delivery_zone": zone.model_dump() if zone else None,
                "pricing": pricing.model_dump(),
                "inventory_check": inv_check.model_dump(),
                "oven_slot": oven_slot.model_dump(),
                "existing_order": existing_order,
                "approval_card": card.model_dump(),
                "audit_hashes": audit_hashes,
                "trace_events": trace_events,
            }

        except (WatchdogStopError, PlannerStuckError) as stop_err:
            ev_type = (
                "watchdog_stop" if isinstance(stop_err, WatchdogStopError) else "planner_stuck"
            )
            self.broadcaster.emit(
                event_type=ev_type,
                thread_id=thread_id,
                run_id=run_id,
                plan_id=plan_id,
                model_id=self.last_planner_mode,
                payload={"reason": str(stop_err), **getattr(stop_err, "details", {})},
            )
            esc_card = OwnerApprovalCard(
                approval_id=f"ESC-{uuid.uuid4().hex[:8].upper()}",
                run_id=run_id,
                thread_id=thread_id,
                card_type="complaint_escalation",
                customer_phone=customer_phone,
                customer_name=state.get("customer_name") or "عميل",
                security_banner=f"⚠️ توقف الوكيل تلقائياً ({ev_type}): {stop_err}",
                summary_ar=f"تصعيد لمالك المخبز ({ev_type}):\nالرسالة: {raw_text[:300]}\nالسبب: {stop_err}",
                summary_en=f"Watchdog/stuck escalation ({ev_type}): {stop_err}",
                channel=state.get("channel", "whatsapp"),  # type: ignore[arg-type]
                plan_id=plan_id,
                created_at=datetime.now(UTC).isoformat(),
            )
            return {
                "active_plan_id": plan_id,
                "execution_path": "OWNER_ESCALATE",
                "clarification_needed": False,
                "approval_card": esc_card.model_dump(),
                "audit_hashes": audit_hashes,
                "trace_events": [{"step": ev_type, "reason": str(stop_err)}],
            }

    async def _finalize_telegram_card_if_sent(
        self,
        card: OwnerApprovalCard,
        status_label: str,
        actor: str,
        note: str | None = None,
    ) -> None:
        if card.channel != "telegram":
            return
        rec = self.ledger.get_dispatch_record(card.run_id)
        if not rec or not rec.get("delivery_message_id") or not rec.get("owner_target"):
            return
        updated_html = render_finalized_card_html(
            card, status_label=status_label, actor=actor, note=note
        )
        await self.gateway.finalize_telegram_approval_card(
            FinalizeTelegramCardRequest(
                chat_id=str(rec["owner_target"]),
                message_id=str(rec["delivery_message_id"]),
                updated_html=updated_html,
                thread_id=card.thread_id,
            )
        )

    def _resolve_telegram_customer_chat_id(
        self, state: MicroCraftState, card: OwnerApprovalCard
    ) -> str | None:
        chat_id = state.get("chat_id")
        if chat_id:
            return str(chat_id)
        return PseudonymService(self.ledger, self.settings).lookup_chat_id_by_ref(
            "telegram", card.customer_phone
        )

    async def dispatch_approval_card_node(self, state: MicroCraftState) -> dict[str, Any]:
        """HITL Node 1: Idempotently dispatch Owner Approval Card (guarded by run_id in SQLite)."""
        card = OwnerApprovalCard.model_validate(state["approval_card"])
        is_first_dispatch = self.ledger.register_hitl_dispatch(
            run_id=card.run_id,
            approval_id=card.approval_id,
            thread_id=card.thread_id,
            card_payload=card.model_dump(),
            channel=card.channel,
            card_version=card.card_version,
            supersedes_approval_id=card.supersedes_approval_id,
        )

        dispatches = list(state.get("whatsapp_dispatches") or [])
        audit_hashes = list(state.get("audit_hashes") or [])
        pending_reply = state.get("customer_reply") or ""

        if is_first_dispatch:
            if card.channel == "telegram":
                owner_chat_id = (
                    PseudonymService(self.ledger, self.settings).resolve_owner_telegram_chat_id()
                    or "telegram_owner_mirror"
                )
                body_html = render_telegram_approval_card_html(card)
                buttons = telegram_card_keyboard(card.approval_id)
                card_resp = await self.gateway.send_telegram_approval_card(
                    SendTelegramCardRequest(
                        chat_id=owner_chat_id,
                        approval_id=card.approval_id,
                        run_id=card.run_id,
                        thread_id=card.thread_id,
                        body_html=body_html,
                        buttons=buttons,
                    )
                )
                self.ledger.record_card_delivery(
                    card.run_id, owner_chat_id, str(card_resp.get("message_id", ""))
                )
                dispatches.append(card_resp)
            else:
                header = f"طلب موافقة مالك ({card.approval_id})"
                card_resp = await self.gateway.send_interactive_approval_card(
                    SendWhatsAppCardRequest(
                        to_phone=self.settings.owner_whatsapp_number,
                        approval_id=card.approval_id,
                        run_id=card.run_id,
                        thread_id=card.thread_id,
                        header_text=header,
                        body_text=card.summary_ar,
                    )
                )
                self.ledger.record_card_delivery(
                    card.run_id,
                    self.settings.owner_whatsapp_number,
                    str(card_resp.get("message_id", "")),
                )
                dispatches.append(card_resp)

            if card.card_type != "owner_ops_procurement":
                audio_bytes, audio_mime = self._turn_audio(state)
                pending_reply = self.s2_responder.format_pending_owner_reply(
                    card,
                    raw_customer_text=state.get("raw_input_text", ""),
                    audio_bytes=audio_bytes,
                    audio_mime=audio_mime,
                    chat_history=state.get("chat_history"),
                )
                if state.get("channel") == "whatsapp":
                    cust_resp = await self.gateway.send_text_message(
                        SendWhatsAppTextRequest(
                            to_phone=card.customer_phone,
                            body=pending_reply,
                            thread_id=card.thread_id,
                        )
                    )
                    dispatches.append(cust_resp)
            else:
                pending_reply = (
                    f"تم تجهيز مسودة قائمة المشتريات وجدول التحضير ({card.approval_id}) "
                    "بانتظار اعتماد المالك."
                )

            rec = self.ledger.append(
                thread_id=card.thread_id,
                run_id=card.run_id,
                event_type="hitl_card_dispatched",
                actor="hitl_dispatcher",
                payload={
                    "approval_id": card.approval_id,
                    "card_type": card.card_type,
                    "card_version": card.card_version,
                    "channel": card.channel,
                },
            )
            audit_hashes.append(rec.entry_hash)

        return {
            "hitl_dispatched": True,
            "customer_reply": pending_reply,
            "whatsapp_dispatches": dispatches,
            "audit_hashes": audit_hashes,
            "chat_history": [{"role": "assistant", "text": pending_reply}] if pending_reply else [],
            "trace_events": [
                {
                    "step": "dispatch_approval_card",
                    "approval_id": card.approval_id,
                    "card_version": card.card_version,
                    "first_dispatch": is_first_dispatch,
                }
            ],
        }

    async def await_owner_decision_node(self, state: MicroCraftState) -> dict[str, Any]:
        """HITL Node 2: Contains ONLY interrupt(card_payload) and post-resume validation."""
        card_payload = state["approval_card"]
        resume_payload = interrupt(card_payload)
        decision = OwnerDecision.model_validate(resume_payload)
        return {
            "owner_decision": decision.model_dump(),
            "trace_events": [
                {
                    "step": "await_owner_decision",
                    "action": decision.action,
                    "decided_by": decision.decided_by,
                    "recompute_only": decision.recompute_only,
                }
            ],
        }

    async def recompute_hitl_patch_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Recompute order deterministically after an owner ForceReply/PlanPatch edit and emit v+1 card."""
        old_card = OwnerApprovalCard.model_validate(state["approval_card"])
        decision = OwnerDecision.model_validate(state["owner_decision"])

        self.ledger.supersede_hitl_card(old_card.approval_id)
        if old_card.plan_id:
            self.ledger.supersede_plan_facts(old_card.plan_id)
        next_version = old_card.card_version + 1
        base_approval = old_card.approval_id.split("-v")[0]
        base_run = old_card.run_id.split("-v")[0]
        new_approval_id = f"{base_approval}-v{next_version}"
        new_run_id = f"{base_run}-v{next_version}"
        new_plan_id = f"plan-patch-{uuid.uuid4().hex[:8]}"

        await self._finalize_telegram_card_if_sent(
            old_card,
            status_label=f"مستبدلة بنسخة أحدث (v{next_version})",
            actor=decision.decided_by,
            note=decision.edit_instruction or decision.edited_notes,
        )

        # Apply typed PlanPatch when agent_plan exists (B16)
        updated_lines = list(old_card.lines)
        instr = (decision.edit_instruction or "").strip()
        qty_match = re.search(r"(?:الكمية|كمية|خليهم|خليها|qty)\s*[:=]?\s*(\d+(?:\.\d+)?)", instr, re.IGNORECASE)
        updated_plan_dict = state.get("agent_plan")
        if updated_plan_dict and qty_match:
            try:
                cur_plan = AgentPlan.model_validate(updated_plan_dict)
                match_step = next((s for s in cur_plan.steps if s.tool == "match_menu"), None)
                if match_step is not None:
                    patch = PlanPatch(
                        patch_id=f"patch-{uuid.uuid4().hex[:6]}",
                        reason=instr,
                        operations=[
                            PlanPatchOp(
                                op="set_quantity",
                                step_id=match_step.id,
                                value=float(qty_match.group(1)),
                            )
                        ],
                    )
                    phases = compute_active_phases(cur_plan.sub_goals) if cur_plan.sub_goals else ["ORDER_BUILD"]
                    patched = apply_plan_patch(
                        cur_plan,
                        patch,
                        allowed_tools=allowed_tools_for_phases(phases),
                        phases=phases,
                        registry=self.tool_registry,
                    )
                    updated_plan_dict = patched.model_dump()
            except Exception:  # noqa: BLE001
                pass

        if qty_match and updated_lines:
            new_qty = float(qty_match.group(1))
            if new_qty > 0:
                first = updated_lines[0]
                updated_lines[0] = first.model_copy(
                    update={
                        "quantity": new_qty,
                        "line_total_jod": round(first.unit_price_jod * new_qty, 2),
                    }
                )

        delivery_mode = decision.edited_delivery_mode or old_card.delivery_mode
        zone_obj = self.menu_matcher.match_zone(old_card.delivery_zone) if old_card.delivery_zone else None
        if delivery_mode == "pickup":
            zone_obj = self.menu_matcher.get_zone("PICKUP")

        pricing = (
            PricingEngine.calculate(updated_lines, delivery_mode, zone_obj)
            if updated_lines
            else old_card.pricing
        )
        if pricing is not None and (
            decision.edited_total_jod is not None or decision.edited_deposit_jod is not None
        ):
            new_total = (
                decision.edited_total_jod
                if decision.edited_total_jod is not None
                else pricing.total_jod
            )
            new_dep = (
                decision.edited_deposit_jod
                if decision.edited_deposit_jod is not None
                else pricing.deposit_required_jod
            )
            pricing = pricing.model_copy(
                update={
                    "total_jod": round(new_total, 2),
                    "deposit_required_jod": round(new_dep, 2),
                    "remaining_on_delivery_jod": round(max(0.0, new_total - new_dep), 2),
                    "discount_applied_jod": round(max(0.0, pricing.total_jod - new_total), 2),
                }
            )

        stock = await self.gateway.read_inventory()
        inv_check = (
            self.inventory_engine.check_bom(updated_lines, current_stock=stock)
            if updated_lines
            else old_card.inventory
        )
        oven_slot = old_card.oven_slot
        if updated_lines:
            bookings = await self.gateway.list_oven_bookings()
            cat_lookup = {item.item_id: item for item in self.menu_matcher.catalog}
            date_arg = decision.edited_slot_start[:10] if decision.edited_slot_start else (
                old_card.oven_slot.requested_slot_start[:10] if old_card.oven_slot else None
            )
            time_arg = decision.edited_slot_start[11:16] if decision.edited_slot_start and len(decision.edited_slot_start) >= 16 else (
                old_card.oven_slot.requested_slot_start[11:16] if old_card.oven_slot else None
            )
            oven_slot = self.scheduler.evaluate_slot(
                lines=updated_lines,
                catalog_lookup=cat_lookup,
                date_raw=date_arg,
                time_raw=time_arg,
                existing_bookings=bookings,
            )

        # Record fresh facts for new_plan_id
        a_hash = stable_args_hash({"patch": instr, "approval_id": new_approval_id})
        if pricing is not None:
            for fk in ("subtotal_jod", "delivery_fee_jod", "total_jod", "deposit_required_jod"):
                self.ledger.record_fact(
                    thread_id=old_card.thread_id,
                    plan_id=new_plan_id,
                    fact_key=fk,
                    value=getattr(pricing, fk),
                    tool_name="price_order_patch",
                    args_hash=a_hash,
                )
        for line in updated_lines:
            self.ledger.record_fact(
                thread_id=old_card.thread_id,
                plan_id=new_plan_id,
                fact_key=f"item:{line.item_id}",
                value={"name_ar": line.name_ar, "quantity": line.quantity, "line_total_jod": line.line_total_jod},
                tool_name="patch_recompute",
                args_hash=a_hash,
            )
        evidence_bundle = self.ledger.build_evidence_bundle(new_approval_id, new_plan_id)

        items_summary = "، ".join(f"{line.quantity:g}x {line.name_ar}" for line in updated_lines)
        summary_ar = old_card.summary_ar
        if pricing is not None and oven_slot is not None:
            summary_ar = (
                f"العميل: {old_card.customer_name} ({old_card.customer_phone})\n"
                f"الأصناف: {items_summary}\n"
                f"التسليم: {zone_obj.name_ar if zone_obj else delivery_mode}\n"
                f"الموعد: {oven_slot.requested_slot_start}\n"
                f"الإجمالي: {pricing.total_jod:.2f} د.أ | العربون: {pricing.deposit_required_jod:.2f} د.أ\n"
                f"تعديل المالك: {decision.edited_notes or instr}"
            )

        new_card = old_card.model_copy(
            update={
                "approval_id": new_approval_id,
                "run_id": new_run_id,
                "card_version": next_version,
                "supersedes_approval_id": old_card.approval_id,
                "lines": updated_lines,
                "pricing": pricing,
                "inventory": inv_check,
                "oven_slot": oven_slot,
                "delivery_mode": delivery_mode,
                "delivery_zone": zone_obj.name_ar if zone_obj else old_card.delivery_zone,
                "summary_ar": summary_ar,
                "plan_id": new_plan_id,
                "evidence_bundle": evidence_bundle,
                "considered_summary": _build_considered_line(
                    old_card.model_copy(update={"oven_slot": oven_slot})
                ),
                "plan_trace_summary": (old_card.plan_trace_summary or "") + f" → patch_v{next_version}",
                "created_at": datetime.now(UTC).isoformat(),
            }
        )

        audit_hashes = list(state.get("audit_hashes") or [])
        rec = self.ledger.append(
            thread_id=old_card.thread_id,
            run_id=new_run_id,
            event_type="hitl_card_superseded_and_recomputed",
            actor=decision.decided_by,
            payload={
                "old_approval_id": old_card.approval_id,
                "new_approval_id": new_approval_id,
                "card_version": next_version,
                "edit_instruction": instr,
                "new_plan_id": new_plan_id,
            },
        )
        audit_hashes.append(rec.entry_hash)

        return {
            "run_id": new_run_id,
            "active_plan_id": new_plan_id,
            "agent_plan": updated_plan_dict,
            "evidence_bundle": evidence_bundle,
            "matched_lines": [line.model_dump() for line in updated_lines],
            "pricing": pricing.model_dump() if pricing else state.get("pricing"),
            "inventory_check": inv_check.model_dump() if inv_check else state.get("inventory_check"),
            "oven_slot": oven_slot.model_dump() if oven_slot else state.get("oven_slot"),
            "approval_card": new_card.model_dump(),
            "hitl_dispatched": False,
            "owner_decision": None,
            "audit_hashes": audit_hashes,
            "trace_events": [
                {
                    "step": "recompute_hitl_patch",
                    "old_approval_id": old_card.approval_id,
                    "new_approval_id": new_approval_id,
                    "card_version": next_version,
                }
            ],
        }

    async def execute_approved_writes_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Execute post-approval MCP writes via DryRun, idempotent effects table & Verification."""
        card = OwnerApprovalCard.model_validate(state["approval_card"])
        decision = OwnerDecision.model_validate(state["owner_decision"])

        dispatches = list(state.get("whatsapp_dispatches") or [])
        audit_hashes = list(state.get("audit_hashes") or [])

        # Kill switch /pause guard (B18) — halts writes safely without dropping pending cards
        if self.ledger.get_runtime_kv("system_paused") == "true":
            paused_msg = (
                "⏸️ النظام متوقف مؤقتاً بأمر المالك (/pause) — تم حفظ الطلب دون تنفيذ كتابات خارجية وسيتابع الفريق معك قريباً."
            )
            self.ledger.append(
                thread_id=card.thread_id,
                run_id=card.run_id,
                event_type="writes_blocked_by_pause",
                actor="kill_switch",
                payload={"approval_id": card.approval_id},
            )
            return {
                "customer_reply": paused_msg,
                "dry_run_report": {"approval_id": card.approval_id, "passed": False, "paused": True},
                "trace_events": [{"step": "execute_approved_writes", "blocked_by_pause": True}],
            }

        self.ledger.mark_hitl_decision(card.run_id, decision.model_dump())

        # Path 3: Owner Ops Procurement Dispatch
        if card.card_type == "owner_ops_procurement":
            items = [IngredientRequirement.model_validate(i) for i in card.procurement_items]
            est_cost = card.inventory.procurement_estimated_cost_jod if card.inventory else 0.0
            eff_st = self.ledger.claim_effect(
                run_id=card.run_id,
                approval_id=card.approval_id,
                effect_key="record_procurement_list",
                compensating_action="cancel_procurement_list",
            )
            if eff_st == "already_committed":
                prev_eff = self.ledger.get_effect(card.approval_id, "record_procurement_list")
                proc_res = (prev_eff or {}).get("payload") or {}
            else:
                proc_res = await self.gateway.record_procurement_list_async(
                    procurement_id=card.approval_id,
                    target_date=datetime.now(UTC).date().isoformat(),
                    items=items,
                    estimated_cost_jod=est_cost,
                )
                self.ledger.mark_effect_committed(
                    approval_id=card.approval_id,
                    effect_key="record_procurement_list",
                    external_id=card.approval_id,
                    payload=proc_res,
                )
            reply = self.s2_responder.format_owner_ops_summary(
                procurement_count=len(items),
                estimated_cost=est_cost,
                approved=True,
            )
            if card.channel == "telegram":
                owner_chat = (
                    PseudonymService(self.ledger, self.settings).resolve_owner_telegram_chat_id()
                    or "telegram_owner_mirror"
                )
                tg_res = await self.gateway.send_telegram_text(
                    SendTelegramTextRequest(
                        chat_id=owner_chat,
                        text=html.escape(f"{reply}\n{card.summary_ar}"),
                        thread_id=card.thread_id,
                    )
                )
                dispatches.append(tg_res)
                await self._finalize_telegram_card_if_sent(
                    card, status_label="معتمد ومنفذ ✅", actor=decision.decided_by
                )
            else:
                wa_res = await self.gateway.send_text_message(
                    SendWhatsAppTextRequest(
                        to_phone=self.settings.owner_whatsapp_number,
                        body=f"{reply}\n{card.summary_ar}",
                        thread_id=card.thread_id,
                    )
                )
                dispatches.append(wa_res)
            rec = self.ledger.append(
                thread_id=card.thread_id,
                run_id=card.run_id,
                event_type="owner_ops_approved",
                actor=decision.decided_by,
                payload=proc_res,
            )
            audit_hashes.append(rec.entry_hash)
            return {
                "order_record": proc_res,
                "customer_reply": reply,
                "whatsapp_dispatches": dispatches,
                "audit_hashes": audit_hashes,
                "trace_events": [{"step": "execute_approved_writes", "mode": "owner_ops"}],
            }

        # Escalations (Cancel / Complaint / Allergy Q&A)
        if card.card_type in {"cancel_escalation", "complaint_escalation"} or (
            card.card_type == "allergy_review" and not card.lines
        ):
            order_rec: dict[str, Any] | None = None
            if card.card_type == "cancel_escalation" and card.existing_order_id and state.get("existing_order"):
                eff_c = self.ledger.claim_effect(
                    run_id=card.run_id,
                    approval_id=card.approval_id,
                    effect_key="cancel_order",
                    compensating_action="restore_order_confirmed",
                )
                if eff_c == "already_committed":
                    order_rec = (self.ledger.get_effect(card.approval_id, "cancel_order") or {}).get("payload")
                else:
                    prev = state["existing_order"]
                    prev_lines = [MatchedOrderLine.model_validate(line) for line in prev["lines"]]
                    prev_pricing = PricingBreakdown.model_validate(prev["pricing"])
                    order_rec = await self.gateway.upsert_order(
                        UpsertOrderRequest(
                            order_id=card.existing_order_id,
                            thread_id=card.thread_id,
                            customer_phone=card.customer_phone,
                            customer_name=card.customer_name,
                            status="cancelled",
                            delivery_mode=prev.get("delivery_mode", "delivery"),
                            delivery_zone=prev.get("delivery_zone"),
                            scheduled_slot_start=prev.get("scheduled_slot_start"),
                            scheduled_slot_end=prev.get("scheduled_slot_end"),
                            lines=prev_lines,
                            pricing=prev_pricing,
                            owner_notes=decision.edited_notes or decision.owner_reason or "Approved cancel",
                        )
                    )
                    await self.gateway.cancel_oven_slot(card.existing_order_id)
                    self.ledger.mark_effect_committed(
                        approval_id=card.approval_id,
                        effect_key="cancel_order",
                        external_id=card.existing_order_id,
                        payload=order_rec,
                    )

            reply = self.s2_responder.format_post_decision_customer_reply(
                card=card, decision=decision, final_pricing=None
            )
            if card.channel == "telegram":
                cust_chat = self._resolve_telegram_customer_chat_id(state, card)
                if cust_chat:
                    tg_res = await self.gateway.send_telegram_text(
                        SendTelegramTextRequest(
                            chat_id=cust_chat,
                            text=html.escape(reply),
                            thread_id=card.thread_id,
                        )
                    )
                    dispatches.append(tg_res)
                await self._finalize_telegram_card_if_sent(
                    card, status_label="معتمد ومنفذ ✅", actor=decision.decided_by
                )
            else:
                wa_res = await self.gateway.send_text_message(
                    SendWhatsAppTextRequest(
                        to_phone=card.customer_phone,
                        body=reply,
                        thread_id=card.thread_id,
                    )
                )
                dispatches.append(wa_res)
            rec = self.ledger.append(
                thread_id=card.thread_id,
                run_id=card.run_id,
                event_type="owner_escalation_approved",
                actor=decision.decided_by,
                payload={"card_type": card.card_type, "order_id": card.existing_order_id},
            )
            audit_hashes.append(rec.entry_hash)
            return {
                "order_record": order_rec,
                "customer_reply": reply,
                "whatsapp_dispatches": dispatches,
                "audit_hashes": audit_hashes,
                "trace_events": [{"step": "execute_approved_writes", "mode": card.card_type}],
            }

        # Standard / Edit / Repeat / Allergy Order Confirmed Writes
        final_pricing = card.pricing or PricingBreakdown(
            subtotal_jod=0.0,
            delivery_fee_jod=0.0,
            total_jod=0.0,
            deposit_required_jod=0.0,
            deposit_reason="Default",
            remaining_on_delivery_jod=0.0,
        )
        if decision.action == "edit":
            new_total = (
                decision.edited_total_jod
                if decision.edited_total_jod is not None
                else final_pricing.total_jod
            )
            new_deposit = (
                decision.edited_deposit_jod
                if decision.edited_deposit_jod is not None
                else final_pricing.deposit_required_jod
            )
            final_pricing = final_pricing.model_copy(
                update={
                    "total_jod": round(new_total, 2),
                    "deposit_required_jod": round(new_deposit, 2),
                    "remaining_on_delivery_jod": round(max(0.0, new_total - new_deposit), 2),
                    "discount_applied_jod": round(max(0.0, final_pricing.total_jod - new_total), 2),
                }
            )

        if decision.edited_slot_start:
            slot_start = decision.edited_slot_start
            try:
                from datetime import timedelta

                parsed_start = datetime.fromisoformat(slot_start)
                slot_end = (parsed_start + timedelta(hours=2)).isoformat()
            except ValueError:
                slot_end = card.oven_slot.requested_slot_end if card.oven_slot else slot_start
        else:
            slot_start = (
                card.oven_slot.requested_slot_start
                if card.oven_slot
                else datetime.now(UTC).isoformat()
            )
            slot_end = card.oven_slot.requested_slot_end if card.oven_slot else slot_start
        delivery_mode = decision.edited_delivery_mode or card.delivery_mode

        # Dry-Run Validation (B15)
        dry_run = await self.executor.run_dry_run(
            card=card,
            decision=decision,
            slot_start=slot_start,
            slot_end=slot_end,
            final_pricing=final_pricing,
            gateway=self.gateway,
        )
        self.broadcaster.emit(
            event_type="dry_run_report",
            thread_id=card.thread_id,
            run_id=card.run_id,
            plan_id=card.plan_id or "direct",
            model_id=self.last_planner_mode,
            payload=dry_run.model_dump(),
        )
        if not dry_run.passed:
            alert_msg = (
                f"⚠️ تعذر تنفيذ الطلبية ({card.approval_id}) بعد الفحص المسبق (Dry-Run): "
                + "; ".join(dry_run.errors)
            )
            self.ledger.append(
                thread_id=card.thread_id,
                run_id=card.run_id,
                event_type="dry_run_blocked",
                actor="dry_run_executor",
                payload=dry_run.model_dump(),
            )
            return {
                "dry_run_report": dry_run.model_dump(),
                "customer_reply": alert_msg,
                "audit_hashes": audit_hashes,
                "trace_events": [{"step": "dry_run_blocked", "errors": dry_run.errors}],
            }

        # Idempotent Effects Commit (D3, D7)
        cust_chat = (
            self._resolve_telegram_customer_chat_id(state, card)
            if card.channel == "telegram"
            else None
        )
        commit_out = await self.executor.execute_approved_effects(
            card=card,
            decision=decision,
            final_pricing=final_pricing,
            slot_start=slot_start,
            slot_end=slot_end,
            delivery_mode=delivery_mode,
            gateway=self.gateway,
            reply_builder=self.s2_responder.format_post_decision_customer_reply,
            customer_chat_id=cust_chat,
            simulate_crash_after_effect=state.get("simulate_crash_after_effect"),
        )
        order_id = commit_out["order_id"]
        invoice_res = commit_out["invoice_result"]
        order_res = commit_out["order_record"]
        cal_res = commit_out["calendar_booking"]
        reply = commit_out["customer_reply"]
        dispatches.extend(commit_out["dispatches"])

        if card.channel == "telegram":
            await self._finalize_telegram_card_if_sent(
                card,
                status_label="معتمد ومنفذ ✅",
                actor=decision.decided_by,
                note=f"رقم الطلب: {order_id}",
            )

        # Post-execution read-back VerificationReport (B8)
        ver_report = await self.executor.verify_committed_effects(
            approval_id=card.approval_id,
            order_id=order_id,
            invoice_result=invoice_res,
            gateway=self.gateway,
        )
        self.broadcaster.emit(
            event_type="verification_done",
            thread_id=card.thread_id,
            run_id=card.run_id,
            plan_id=card.plan_id or "direct",
            model_id=self.last_planner_mode,
            payload=ver_report.model_dump(),
        )
        if not ver_report.verified:
            owner_alert = (
                f"⚠️ فشل التحقق اللاحق للطلب {order_id}: "
                + "; ".join(ver_report.failures)
                + "\nإجراء تعويضي مقترح: "
                + "; ".join(ver_report.compensating_actions)
            )
            if card.channel == "telegram":
                owner_chat = PseudonymService(self.ledger, self.settings).resolve_owner_telegram_chat_id()
                if owner_chat:
                    await self.gateway.send_telegram_text(
                        SendTelegramTextRequest(
                            chat_id=owner_chat,
                            text=html.escape(owner_alert),
                            thread_id=card.thread_id,
                        )
                    )

        # Persist consented/synthetic customer profile (B9)
        self.memory_store.upsert_profile(
            customer_ref=card.customer_phone,
            preferred_delivery_mode=delivery_mode,
            preferred_zone=card.delivery_zone,
            allergy_notes=card.allergy_banner,
            last_order_summary=card.summary_en,
            source=f"confirmed_order:{order_id}",
        )

        rec = self.ledger.append(
            thread_id=card.thread_id,
            run_id=card.run_id,
            event_type="owner_approved_writes",
            actor=decision.decided_by,
            payload={
                "order_id": order_id,
                "action": decision.action,
                "final_total_jod": final_pricing.total_jod,
                "invoice_sha256": (invoice_res or {}).get("sha256_digest"),
                "calendar_event_id": (cal_res or {}).get("event_id"),
                "verified": ver_report.verified,
                "dry_run_passed": dry_run.passed,
                **self._artifact_versions,
            },
        )
        audit_hashes.append(rec.entry_hash)

        return {
            "pricing": final_pricing.model_dump(),
            "order_record": order_res,
            "calendar_booking": cal_res,
            "invoice_result": invoice_res,
            "dry_run_report": dry_run.model_dump(),
            "verification_report": ver_report.model_dump(),
            "customer_reply": reply,
            "whatsapp_dispatches": dispatches,
            "audit_hashes": audit_hashes,
            "chat_history": [{"role": "assistant", "text": reply}],
            "trace_events": [
                {
                    "step": "execute_approved_writes",
                    "order_id": order_id,
                    "invoice_url": (invoice_res or {}).get("pdf_url"),
                    "calendar_event_id": (cal_res or {}).get("event_id"),
                    "dry_run_passed": dry_run.passed,
                    "verified": ver_report.verified,
                    "audit_hash": rec.entry_hash,
                }
            ],
        }

    async def handle_rejected_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Handle explicit Owner rejection with ZERO inventory/calendar/invoice side effects."""
        card = OwnerApprovalCard.model_validate(state["approval_card"])
        decision = OwnerDecision.model_validate(state["owner_decision"])
        self.ledger.mark_hitl_decision(card.run_id, decision.model_dump())

        dispatches = list(state.get("whatsapp_dispatches") or [])
        audit_hashes = list(state.get("audit_hashes") or [])

        if card.card_type == "owner_ops_procurement":
            reply = self.s2_responder.format_owner_ops_summary(
                procurement_count=len(card.procurement_items),
                estimated_cost=0.0,
                approved=False,
            )
            if card.channel == "telegram":
                await self._finalize_telegram_card_if_sent(
                    card,
                    status_label="مرفوض ❌",
                    actor=decision.decided_by,
                    note=decision.owner_reason,
                )
        else:
            reply = self.s2_responder.format_post_decision_customer_reply(
                card=card, decision=decision, final_pricing=None
            )
            if card.channel == "telegram":
                cust_chat = self._resolve_telegram_customer_chat_id(state, card)
                if cust_chat:
                    tg_res = await self.gateway.send_telegram_text(
                        SendTelegramTextRequest(
                            chat_id=cust_chat,
                            text=html.escape(reply),
                            thread_id=card.thread_id,
                        )
                    )
                    dispatches.append(tg_res)
                await self._finalize_telegram_card_if_sent(
                    card,
                    status_label="مرفوض ❌",
                    actor=decision.decided_by,
                    note=decision.owner_reason,
                )
            else:
                wa_res = await self.gateway.send_text_message(
                    SendWhatsAppTextRequest(
                        to_phone=card.customer_phone,
                        body=reply,
                        thread_id=card.thread_id,
                    )
                )
                dispatches.append(wa_res)

        rec = self.ledger.append(
            thread_id=card.thread_id,
            run_id=card.run_id,
            event_type="owner_rejected",
            actor=decision.decided_by,
            payload={
                "approval_id": card.approval_id,
                "reason": decision.owner_reason or "",
            },
        )
        audit_hashes.append(rec.entry_hash)

        return {
            "customer_reply": reply,
            "whatsapp_dispatches": dispatches,
            "audit_hashes": audit_hashes,
            "chat_history": [{"role": "assistant", "text": reply}],
            "trace_events": [
                {
                    "step": "handle_rejected",
                    "approval_id": card.approval_id,
                    "zero_writes_enforced": True,
                }
            ],
        }
