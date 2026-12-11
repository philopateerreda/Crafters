"""LangGraph nodes for MicroCraft (strictly split HITL dispatch vs await interrupt)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import html
import re
import uuid
from datetime import UTC, datetime
from typing import Any

from langgraph.types import interrupt
from pydantic import ValidationError
from rapidfuzz import fuzz

from contracts.mcp_contracts import (
    FinalizeTelegramCardRequest,
    SendTelegramCardRequest,
    SendTelegramTextRequest,
    SendWhatsAppCardRequest,
    SendWhatsAppTextRequest,
    UpsertOrderRequest,
)
from contracts.schemas import (
    CAKE_INSCRIPTION_NONE,
    DeliveryMode,
    DeliveryZone,
    ExtractedItem,
    IngredientRequirement,
    InventoryCheckResult,
    MatchedOrderLine,
    MenuCatalogItem,
    OrderDraft,
    OrderDraftItem,
    OvenSlotCheckResult,
    OwnerApprovalCard,
    OwnerDecision,
    PolicyDecision,
    PricingBreakdown,
    STTResult,
    System1TriageResult,
    is_valid_customer_name,
)
from src.agent.artifacts import load_behavior_artifacts
from src.agent.executor import PlanExecutor, verify_numeric_grounding
from src.agent.memory import CustomerMemoryStore, compact_conversation_history
from src.agent.planner import DeterministicPlanner, GeminiPlanner, apply_plan_patch
from src.agent.policy_gate import (
    AgentPlan,
    PlanPatch,
    PlanPatchOp,
    SubGoal,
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
from src.engine.menu_matcher import MenuMatcher, normalize_arabic
from src.engine.money import quantize_jod, to_decimal
from src.engine.pricing import PricingEngine
from src.engine.scheduler import OvenScheduler
from src.engine.slot_gate import (
    SlotGateDecision,
    compute_order_summary_hash,
    evaluate_slot_gate,
    is_pure_customer_confirmation,
    render_confirmation_reprompt,
    render_customer_echo_summary,
    render_slot_question,
    render_unsupported_zone_message,
)
from src.graph.mcp_gateway import MCPToolGateway
from src.graph.state import MicroCraftState, compute_reply_hash, merge_order_draft
from src.senses.audio_utils import detect_audio_mime_type
from src.senses.stt import DialectSTTService
from src.system1.policy import evaluate_routing_policy
from src.system1.router import System1Router
from src.system2.extractor import System2Extractor, is_frustration_or_insult
from src.system2.responder import System2Responder, detect_reply_language


class MicroCraftNodes:
    """Container binding deterministic engines, S1/S2 models, ledger, and FastMCP gateway."""

    @staticmethod
    def _select_persisted_plan(state: MicroCraftState, plan: Any) -> dict[str, Any]:
        """Preserve the non-empty item/pricing DAG across follow-up slot/confirm turns."""
        if getattr(plan, "steps", None):
            return plan.model_dump()
        prior_plan = state.get("agent_plan")
        if isinstance(prior_plan, dict) and prior_plan.get("steps"):
            return {**prior_plan, "plan_id": plan.plan_id}
        return plan.model_dump()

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
        has_sandbase = (
            settings.llm_primary_provider.lower() in {"sandbase", "auto"}
            and bool((settings.sandbase_api_key or "").strip().strip("<>"))
        )
        has_coarena = (
            settings.llm_primary_provider.lower() in {"sandbase", "coarena", "auto"}
            and bool((settings.coarena_api_key or "").strip().strip("<>"))
        )
        has_cloudflare = (
            settings.llm_primary_provider.lower() in {"sandbase", "coarena", "cloudflare", "auto"}
            and bool((settings.cloudflare_account_id or "").strip() and (settings.cloudflare_api_token or "").strip())
        )
        has_live_planner = (
            has_sandbase
            or has_coarena
            or has_cloudflare
            or bool((settings.gemini_api_key or "").strip())
        )
        self.planner: Any = (
            GeminiPlanner(settings, self.menu_matcher)
            if has_live_planner
            else self.det_planner
        )
        self.executor = PlanExecutor(
            settings=settings,
            ledger=self.ledger,
            registry=self.tool_registry,
            broadcaster=self.broadcaster,
        )
        if has_sandbase:
            self.last_planner_mode: str = "sandbase"
        elif has_coarena:
            self.last_planner_mode = "coarena"
        elif has_cloudflare:
            self.last_planner_mode = "cloudflare"
        elif (settings.gemini_api_key or "").strip():
            self.last_planner_mode = "gemini"
        else:
            self.last_planner_mode = "deterministic_fallback"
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

    @staticmethod
    def _is_bare_menu_mention(raw_text: str, extraction: Any) -> bool:
        """True when the customer only named a menu item (no order commitment).

        Such messages must be answered as a price/delivery inquiry and followed by a
        quantity/delivery question -- never turned into an Owner approval card.
        """
        if extraction is None or not getattr(extraction, "items", None):
            return False
        if (
            getattr(extraction, "is_repeat_order", False)
            or getattr(extraction, "is_edit_order", False)
            or getattr(extraction, "target_order_id", None)
        ):
            return False
        norm = normalize_arabic(raw_text)
        for greeting in (
            "السلام عليكم",
            "صباح الخير",
            "مساء الخير",
            "يسعد صباحك",
            "يسعد مساك",
            "مرحبا",
            "اهلا",
            "hello",
            "hi",
        ):
            norm = norm.replace(normalize_arabic(greeting), " ")
        norm = re.sub(r"\s+", " ", norm).strip()
        if not norm or len(norm.split()) > 5:
            return False
        if re.search(r"\d", norm):
            return False
        commitment_markers = (
            "بدي", "بدنا", "عاوز", "عاوزه", "عاوزها", "اريد", "محتاج", "محتاجه",
            "اطلب", "احجز", "احجزيلي", "جهزولي", "جهزلي",
            "ابعتولي", "ابعثولي", "وصلولي", "بعتولي", "هات", "عطيني", "اعملولي",
            "ارسلي", "ارسل", "حط", "زيد", "كمان", "order", "want", "baddi", "bedi", "biddi",
            "توصيل", "توصل", "استلام", "بستلم", "صينيه", "صواني", "كيلو", "حبه", "حبات",
            "بوكس", "قالب", "سدر", "طنجره", "نفر", "شخص", "اشخاص",
            "واحد", "واحده", "اثنين", "ثنتين", "تلات", "ثلاث", "اربعه", "خمسه",
        )
        return not any(marker in norm for marker in commitment_markers)

    @staticmethod
    def _load_order_draft(state: MicroCraftState) -> OrderDraft:
        raw = state.get("order_draft")
        if isinstance(raw, dict) and raw:
            try:
                return OrderDraft.model_validate(raw)
            except ValidationError:
                return OrderDraft()
        return OrderDraft()

    @staticmethod
    def _emit_draft_update(
        state: MicroCraftState,
        prior_draft: OrderDraft,
        update: dict[str, Any],
    ) -> dict[str, Any]:
        """Produce a schema-complete OrderDraft dict safe whether existing state is None or populated."""
        merged = merge_order_draft(prior_draft.model_dump(), update) or {}
        if state.get("order_draft"):
            if not merged.get("items"):
                merged["clear_items"] = True
            elif update.get("replace_items"):
                merged["replace_items"] = True
            if merged.get("awaiting_slot") is None:
                merged["clear_awaiting_slot"] = True
            if merged.get("rejected_zone_query") is None and prior_draft.rejected_zone_query:
                merged["clear_rejected_zone_query"] = True
            if merged.get("requested_datetime") is None and prior_draft.requested_datetime:
                merged["clear_requested_datetime"] = True
            if not merged.get("customer_confirmed") and merged.get("summary_hash") is None:
                merged["clear_confirmation"] = True
        return merged

    def _draft_context(self, state: MicroCraftState) -> dict[str, Any]:
        draft = self._load_order_draft(state)
        return {
            "has_active_draft": draft.is_active(),
            "awaiting_slot": draft.awaiting_slot,
            "missing_slots": draft.missing_slots(),
            "allergy_flag": draft.allergy_flag,
        }

    def _materialize_matched_lines(self, draft: OrderDraft) -> list[MatchedOrderLine]:
        lines: list[MatchedOrderLine] = []
        for it in draft.items:
            cat = self.menu_matcher.get_item(it.sku)
            if cat is None:
                continue
            unit_price = float(cat.price_jod)
            qty = float(it.quantity)
            line_total = max(0.001, float(quantize_jod(to_decimal(unit_price) * to_decimal(qty))))
            raw_insc = it.custom_inscription
            if raw_insc == CAKE_INSCRIPTION_NONE:
                raw_insc = None
            elif not raw_insc and cat.is_custom_cake and draft.cake_inscription not in (None, "", CAKE_INSCRIPTION_NONE):
                raw_insc = draft.cake_inscription
            lines.append(
                MatchedOrderLine(
                    item_id=cat.item_id,
                    name_ar=cat.name_ar,
                    name_en=cat.name_en,
                    raw_query=it.name_ar or cat.name_ar,
                    match_score=100.0,
                    quantity=qty,
                    unit=cat.unit,
                    unit_price_jod=unit_price,
                    line_total_jod=line_total,
                    is_custom_cake=cat.is_custom_cake,
                    servings=it.servings,
                    custom_inscription=raw_insc,
                    allergy_exclusions=list(it.allergy_exclusions),
                    contains_allergens=list(cat.contains_allergens),
                )
            )
        return lines

    def _apply_anti_repetition_guard(
        self,
        *,
        candidate_reply: str,
        prior_draft: OrderDraft,
        merged_draft: OrderDraft,
        raw_text: str,
        user_gave_new_info: bool,
        missing_slots: list[str],
        zone_fee_jod: float | None = None,
        item_prices: dict[str, float] | None = None,
        chat_history: list[dict[str, str]] | None = None,
        gate_decision: SlotGateDecision | None = None,
        supported_zones: list[DeliveryZone] | None = None,
        ambiguous_candidates: list[MenuCatalogItem] | None = None,
    ) -> tuple[str, bool]:
        prev_reply = (prior_draft.last_bot_reply or "").strip()
        prev_hash = prior_draft.last_bot_reply_hash or ""
        if not prev_reply:
            return candidate_reply, False

        cand_hash = compute_reply_hash(candidate_reply)
        sim = float(fuzz.ratio(normalize_arabic(candidate_reply), normalize_arabic(prev_reply)))
        threshold = 88.0 if user_gave_new_info else 95.0
        if cand_hash != prev_hash and sim < threshold:
            return candidate_reply, False

        lang = detect_reply_language(raw_text, chat_history)
        zones_arg = supported_zones or self.menu_matcher.zones
        target = (
            gate_decision.target_slot
            if gate_decision and gate_decision.target_slot
            else (missing_slots[0] if missing_slots else "item")
        )
        next_count = (gate_decision.ask_count if gate_decision else int(merged_draft.slot_ask_counts.get(target, 0))) + 1
        if gate_decision is not None and gate_decision.action == "UNSUPPORTED_ZONE":
            repaired = render_unsupported_zone_message(
                gate_decision.rejected_zone_query or (merged_draft.rejected_zone_query or ""),
                zones_arg,
                lang=lang,
                ask_count=next_count,
            )
        else:
            q_part = render_slot_question(
                target,
                lang=lang,
                ask_count=next_count,
                draft=merged_draft,
                ambiguous_candidates=ambiguous_candidates,
                supported_zones=zones_arg,
            )
            ack = (
                self.s2_responder._acknowledge_captured_summary(
                    merged_draft, zone_fee_jod=zone_fee_jod, item_prices=item_prices, lang=lang
                )
                if user_gave_new_info
                else ""
            )
            repaired = f"{ack}\n{q_part}".strip() if ack else q_part
        return repaired, True

    @staticmethod
    def _extract_quantity_fragment(
        raw_text: str,
        *,
        address_notes: str | None = None,
        date_raw: str | None = None,
        time_raw: str | None = None,
    ) -> float | None:
        """Extract an explicit quantity override from a short fragment (ignoring times/addresses/prices)."""
        if not raw_text:
            return None
        cleaned = raw_text
        for fragment in (address_notes, date_raw, time_raw):
            if fragment:
                cleaned = cleaned.replace(fragment, " ")
        # Remove target-preceded "instead of X" / "بدل X" old numbers first so "make it 3 instead of 2" -> 3
        cleaned = re.sub(r"(?:instead\s+of|بدل|مش|مو)\s*\d+(?:\.\d+)?", " ", cleaned, flags=re.IGNORECASE)
        # Strip phones, percentages, money/prices, times, addresses/buildings
        cleaned = re.sub(r"\b07[789]\d{7}\b", " ", cleaned)
        cleaned = re.sub(r"\d+(?:\.\d+)?\s*%", " ", cleaned)
        cleaned = re.sub(
            r"\d+(?:\.\d+)?\s*(?:دينار|دنانير|د\.?\s*أ|jod|jd|nis|sar)",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"(?:الساعة|الساعه|ساعة|ساعه|بناء|عمارة|عماره|شارع|طابق|شقة|شقه|رقم)\s*\d+",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"\d+(?:\.\d+)?\s*(?:am|pm|ص|م|صباحا|صباحاً|مساء|مساءً|العصر|المسا|الظهر|الصبح|بليل)",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
        norm = normalize_arabic(cleaned)
        if not norm:
            return None
        m = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])", norm)
        if m:
            try:
                val = float(m.group(1))
                if 0.0 < val <= 100.0:
                    return val
            except ValueError:
                pass
        word_map = (
            ("عشره", 10.0),
            ("خمسه", 5.0),
            ("اربعه", 4.0),
            ("ثلاثه", 3.0),
            ("تلات", 3.0),
            ("ثلاث", 3.0),
            ("ثنتين", 2.0),
            ("اثنتين", 2.0),
            ("اثنين", 2.0),
            ("حبتين", 2.0),
            ("صينيتين", 2.0),
            ("علبتين", 2.0),
            ("كيلوين", 2.0),
            ("واحده", 1.0),
            ("واحد", 1.0),
            ("three", 3.0),
            ("two", 2.0),
            ("one", 1.0),
        )
        for tok, val in word_map:
            if re.search(rf"(?<!\S){re.escape(tok)}(?!\S)", norm):
                return val
        return None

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
            try:
                stt_res = await asyncio.wait_for(
                    asyncio.to_thread(
                        self.stt.transcribe_bytes,
                        audio_bytes=audio_bytes,
                        filename=state.get("audio_filename") or "voice.wav",
                        transcript_hint=state.get("transcript_hint"),
                        provider_override=state.get("stt_provider_override"),
                    ),
                    timeout=max(0.05, self.settings.agent_max_wall_sec),
                )
            except (TimeoutError, Exception) as exc:
                stt_error = f"{type(exc).__name__}: {exc}"
                stt_res = STTResult(
                    transcript="",
                    confidence=0.0,
                    language="ar",
                    duration_sec=0.0,
                    provider="error_fallback" if not isinstance(exc, TimeoutError) else "timeout",
                    low_confidence_gate_triggered=True,
                )
            else:
                stt_error = None
            raw_text = stt_res.transcript
        else:
            stt_error = None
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
                "error": stt_error,
            },
        )
        audit_hashes.append(rec.entry_hash)

        trace = {
            "step": "ingest_stt",
            "provider": stt_res.provider,
            "confidence": stt_res.confidence,
            "low_confidence_gate_triggered": stt_res.low_confidence_gate_triggered,
            "transcript": raw_text,
            "error": stt_error,
        }

        if stt_res.low_confidence_gate_triggered:
            try:
                reply = await asyncio.to_thread(
                    self.s2_responder.format_low_confidence_stt_reply,
                    raw_hint=raw_text or (state.get("transcript_hint") or ""),
                )
            except Exception as exc:
                trace["responder_error"] = f"{type(exc).__name__}: {exc}"
                reply = "الصوت غير واضح أو لم أتمكن من التقاطه جيداً. ممكن تعيد التسجيل أو تكتب طلبك بنص؟"
            dispatches = await self._maybe_send_whatsapp_reply(state, reply)
            return {
                "run_id": run_id,
                "turn_count": turn_count,
                "raw_input_text": raw_text,
                "audio_bytes_b64": None,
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
            "audio_bytes_b64": None,
            "stt_result": stt_res.model_dump(),
            "clarification_needed": False,
            "audit_hashes": audit_hashes,
            "chat_history": [{"role": "user", "text": user_label}] if raw_text else [],
            "trace_events": [trace],
        }

    async def system1_triage_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Run Tier 1 non-autoregressive System 1 triage + context-aware deterministic policy."""
        text = state.get("raw_input_text", "")
        draft_ctx = self._draft_context(state)
        triage_error: str | None = None
        try:
            triage = await asyncio.to_thread(self.s1_router.classify, text, draft_ctx)
        except Exception as exc:
            triage_error = f"{type(exc).__name__}: {exc}"
            triage = await asyncio.to_thread(
                self.s1_router._classify_with_arabic_rules,
                text,
                draft_context=draft_ctx,
            )
        policy = evaluate_routing_policy(triage, text, draft_context=draft_ctx)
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
                "has_active_draft": draft_ctx["has_active_draft"],
                "awaiting_slot": draft_ctx["awaiting_slot"],
                "triage_error": triage_error,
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
                    "draft_context": draft_ctx,
                    "error": triage_error,
                }
            ],
        }

    async def fast_inquiry_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Path 1 (3 steps, zero HITL): Read-only Menu/Zones or Order-Status lookup."""
        text = state.get("raw_input_text", "")
        active_draft = self._load_order_draft(state)
        plan_id = f"plan-{uuid.uuid4().hex[:10]}"
        norm_q = normalize_arabic(text)
        low_q = text.lower()
        is_status_query = any(
            m in norm_q or m in low_q
            for m in (
                "ايه اللي حصل",
                "اتاكد",
                "حاله الطلب",
                "وين طلبي",
                "فين طلبي",
                "order status",
                "what happened to my order",
                "did my order",
                "لل order",
            )
        )
        if is_status_query:
            lang = detect_reply_language(text, state.get("chat_history"))
            pending = self.ledger.get_pending_approval_for_thread(state["thread_id"])
            thread_recs = self.ledger.get_thread_records(state["thread_id"])
            last_decision_rec = next(
                (
                    r
                    for r in reversed(thread_recs)
                    if r.event_type in {"owner_approved_writes", "owner_rejected"}
                ),
                None,
            )
            last_order = await self.gateway.read_customer_last_order(state["customer_phone"])
            if pending:
                card = pending.get("card") or {}
                aid = card.get("approval_id") or pending.get("approval_id") or ""
                reply = (
                    f"Your order ({aid}) is still pending bakery owner approval."
                    if lang == "en"
                    else f"طلبك ({aid}) ما زال بانتظار موافقة مالك المخبز."
                )
            elif last_decision_rec and last_decision_rec.event_type == "owner_rejected":
                aid = str(last_decision_rec.payload.get("approval_id") or "")
                reason = str(last_decision_rec.payload.get("reason") or "")
                if lang == "en":
                    reply = f"Your last order ({aid}) was not confirmed by the owner" + (
                        f" ({reason}). Would you like to place a new order?"
                        if reason
                        else ". Would you like to place a new order?"
                    )
                else:
                    reply = f"آخر طلب لك ({aid}) لم يتم اعتماده من المالك" + (
                        f" ({reason}). بتحب نجهز طلب جديد؟" if reason else ". بتحب نجهز طلب جديد؟"
                    )
            elif last_order:
                oid = str(last_order.get("order_id") or "")
                status_val = str(last_order.get("status") or "confirmed")
                total_val = float(last_order.get("total_jod") or 0.0)
                reply = (
                    f"Your latest order ({oid}) is {status_val} (Total: {total_val:.2f} JOD)."
                    if lang == "en"
                    else f"آخر طلب لك ({oid}) حالته: {status_val} (الإجمالي: {total_val:.2f} د.أ)."
                )
            else:
                reply = (
                    "You don't have a confirmed or pending order on file yet. What would you like to order?"
                    if lang == "en"
                    else "ما في طلب مسجل أو قيد المراجعة حالياً. شو بتحب تطلب اليوم؟"
                )
            dispatches = await self._maybe_send_whatsapp_reply(state, reply)
            return {
                "active_plan_id": plan_id,
                "execution_path": "FAST_INQUIRY",
                "customer_reply": reply,
                "whatsapp_dispatches": dispatches,
                "chat_history": [{"role": "assistant", "text": reply}],
                "trace_events": [{"step": "fast_inquiry", "mode": "order_status", "hitl_bypassed": True}],
            }

        catalog_raw, zones_raw = await asyncio.gather(
            self.gateway.read_menu_catalog(),
            self.gateway.read_delivery_zones(),
        )
        matcher = MenuMatcher(
            catalog_items=[MenuCatalogItem.model_validate(i) for i in catalog_raw],
            delivery_zones=[DeliveryZone.model_validate(z) for z in zones_raw],
        )
        matched_items = matcher.search_menu_for_inquiry(text, top_k=6)
        matched_zones = matcher.search_zones_for_inquiry(text)

        a_hash = stable_args_hash({"query": text})
        fact_rows: list[dict[str, Any]] = [
            {
                "thread_id": state["thread_id"],
                "plan_id": plan_id,
                "fact_key": f"catalog:{it.item_id}",
                "value": {
                    "name_ar": it.name_ar,
                    "name_en": it.name_en,
                    "price_jod": it.price_jod,
                },
                "tool_name": "read_menu_catalog",
                "args_hash": a_hash,
            }
            for it in matched_items
        ]
        fact_rows.append(
            {
                "thread_id": state["thread_id"],
                "plan_id": plan_id,
                "fact_key": "catalog:meta",
                "value": {
                    "total_items": len(matcher.catalog),
                    "shown_items": len(matched_items),
                },
                "tool_name": "read_menu_catalog",
                "args_hash": a_hash,
            }
        )
        fact_rows.extend(
            {
                "thread_id": state["thread_id"],
                "plan_id": plan_id,
                "fact_key": f"zone:{zn.zone_id}",
                "value": {"name_ar": zn.name_ar, "fee_jod": zn.fee_jod},
                "tool_name": "read_delivery_zones",
                "args_hash": a_hash,
            }
            for zn in matched_zones
        )
        self.ledger.record_facts_batch(fact_rows)

        audio_bytes, audio_mime = self._turn_audio(state)
        llm_errors: list[dict[str, Any]] = []
        draft_arg = active_draft if active_draft.is_active() else None
        is_menu_browse = matcher.is_menu_browse_request(text) and not matched_zones
        if is_menu_browse and matched_items:
            lang = detect_reply_language(text, state.get("chat_history"))
            reply = self.s2_responder.format_menu_catalog_reply(
                matched_items,
                lang=lang,
                is_full_menu=matcher.is_full_menu_request(text),
                total_catalog_count=len(matcher.catalog),
                active_draft=draft_arg,
                supported_zones=matcher.zones,
            )
        else:
            try:
                reply = await asyncio.to_thread(
                    self.s2_responder.format_fast_inquiry_reply,
                    raw_question=text,
                    matched_items=matched_items,
                    matched_zones=matched_zones,
                    audio_bytes=audio_bytes,
                    audio_mime=audio_mime,
                    chat_history=state.get("chat_history"),
                    active_draft=draft_arg,
                    supported_zones=matcher.zones,
                )
                llm_errors.extend(getattr(self.s2_responder, "last_llm_errors", []))
            except Exception as exc:
                llm_errors.append({"stage": "fast_inquiry_reply", "error": f"{type(exc).__name__}: {exc}"})
                lang = detect_reply_language(text, state.get("chat_history"))
                if lang == "en":
                    parts = [f"• {i.name_en}: {i.price_jod:.2f} JOD" for i in matched_items]
                    parts.extend([f"• Delivery to {z.name_en}: {z.fee_jod:.2f} JOD" for z in matched_zones])
                    reply = "\n".join(parts) if parts else "How can I help with our menu or delivery zones?"
                else:
                    parts = [f"• {i.name_ar}: {i.price_jod:.2f} د.أ" for i in matched_items]
                    parts.extend([f"• التوصيل إلى {z.name_ar}: {z.fee_jod:.2f} د.أ" for z in matched_zones])
                    reply = "\n".join(parts) if parts else "أهلاً بك! كيف بقدر أساعدك بأسعار المنيو أو التوصيل؟"

        facts = self.ledger.get_facts_for_plan(plan_id)
        grounded_ok, ungrounded = verify_numeric_grounding(reply, facts)
        if not grounded_ok:
            with contextlib.suppress(Exception):
                reply = await asyncio.to_thread(
                    self.s2_responder.format_fast_inquiry_reply,
                    raw_question=text,
                    matched_items=matched_items,
                    matched_zones=matched_zones,
                    audio_bytes=None,
                    chat_history=None,
                    active_draft=draft_arg,
                    supported_zones=matcher.zones,
                )
            grounded_ok2, _ = verify_numeric_grounding(reply, facts)
            if not grounded_ok2:
                lang = detect_reply_language(text, state.get("chat_history"))
                if lang == "en":
                    parts = [f"• {i.name_en}: {i.price_jod:.2f} JOD" for i in matched_items]
                    parts.extend([f"• Delivery to {z.name_en}: {z.fee_jod:.2f} JOD" for z in matched_zones])
                else:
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
                "preserved_active_draft": bool(draft_arg),
                **self._artifact_versions,
            },
        )
        audit_hashes.append(rec.entry_hash)

        out: dict[str, Any] = {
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
                    "preserved_active_draft": bool(draft_arg),
                    "llm_errors": llm_errors,
                }
            ],
        }
        if draft_arg is not None:
            out["order_draft"] = {
                "last_bot_reply": reply,
                "last_bot_reply_hash": compute_reply_hash(reply),
            }
        return out

    async def chitchat_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Concise bakery intro on first turn; direct concise replies matching language."""
        raw_text = state.get("raw_input_text", "")
        is_first_turn = int(state.get("turn_count") or 1) <= 1
        audio_bytes, audio_mime = self._turn_audio(state)
        stt_provider = (state.get("stt_result") or {}).get("provider", "text_direct")
        menu_summary = self.s2_extractor.summarize_catalog_for_prompt(self.menu_matcher.catalog)
        llm_errors: list[dict[str, Any]] = []
        try:
            reply = await asyncio.to_thread(
                self.s2_responder.format_chitchat_reply,
                raw_customer_text=raw_text,
                is_first_turn=is_first_turn,
                audio_bytes=audio_bytes,
                audio_mime=audio_mime,
                chat_history=state.get("chat_history"),
                current_amman_time=self._amman_now_str(),
                stt_provider=str(stt_provider),
                menu_summary=menu_summary,
            )
            llm_errors.extend(getattr(self.s2_responder, "last_llm_errors", []))
        except Exception as exc:
            llm_errors.append({"stage": "chitchat_reply", "error": f"{type(exc).__name__}: {exc}"})
            lang = detect_reply_language(raw_text, state.get("chat_history"))
            if lang == "en":
                reply = (
                    f"Welcome to {self.settings.bakery_name_en}! "
                    "What would you like to order or ask about today?"
                )
            else:
                reply = f"أهلاً بك في {self.settings.bakery_name_ar}! شو بتحب تطلب أو تستفسر اليوم؟"
        dispatches = await self._maybe_send_whatsapp_reply(state, reply)
        return {
            "execution_path": "CHITCHAT_REPLY",
            "customer_reply": reply,
            "whatsapp_dispatches": dispatches,
            "chat_history": [{"role": "assistant", "text": reply}],
            "trace_events": [
                {
                    "step": "chitchat_reply",
                    "audio_attached": bool(audio_bytes),
                    "llm_errors": llm_errors,
                }
            ],
        }

    async def owner_ops_aggregate_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Path 3: Skip customer extraction; aggregate confirmed orders & BOM shortages."""
        confirmed_orders, stock = await asyncio.gather(
            self.gateway.list_orders(status="confirmed"),
            self.gateway.read_inventory(),
        )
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
            "customer_reply": "",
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

        prior_draft = self._load_order_draft(state)
        merged_triggers = list(
            dict.fromkeys([*(policy.allergy_triggers or []), *(prior_draft.allergy_triggers or [])])
        )
        allergy_flag_effective = policy.allergy_flag or prior_draft.allergy_flag
        allergy_banner = (
            f"⚠️ تنبيه حساسية/مكونات: {', '.join(merged_triggers) or 'مراجعة مكونات'}"
            if allergy_flag_effective
            else None
        )
        order_info = (
            f"الطلب المرتبط: {existing_order_id} | الحالة: {last_order['status']} | العربون: {existing_deposit:.2f} دينار"
            if last_order
            else "لا يوجد طلب مسجل مسبقاً لهذا الرقم."
        )
        summary_ar = f"{title_ar}\nرسالة العميل: {state['raw_input_text']}\n{order_info}"
        summary_en = f"Owner escalation ({card_type}) for {state['customer_phone']} | Deposit: {existing_deposit:.2f} JOD"

        resolved_name = (
            prior_draft.customer_name
            or (
                state.get("customer_name")
                if state.get("customer_name") not in (None, "", "عميل", "ضيف")
                else "عميل"
            )
        )
        card = OwnerApprovalCard(
            approval_id=f"ESC-{uuid.uuid4().hex[:8].upper()}",
            run_id=state["run_id"],
            thread_id=state["thread_id"],
            card_type=card_type,
            customer_phone=state["customer_phone"],
            customer_name=resolved_name or "عميل",
            allergy_banner=allergy_banner,
            delivery_address=prior_draft.delivery_address,
            summary_ar=summary_ar,
            summary_en=summary_en,
            existing_order_id=existing_order_id,
            existing_deposit_jod=existing_deposit,
            channel=state.get("channel", "whatsapp"),  # type: ignore[arg-type]
            plan_trace_summary="system1_triage → prepare_escalation",
            created_at=datetime.now(UTC).isoformat(),
        )

        escalation_draft_update: dict[str, Any] = {}
        if allergy_flag_effective:
            escalation_draft_update["allergy_flag"] = True
            if merged_triggers:
                escalation_draft_update["allergy_triggers"] = merged_triggers

        out_esc: dict[str, Any] = {
            "execution_path": "OWNER_ESCALATE",
            "customer_reply": "",
            "existing_order": last_order,
            "approval_card": card.model_dump(),
            "trace_events": [
                {
                    "step": "prepare_escalation",
                    "card_type": card_type,
                    "existing_order_id": existing_order_id,
                    "existing_deposit_jod": existing_deposit,
                    "allergy_flag": allergy_flag_effective,
                }
            ],
        }
        if escalation_draft_update:
            out_esc["order_draft"] = escalation_draft_update
        return out_esc

    def _grounded_reply(self, reply: str, fallback: str, plan_id: str) -> str:
        """Enforce B6 numeric grounding against active fact_ledger rows for plan_id."""
        facts = self.ledger.get_facts_for_plan(plan_id)
        ok, _ = verify_numeric_grounding(reply, facts)
        if ok:
            return reply
        ok_fb, _ = verify_numeric_grounding(fallback, facts)
        return fallback if ok_fb else fallback

    async def agent_plan_execute_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Embedded Agent Subgraph: stateful OrderDraft merging, planning, skeleton, critic & EvidenceBundle."""
        thread_id = state["thread_id"]
        run_id = state["run_id"]
        customer_phone = state["customer_phone"]
        raw_text = state.get("raw_input_text", "")
        chat_history = state.get("chat_history")
        lang = detect_reply_language(raw_text, chat_history)
        triage = System1TriageResult.model_validate(state["triage_result"])
        policy = PolicyDecision.model_validate(state["policy_decision"])
        plan_id = f"plan-{uuid.uuid4().hex[:10]}"

        watchdog = WatchdogTracker(self.settings)
        audit_hashes = list(state.get("audit_hashes") or [])
        trace_events: list[dict[str, Any]] = []
        llm_errors: list[dict[str, Any]] = []
        extraction: Any = None
        prior_draft = self._load_order_draft(state)

        try:
            watchdog.check_plan_rate_limit(self.ledger, thread_id)
            prior_state = None if prior_draft.is_active() else state.get("pending_clarification_state")
            audio_bytes, audio_mime = self._turn_audio(state)
            try:
                extraction = await asyncio.wait_for(
                    asyncio.to_thread(
                        self.s2_extractor.extract,
                        raw_text=raw_text,
                        is_repeat_hint=(triage.intent == "repeat_last_order"),
                        is_edit_hint=(triage.intent == "edit_existing_order"),
                        prior_missing_state=prior_state,
                        audio_bytes=audio_bytes,
                        audio_mime=audio_mime,
                        order_draft=prior_draft.model_dump(),
                    ),
                    timeout=max(0.05, watchdog.remaining_sec()),
                )
                llm_errors.extend(getattr(self.s2_extractor, "last_llm_errors", []))
            except TimeoutError as exc:
                raise WatchdogStopError(
                    "Wall-clock budget exceeded during System 2 extraction",
                    {"max_wall_sec": self.settings.agent_max_wall_sec},
                ) from exc
            except Exception as exc:
                llm_errors.append({"stage": "s2_extractor", "error": f"{type(exc).__name__}: {exc}"})
                extraction = await asyncio.to_thread(
                    self.s2_extractor._deterministic_extract,
                    raw_text=raw_text,
                    is_repeat_hint=(triage.intent == "repeat_last_order"),
                    is_edit_hint=(triage.intent == "edit_existing_order"),
                    injection_detected=False,
                    discount_ignored=False,
                    order_draft=prior_draft.model_dump(),
                )

            existing_order: dict[str, Any] | None = None
            repeat_default_address: str | None = None
            repeat_default_date: str | None = None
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
                    if mode == "delivery":
                        repeat_default_address = (
                            str(existing_order.get("delivery_address") or "").strip()
                            or "العنوان المسجل بالطلب السابق"
                        )
                    repeat_default_date = extraction.requested_date_raw or "اليوم"
                    prev_cust_name = (
                        str(existing_order.get("customer_name") or "").strip()
                        if is_valid_customer_name(existing_order.get("customer_name"))
                        else None
                    )
                    extraction = extraction.model_copy(
                        update={
                            "items": rebuilt_items,
                            "delivery_mode": mode if extraction.delivery_mode == "unknown" else extraction.delivery_mode,
                            "delivery_zone_raw": extraction.delivery_zone_raw or zone_raw,
                            "delivery_address_notes": extraction.delivery_address_notes or repeat_default_address,
                            "requested_date_raw": repeat_default_date,
                            "customer_name": extraction.customer_name or prev_cust_name,
                            "target_order_id": existing_order["order_id"],
                            "missing_fields": [],
                            "clarification_question_ar": None,
                        }
                    )

            # A bare menu mention on a fresh thread ("مسخن", "كنافة") is treated as a menu quote
            # while initializing the OrderDraft (`quantity_explicit=False`) so a follow-up quantity
            # fragment ("2 كيلو") continues the exact order cleanly.
            if (
                not prior_draft.is_active()
                and not extraction.ambiguous_item_query
                and self._is_bare_menu_mention(raw_text, extraction)
            ):
                matched_lines, _unmatched = self.menu_matcher.match_items(extraction.items)
                if matched_lines:
                    zone = (
                        self.menu_matcher.match_zone(extraction.delivery_zone_raw)
                        if extraction.delivery_zone_raw
                        else None
                    )
                    a_hash = stable_args_hash({"query": raw_text})
                    inquiry_facts: list[dict[str, Any]] = [
                        {
                            "thread_id": thread_id,
                            "plan_id": plan_id,
                            "fact_key": f"item:{line.item_id}",
                            "value": {
                                "name_ar": line.name_ar,
                                "quantity": line.quantity,
                                "unit_price_jod": line.unit_price_jod,
                                "line_total_jod": line.line_total_jod,
                            },
                            "tool_name": "match_menu",
                            "args_hash": a_hash,
                        }
                        for line in matched_lines
                    ]
                    if zone is not None:
                        inquiry_facts.append(
                            {
                                "thread_id": thread_id,
                                "plan_id": plan_id,
                                "fact_key": f"zone:{zone.zone_id}",
                                "value": {
                                    "name_ar": zone.name_ar,
                                    "fee_jod": zone.fee_jod,
                                    "available": zone.available,
                                },
                                "tool_name": "lookup_zone_fee",
                                "args_hash": a_hash,
                            }
                        )
                    self.ledger.record_facts_batch(inquiry_facts)
                    if lang == "en":
                        item_lines = [
                            f"• {line.name_en}: {line.unit_price_jod:.2f} JOD"
                            for line in matched_lines
                        ]
                        delivery_line = (
                            f"• Delivery to {zone.name_en}: {zone.fee_jod:.2f} JOD."
                            if zone is not None
                            else "• Delivery varies by zone (2.00–5.00 JOD) or free bakery pickup."
                        )
                        ask_line = "Would you like to order? Please share the quantity and delivery or pickup."
                    else:
                        item_lines = [
                            f"• {line.name_ar}: {line.unit_price_jod:.2f} د.أ"
                            for line in matched_lines
                        ]
                        delivery_line = (
                            f"• التوصيل إلى {zone.name_ar}: {zone.fee_jod:.2f} د.أ."
                            if zone is not None
                            else "• التوصيل حسب المنطقة (2–5 د.أ) أو استلام مجاني من المطبخ."
                        )
                        ask_line = "بتحب تطلبها؟ اكتب الكمية وطريقة التسليم (توصيل لأي منطقة أو استلام)."
                    reply = "\n".join([*item_lines, delivery_line, ask_line])
                    dispatches = await self._maybe_send_whatsapp_reply(state, reply)
                    bare_draft_update: dict[str, Any] = {
                        "items": [
                            OrderDraftItem(
                                sku=line.item_id,
                                name_ar=line.name_ar,
                                name_en=line.name_en,
                                quantity=line.quantity,
                                quantity_explicit=False,
                                is_custom_cake=line.is_custom_cake,
                                servings=line.servings,
                                custom_inscription=line.custom_inscription,
                                allergy_exclusions=list(line.allergy_exclusions),
                            ).model_dump()
                            for line in matched_lines
                        ],
                        "quantity_explicit": False,
                        "awaiting_slot": "quantity",
                        "record_asked_slot": "quantity",
                        "last_bot_reply": reply,
                        "last_bot_reply_hash": compute_reply_hash(reply),
                    }
                    if is_valid_customer_name(state.get("customer_name")):
                        bare_draft_update["customer_name"] = str(state.get("customer_name")).strip()
                    if zone is not None and zone.available:
                        bare_draft_update["fulfillment_method"] = "delivery"
                        bare_draft_update["delivery_zone"] = zone.name_ar
                        bare_draft_update["zone_id"] = zone.zone_id
                        bare_draft_update["delivery_zone_id"] = zone.zone_id
                        bare_draft_update["delivery_fee_jod"] = zone.fee_jod
                    return {
                        "active_plan_id": plan_id,
                        "planner_mode": self.last_planner_mode,
                        "active_phases": ["INQUIRY"],
                        "extraction_result": extraction.model_dump(),
                        "pending_clarification_state": extraction.model_dump(),
                        "order_draft": self._emit_draft_update(
                            state, prior_draft, bare_draft_update
                        ),
                        "clarification_needed": False,
                        "execution_path": "AGENT_MENU_INQUIRY",
                        "customer_reply": reply,
                        "matched_lines": [line.model_dump() for line in matched_lines],
                        "delivery_zone": zone.model_dump() if zone else None,
                        "whatsapp_dispatches": dispatches,
                        "audit_hashes": audit_hashes,
                        "chat_history": [{"role": "assistant", "text": reply}],
                        "trace_events": [
                            {
                                "step": "agent_menu_inquiry",
                                "items": [line.item_id for line in matched_lines],
                                "zone": zone.zone_id if zone else None,
                                "llm_errors": llm_errors,
                            }
                        ],
                    }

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
            if prior_draft.is_active() and "order" not in {sg.kind for sg in initial_subgoals}:
                initial_subgoals = [
                    SubGoal(id="sg_draft_order", kind="order", description=raw_text),
                    *[sg for sg in initial_subgoals if sg.kind != "out_of_scope"],
                ]
            initial_phases = compute_active_phases(initial_subgoals)

            use_fast_det_planner = (
                isinstance(self.planner, GeminiPlanner)
                and not extraction.is_repeat_order
                and not extraction.is_edit_order
                and len(initial_subgoals) <= 1
            )
            active_planner = self.det_planner if use_fast_det_planner else self.planner
            plan_kwargs = dict(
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
            if isinstance(active_planner, GeminiPlanner):
                try:
                    plan = await asyncio.wait_for(
                        active_planner.create_plan(**plan_kwargs),
                        timeout=min(12.0, max(1.0, watchdog.remaining_sec() - 2.0)),
                    )
                except TimeoutError:
                    llm_errors.append({"stage": "planner", "error_type": "timeout", "detail": "Live planner capped; used deterministic planner"})
                    plan = await self.det_planner.create_plan(**plan_kwargs)
            else:
                plan = await active_planner.create_plan(**plan_kwargs)
            llm_errors.extend(getattr(self.planner, "last_llm_errors", []))
            self.last_planner_mode = (
                "deterministic_fallback"
                if plan.model_used == "deterministic_fallback"
                else (
                    "sandbase"
                    if plan.model_used.startswith("sandbase")
                    else (
                        "coarena"
                        if plan.model_used.startswith("coarena")
                        else ("cloudflare" if plan.model_used.startswith("cloudflare") else "gemini")
                    )
                )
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
                    "llm_errors": llm_errors,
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
                    "llm_errors": llm_errors,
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
            has_order_goal = ("order" in sub_kinds) or prior_draft.is_active()
            has_inquiry_goal = "inquiry" in sub_kinds
            has_cancel_goal = "cancel_request" in sub_kinds or "complaint" in sub_kinds
            has_oos_only = sub_kinds == {"out_of_scope"} and not prior_draft.is_active()

            if has_oos_only:
                if lang == "en":
                    reply = (
                        f"I'm specialized in home-bakery orders and menu/delivery help at {self.settings.bakery_name_en}. "
                        "What would you like to order or ask about?"
                    )
                else:
                    reply = (
                        "أهلاً بك! تخصصنا في الطلبات والمخبوزات والحلويات المنزلية في عمّان والضواحي. "
                        "كيف بقدر أساعدك بطلب كنافة، معمول، كيكة، أو الاستفسار عن الأسعار والتوصيل؟"
                    )
                dispatches = await self._maybe_send_whatsapp_reply(state, reply)
                return {
                    "active_plan_id": plan.plan_id,
                    "agent_plan": self._select_persisted_plan(state, plan),
                    "planner_mode": self.last_planner_mode,
                    "active_phases": active_phases,
                    "execution_path": "AGENT_OUT_OF_SCOPE",
                    "clarification_needed": False,
                    "customer_reply": reply,
                    "whatsapp_dispatches": dispatches,
                    "audit_hashes": audit_hashes,
                    "chat_history": [{"role": "assistant", "text": reply}],
                    "trace_events": [
                        {
                            "step": "agent_plan_execute",
                            "plan_id": plan.plan_id,
                            "mode": "out_of_scope",
                            "llm_errors": llm_errors,
                        }
                    ],
                }

            inquiry_lines: list[str] = []
            for s in plan.steps:
                out = step_outputs.get(s.id)
                if s.tool == "lookup_zone_fee" and isinstance(out, dict) and out.get("found") and out.get("zone"):
                    z_info = out["zone"]
                    if lang == "en":
                        inquiry_lines.append(
                            f"• Delivery to {z_info['name_en']}: {float(z_info['fee_jod']):.2f} JOD (~{z_info.get('estimated_minutes', 45)} min)."
                        )
                    else:
                        inquiry_lines.append(
                            f"• التوصيل إلى {z_info['name_ar']}: {float(z_info['fee_jod']):.2f} د.أ (تقريباً {z_info.get('estimated_minutes', 45)} دقيقة)."
                        )
                elif s.tool == "match_menu" and isinstance(out, dict) and out.get("inquiry_matches"):
                    for m_it in out["inquiry_matches"][:2]:
                        if lang == "en":
                            inquiry_lines.append(
                                f"• {m_it['name_en']}: {float(m_it['price_jod']):.2f} JOD ({m_it['unit']})."
                            )
                        else:
                            inquiry_lines.append(
                                f"• {m_it['name_ar']}: {float(m_it['price_jod']):.2f} د.أ ({m_it['unit']})."
                            )

            if has_inquiry_goal and not has_order_goal and not has_cancel_goal:
                default_q = (
                    "I can check item prices and delivery zone fees for you. Which item or area would you like to check?"
                    if lang == "en"
                    else "يمكنني تزويدك بأسعار الأصناف ورسوم التوصيل. أي صنف أو منطقة تهمك؟"
                )
                reply_raw = "\n".join(dict.fromkeys(inquiry_lines)) or default_q
                reply = self._grounded_reply(reply_raw, reply_raw, plan.plan_id)
                dispatches = await self._maybe_send_whatsapp_reply(state, reply)
                return {
                    "active_plan_id": plan.plan_id,
                    "agent_plan": self._select_persisted_plan(state, plan),
                    "planner_mode": self.last_planner_mode,
                    "active_phases": active_phases,
                    "execution_path": "AGENT_INQUIRY",
                    "clarification_needed": False,
                    "customer_reply": reply,
                    "whatsapp_dispatches": dispatches,
                    "audit_hashes": audit_hashes,
                    "chat_history": [{"role": "assistant", "text": reply}],
                    "trace_events": [
                        {
                            "step": "agent_plan_execute",
                            "plan_id": plan.plan_id,
                            "mode": "inquiry",
                            "llm_errors": llm_errors,
                        }
                    ],
                }

            # ------------------------------------------------------------------
            # Zone Matcher Gate + Stateful OrderDraft Merge + Deterministic Gate
            # ------------------------------------------------------------------
            turn_zone: DeliveryZone | None = None
            if extraction.delivery_zone_raw:
                turn_zone = self.menu_matcher.match_zone(extraction.delivery_zone_raw)

            turn_matched, raw_unmatched = self.menu_matcher.match_items(extraction.items)
            ambig_query = extraction.ambiguous_item_query
            ambig_candidates: list[MenuCatalogItem] = []
            if ambig_query:
                ambig_candidates = self.menu_matcher.is_ambiguous_item_query(ambig_query) or []
                if not ambig_candidates:
                    # Never let an empty-candidate ambiguous_item_query cause a loop
                    probe_matched, probe_unmatched = self.menu_matcher.match_items(
                        [ExtractedItem(raw_name=ambig_query, quantity=1.0, quantity_explicit=False)]
                    )
                    if probe_matched:
                        turn_matched.extend(probe_matched)
                    elif (
                        probe_unmatched
                        and not is_frustration_or_insult(ambig_query)
                        and len(ambig_query.split()) <= 3
                    ):
                        raw_unmatched.extend(probe_unmatched)
                    ambig_query = None

            true_unmatched: list[str] = []
            for u in raw_unmatched:
                cand_u = self.menu_matcher.is_ambiguous_item_query(u)
                if cand_u:
                    if not ambig_query:
                        ambig_query = u
                        ambig_candidates = cand_u
                else:
                    true_unmatched.append(u)

            if not turn_matched and not ambig_query and not true_unmatched:
                direct_cand = self.menu_matcher.is_ambiguous_item_query(raw_text)
                if direct_cand:
                    ambig_query = normalize_arabic(raw_text) or raw_text.strip()
                    ambig_candidates = direct_cand

            # Pure unmatched item when NO confirmed items exist anywhere
            if (
                has_order_goal
                and true_unmatched
                and not turn_matched
                and not prior_draft.items
                and not ambig_query
            ):
                unmatched_lbl = ", ".join(true_unmatched) if lang == "en" else "، ".join(true_unmatched)
                q_item = render_slot_question(
                    "item",
                    lang=lang,
                    ask_count=int(prior_draft.slot_ask_counts.get("item", 0)),
                )
                reply = (
                    f"Sorry, we don't offer \"{unmatched_lbl}\" — we're a home bakery/kitchen "
                    f"(custom cakes, kunafa, maamoul, pastries & homemade dishes).\n{q_item}"
                    if lang == "en"
                    else f"عذراً، «{unmatched_lbl}» غير متوفر لدينا — نحن مخبز ومطبخ بيتي "
                    f"(كيكات مناسبات، كنافة، معمول، معجنات، وطبخ بيتي).\n{q_item}"
                )
                draft_err_update: dict[str, Any] = {
                    "awaiting_slot": "item",
                    "record_asked_slot": "item",
                    "last_bot_reply": reply,
                    "last_bot_reply_hash": compute_reply_hash(reply),
                }
                if extraction.delivery_mode == "pickup":
                    draft_err_update["fulfillment_method"] = "pickup"
                    draft_err_update["delivery_fee_jod"] = 0.0
                    draft_err_update["clear_rejected_zone_query"] = True
                elif turn_zone is not None and turn_zone.available and turn_zone.zone_id != "PICKUP":
                    draft_err_update["fulfillment_method"] = "delivery"
                    draft_err_update["delivery_zone"] = turn_zone.name_ar
                    draft_err_update["zone_id"] = turn_zone.zone_id
                    draft_err_update["delivery_zone_id"] = turn_zone.zone_id
                    draft_err_update["delivery_fee_jod"] = turn_zone.fee_jod
                    draft_err_update["clear_rejected_zone_query"] = True
                elif extraction.delivery_mode == "delivery":
                    draft_err_update["fulfillment_method"] = "delivery"
                dispatches = await self._maybe_send_whatsapp_reply(state, reply)
                return {
                    "active_plan_id": plan.plan_id,
                    "agent_plan": self._select_persisted_plan(state, plan),
                    "planner_mode": self.last_planner_mode,
                    "active_phases": active_phases,
                    "extraction_result": extraction.model_dump(),
                    "pending_clarification_state": None,
                    "order_draft": self._emit_draft_update(
                        state, prior_draft, draft_err_update
                    ),
                    "matched_lines": [],
                    "unmatched_queries": true_unmatched,
                    "clarification_needed": True,
                    "execution_path": "ORDER_SLOT_FILL",
                    "customer_reply": reply,
                    "whatsapp_dispatches": dispatches,
                    "audit_hashes": audit_hashes,
                    "chat_history": [{"role": "assistant", "text": reply}],
                    "trace_events": [
                        {
                            "step": "agent_plan_execute",
                            "plan_id": plan.plan_id,
                            "unmatched": true_unmatched,
                            "llm_errors": llm_errors,
                        }
                    ],
                }

            draft_update: dict[str, Any] = {}
            unavailable_zone_obj: DeliveryZone | None = None
            if extraction.delivery_mode == "pickup":
                draft_update["fulfillment_method"] = "pickup"
                draft_update["delivery_fee_jod"] = 0.0
                draft_update["clear_rejected_zone_query"] = True
            elif turn_zone is not None and turn_zone.available and turn_zone.zone_id != "PICKUP":
                draft_update["fulfillment_method"] = "delivery"
                draft_update["delivery_zone"] = turn_zone.name_ar
                draft_update["zone_id"] = turn_zone.zone_id
                draft_update["delivery_zone_id"] = turn_zone.zone_id
                draft_update["delivery_fee_jod"] = turn_zone.fee_jod
                draft_update["clear_rejected_zone_query"] = True
            elif extraction.delivery_zone_raw and (turn_zone is None or not turn_zone.available):
                # Zone Matcher Gate rejection: keep all other slots intact, do NOT store invalid zone
                draft_update["fulfillment_method"] = "delivery"
                if turn_zone is not None and not turn_zone.available:
                    unavailable_zone_obj = turn_zone
                    draft_update["rejected_zone_query"] = (
                        turn_zone.name_en if lang == "en" else turn_zone.name_ar
                    )
                    a_hash_uz = stable_args_hash({"zone": turn_zone.zone_id})
                    self.ledger.record_facts_batch(
                        [
                            {
                                "thread_id": thread_id,
                                "plan_id": plan.plan_id,
                                "fact_key": f"zone:{turn_zone.zone_id}",
                                "value": {
                                    "name_ar": turn_zone.name_ar,
                                    "name_en": turn_zone.name_en,
                                    "fee_jod": turn_zone.fee_jod,
                                    "available": False,
                                },
                                "tool_name": "lookup_zone_fee",
                                "args_hash": a_hash_uz,
                            }
                        ]
                    )
                else:
                    draft_update["rejected_zone_query"] = extraction.delivery_zone_raw.strip()
            elif extraction.delivery_mode == "delivery":
                draft_update["fulfillment_method"] = "delivery"

            if (
                extraction.delivery_address_notes
                and draft_update.get("fulfillment_method") != "pickup"
                and (
                    draft_update.get("fulfillment_method") == "delivery"
                    or prior_draft.fulfillment_method != "pickup"
                )
            ):
                draft_update["delivery_address"] = extraction.delivery_address_notes

            if extraction.requested_date_raw:
                draft_update["requested_date_raw"] = extraction.requested_date_raw
                if (
                    prior_draft.requested_date_raw
                    and extraction.requested_date_raw != prior_draft.requested_date_raw
                ):
                    draft_update["clear_requested_datetime"] = True
            if extraction.requested_time_raw:
                draft_update["requested_time_raw"] = extraction.requested_time_raw
                if (
                    prior_draft.requested_time_raw
                    and extraction.requested_time_raw != prior_draft.requested_time_raw
                ):
                    draft_update["clear_requested_datetime"] = True
            if repeat_default_date and not draft_update.get("requested_date_raw"):
                draft_update["requested_date_raw"] = repeat_default_date

            if extraction.customer_name and is_valid_customer_name(extraction.customer_name):
                draft_update["customer_name"] = extraction.customer_name.strip()
            elif (
                (turn_matched or prior_draft.items)
                and not prior_draft.has_valid_customer_name()
                and is_valid_customer_name(state.get("customer_name"))
            ):
                draft_update["customer_name"] = str(state.get("customer_name")).strip()

            if extraction.customer_phone:
                draft_update["customer_phone"] = extraction.customer_phone

            if extraction.cake_inscription and str(extraction.cake_inscription).strip():
                draft_update["cake_inscription"] = str(extraction.cake_inscription).strip()
            else:
                for line in turn_matched:
                    if line.is_custom_cake and line.custom_inscription:
                        draft_update["cake_inscription"] = line.custom_inscription
                        break

            exclusions_in_turn = [ex for line in turn_matched for ex in line.allergy_exclusions]
            turn_allergy = bool(policy.allergy_flag or exclusions_in_turn)
            if turn_allergy:
                draft_update["allergy_flag"] = True
                merged_t_triggers = list(
                    dict.fromkeys([*(policy.allergy_triggers or []), *exclusions_in_turn])
                )
                if merged_t_triggers:
                    draft_update["allergy_triggers"] = merged_t_triggers
                if policy.allergy_triggers or exclusions_in_turn:
                    draft_update["allergy_notes"] = ", ".join(merged_t_triggers)

            if extraction.injection_detected:
                draft_update["injection_detected"] = True
            if extraction.discount_request_ignored:
                draft_update["discount_request_ignored"] = True
            if has_cancel_goal:
                draft_update["cancel_requested"] = True

            norm_raw = normalize_arabic(raw_text)
            low_raw = raw_text.lower()
            is_item_replacement = (
                "بدل" in norm_raw
                or "بديل" in norm_raw
                or "instead" in low_raw
                or "غيرت رايي" in norm_raw
                or "changed my mind" in low_raw
            )

            if turn_matched:
                qty_exp_by_idx = [
                    bool(it.quantity_explicit) for it in extraction.items
                ]
                draft_items_payload = [
                    OrderDraftItem(
                        sku=line.item_id,
                        name_ar=line.name_ar,
                        name_en=line.name_en,
                        quantity=line.quantity,
                        quantity_explicit=(
                            qty_exp_by_idx[idx] if idx < len(qty_exp_by_idx) else True
                        ),
                        is_custom_cake=line.is_custom_cake,
                        servings=line.servings,
                        custom_inscription=line.custom_inscription,
                        allergy_exclusions=list(line.allergy_exclusions),
                    ).model_dump()
                    for idx, line in enumerate(turn_matched)
                ]
                draft_update["items"] = draft_items_payload
                if is_item_replacement:
                    draft_update["replace_items"] = True
                draft_update["quantity_explicit"] = all(
                    bool(it["quantity_explicit"]) for it in draft_items_payload
                )
            elif prior_draft.items and not ambig_query:
                has_unit_token = bool(
                    re.search(
                        r"(?<!\S)(?:كيلو|كغ|صينيه|حبه|علبه|بوكس|سدر|kg|kilo|tray|trays|box)(?!\S)",
                        norm_raw,
                        re.IGNORECASE,
                    )
                )
                if (
                    not prior_draft.quantity_explicit
                    or prior_draft.awaiting_slot == "quantity"
                    or is_item_replacement
                    or has_unit_token
                    or extraction.self_correction_resolved
                ):
                    qty_override = self._extract_quantity_fragment(
                        raw_text,
                        address_notes=extraction.delivery_address_notes,
                        date_raw=extraction.requested_date_raw,
                        time_raw=extraction.requested_time_raw,
                    )
                    if qty_override is not None:
                        updated_last = prior_draft.items[-1].model_copy(
                            update={"quantity": qty_override, "quantity_explicit": True}
                        )
                        replaced_list = [*prior_draft.items[:-1], updated_last]
                        draft_update["items"] = [it.model_dump() for it in replaced_list]
                        draft_update["replace_items"] = True
                        draft_update["quantity_explicit"] = all(
                            it.quantity_explicit for it in replaced_list
                        )

            if prior_draft.ambiguous_item_query and not prior_draft.ambiguous_candidates:
                draft_update["clear_ambiguous_item"] = True

            if ambig_query and ambig_candidates and not turn_matched:
                draft_update["ambiguous_item_query"] = ambig_query
                draft_update["ambiguous_candidates"] = [
                    {
                        "item_id": c.item_id,
                        "name_ar": c.name_ar,
                        "name_en": c.name_en,
                        "price_jod": c.price_jod,
                    }
                    for c in ambig_candidates[:4]
                ]

            merged_dict = merge_order_draft(prior_draft.model_dump(), draft_update) or {}
            merged_draft = OrderDraft.model_validate(merged_dict)
            merged_lines = self._materialize_matched_lines(merged_draft)

            resolved_zone: DeliveryZone | None = None
            if merged_draft.fulfillment_method == "pickup":
                resolved_zone = self.menu_matcher.get_zone("PICKUP")
            elif merged_draft.zone_id:
                resolved_zone = self.menu_matcher.get_zone(merged_draft.zone_id)
            elif merged_draft.delivery_zone:
                resolved_zone = self.menu_matcher.match_zone(merged_draft.delivery_zone)

            merged_delivery_mode: DeliveryMode = (
                merged_draft.fulfillment_method
                if merged_draft.fulfillment_method in {"delivery", "pickup"}
                else "unknown"
            )
            missing_slots = merged_draft.missing_slots()

            user_gave_new_info = (
                [it.model_dump() for it in merged_draft.items] != [it.model_dump() for it in prior_draft.items]
                or merged_draft.ambiguous_item_query != prior_draft.ambiguous_item_query
                or merged_draft.fulfillment_method != prior_draft.fulfillment_method
                or merged_draft.delivery_zone != prior_draft.delivery_zone
                or merged_draft.zone_id != prior_draft.zone_id
                or merged_draft.delivery_address != prior_draft.delivery_address
                or merged_draft.requested_date_raw != prior_draft.requested_date_raw
                or merged_draft.requested_time_raw != prior_draft.requested_time_raw
                or (
                    bool(extraction.customer_name)
                    and merged_draft.customer_name != prior_draft.customer_name
                )
                or merged_draft.cake_inscription != prior_draft.cake_inscription
                or merged_draft.allergy_flag != prior_draft.allergy_flag
                or merged_draft.injection_detected != prior_draft.injection_detected
                or merged_draft.quantity_explicit != prior_draft.quantity_explicit
            )

            # Customer Echo Confirmation check (pure confirmation vs edit/mixed reply)
            if (
                prior_draft.awaiting_slot == "customer_confirmation"
                and not missing_slots
                and not merged_draft.rejected_zone_query
                and is_pure_customer_confirmation(raw_text, has_extracted_edits=user_gave_new_info)
            ):
                draft_update["customer_confirmed"] = True
                merged_dict = merge_order_draft(prior_draft.model_dump(), draft_update) or {}
                merged_draft = OrderDraft.model_validate(merged_dict)
                merged_lines = self._materialize_matched_lines(merged_draft)

            merged_extraction = extraction.model_copy(
                update={
                    "items": [
                        ExtractedItem(
                            raw_name=line.name_ar,
                            quantity=line.quantity,
                            unit=line.unit,
                            servings=line.servings,
                            custom_inscription=line.custom_inscription,
                            allergy_exclusions=list(line.allergy_exclusions),
                        )
                        for line in merged_lines
                    ],
                    "ambiguous_item_query": merged_draft.ambiguous_item_query,
                    "delivery_mode": merged_delivery_mode,
                    "delivery_zone_raw": (
                        resolved_zone.name_ar
                        if resolved_zone
                        else merged_draft.delivery_zone
                    ),
                    "delivery_address_notes": merged_draft.delivery_address,
                    "requested_date_raw": merged_draft.requested_date_raw,
                    "requested_time_raw": merged_draft.requested_time_raw,
                    "customer_name": merged_draft.customer_name,
                    "customer_phone": merged_draft.customer_phone,
                    "cake_inscription": merged_draft.cake_inscription,
                    "missing_fields": [],
                    "clarification_question_ar": None,
                    "injection_detected": merged_draft.injection_detected,
                    "discount_request_ignored": merged_draft.discount_request_ignored,
                }
            )

            # Record known items/zone/candidates/address into fact_ledger for B6 grounding on all replies
            slot_fact_rows: list[dict[str, Any]] = []
            a_hash_slot = stable_args_hash({"plan": plan.plan_id})
            for line in merged_lines:
                slot_fact_rows.append(
                    {
                        "thread_id": thread_id,
                        "plan_id": plan.plan_id,
                        "fact_key": f"item:{line.item_id}",
                        "value": {
                            "name_ar": line.name_ar,
                            "name_en": line.name_en,
                            "unit_price_jod": line.unit_price_jod,
                            "line_total_jod": line.line_total_jod,
                            "quantity": line.quantity,
                        },
                        "tool_name": "match_menu",
                        "args_hash": a_hash_slot,
                    }
                )
            for cand in ambig_candidates[:4]:
                slot_fact_rows.append(
                    {
                        "thread_id": thread_id,
                        "plan_id": plan.plan_id,
                        "fact_key": f"cand:{cand.item_id}",
                        "value": {
                            "name_ar": cand.name_ar,
                            "name_en": cand.name_en,
                            "price_jod": cand.price_jod,
                        },
                        "tool_name": "match_menu",
                        "args_hash": a_hash_slot,
                    }
                )
            if resolved_zone is not None:
                slot_fact_rows.append(
                    {
                        "thread_id": thread_id,
                        "plan_id": plan.plan_id,
                        "fact_key": f"zone:{resolved_zone.zone_id}",
                        "value": {
                            "name_ar": resolved_zone.name_ar,
                            "name_en": resolved_zone.name_en,
                            "fee_jod": resolved_zone.fee_jod,
                            "available": resolved_zone.available,
                        },
                        "tool_name": "lookup_zone_fee",
                        "args_hash": a_hash_slot,
                    }
                )
            if merged_draft.delivery_address:
                slot_fact_rows.append(
                    {
                        "thread_id": thread_id,
                        "plan_id": plan.plan_id,
                        "fact_key": "delivery_address",
                        "value": merged_draft.delivery_address,
                        "tool_name": "order_draft",
                        "args_hash": a_hash_slot,
                    }
                )
            if slot_fact_rows:
                self.ledger.record_facts_batch(slot_fact_rows)

            extra_notes: list[str] = list(inquiry_lines)
            if merged_draft.injection_detected or merged_draft.discount_request_ignored:
                extra_notes.append(
                    "Catalog prices are fixed — manual discounts cannot be applied."
                    if lang == "en"
                    else "ملاحظة: الأسعار ثابتة حسب المنيو ولا يمكن تطبيق خصومات يدوية."
                )
            if turn_allergy or merged_draft.allergy_flag:
                extra_notes.append(
                    "We'll forward your allergy note to the bakery owner for manual safety review (we cannot guarantee allergen-free prep)."
                    if lang == "en"
                    else "ملاحظة: رح نرفع تنبيه الحساسية لصاحب المخبز للمراجعة اليدوية قبل التأكيد (بدون ضمان خلو تام من الآثار)."
                )
            extra_ctx = "\n".join(extra_notes).strip()

            # Compute read-only deterministic quote when all required slots are filled
            quote_pricing: PricingBreakdown | None = None
            quote_oven_slot: OvenSlotCheckResult | None = None
            current_summary_hash: str | None = None
            if (
                has_order_goal
                and not missing_slots
                and not merged_draft.rejected_zone_query
                and merged_lines
                and not true_unmatched
            ):
                quote_pricing = PricingEngine.calculate(
                    merged_lines, merged_delivery_mode, resolved_zone
                )
                quote_oven_slot = self.scheduler.evaluate_slot(
                    lines=merged_lines,
                    catalog_lookup={c.item_id: c for c in self.menu_matcher.catalog},
                    date_raw=merged_draft.requested_date_raw,
                    time_raw=merged_draft.requested_time_raw,
                    existing_bookings=await self.gateway.list_oven_bookings(),
                )
                if not quote_oven_slot.available and not quote_oven_slot.suggested_slots:
                    ns_q = await self.tool_registry.invoke(
                        "nearest_slots",
                        {
                            "lines": [m.model_dump() for m in merged_lines],
                            "date_raw": merged_draft.requested_date_raw,
                            "time_raw": merged_draft.requested_time_raw,
                        },
                    )
                    quote_oven_slot = quote_oven_slot.model_copy(
                        update={"suggested_slots": ns_q.get("suggested_slots", [])}
                    )
                if not merged_draft.requested_datetime:
                    draft_update["requested_datetime"] = quote_oven_slot.requested_slot_start
                    merged_draft = merged_draft.model_copy(
                        update={"requested_datetime": quote_oven_slot.requested_slot_start}
                    )
                current_summary_hash = compute_order_summary_hash(
                    merged_draft,
                    quote_pricing,
                    resolved_slot_start=quote_oven_slot.requested_slot_start,
                )

            if has_order_goal and not true_unmatched:
                gate_decision = evaluate_slot_gate(
                    draft=merged_draft,
                    supported_zones=self.menu_matcher.zones,
                    lang=lang,
                    current_summary_hash=current_summary_hash,
                    ambiguous_candidates=ambig_candidates,
                )
                trace_events.append(
                    {
                        "step": "slot_gate",
                        "action": gate_decision.action,
                        "target_slot": gate_decision.target_slot,
                        "missing_slots": gate_decision.missing_slots,
                        "ask_count": gate_decision.ask_count,
                        "rejected_zone_query": gate_decision.rejected_zone_query,
                        "summary_hash": gate_decision.summary_hash,
                    }
                )

                if gate_decision.action in {"UNSUPPORTED_ZONE", "ASK_SLOT"}:
                    item_prices = {line.item_id: line.unit_price_jod for line in merged_lines}
                    effective_extra = extra_ctx
                    frustrated_empty = (
                        is_frustration_or_insult(raw_text)
                        and not turn_matched
                        and not user_gave_new_info
                    )
                    if frustrated_empty:
                        apology_note = (
                            "Sorry for the confusion! Let's sort your order quickly (or reply \"full menu\" to see all items)."
                            if lang == "en"
                            else "آسف على اللخبطة! خلينا نرتب طلبك بشكل سريع (أو اكتب «المنيو الكامل» لعرض كل الأصناف)."
                        )
                        effective_extra = (
                            f"{apology_note}\n{effective_extra}".strip()
                            if effective_extra
                            else apology_note
                        )
                    elif (
                        gate_decision.target_slot == "item"
                        and not turn_matched
                        and not prior_draft.items
                        and not ambig_query
                        and not any(
                            w in norm_raw or w in low_raw
                            for w in ("اطلب", "طلب تاني", "طلب ثاني", "طلب جديد", "order", "بدي اطلب", "عاوز اطلب")
                        )
                        and len(raw_text.split()) >= 2
                    ):
                        off_menu_note = (
                            "Sorry, we don't carry that item — we're a home bakery/kitchen (custom cakes, kunafa, maamoul, pastries & homemade dishes)."
                            if lang == "en"
                            else "عذراً، هذا الصنف غير متوفر لدينا — نحن مخبز ومطبخ بيتي (كيكات مناسبات، كنافة، معمول، معجنات، وطبخ بيتي)."
                        )
                        effective_extra = (
                            f"{off_menu_note}\n{effective_extra}".strip()
                            if effective_extra
                            else off_menu_note
                        )
                    slot_reply = self.s2_responder.format_gate_reply(
                        decision=gate_decision,
                        draft=merged_draft,
                        zone_fee_jod=resolved_zone.fee_jod if resolved_zone else None,
                        item_prices=item_prices,
                        extra_context=effective_extra,
                        include_ack=bool(user_gave_new_info) and not frustrated_empty,
                    )
                    grounded_slot = self._grounded_reply(slot_reply, gate_decision.message, plan.plan_id)
                    reply, repeated_guarded = self._apply_anti_repetition_guard(
                        candidate_reply=grounded_slot,
                        prior_draft=prior_draft,
                        merged_draft=merged_draft,
                        raw_text=raw_text,
                        user_gave_new_info=user_gave_new_info,
                        missing_slots=gate_decision.missing_slots,
                        zone_fee_jod=resolved_zone.fee_jod if resolved_zone else None,
                        item_prices=item_prices,
                        chat_history=chat_history,
                        gate_decision=gate_decision,
                        supported_zones=self.menu_matcher.zones,
                        ambiguous_candidates=ambig_candidates,
                    )
                    if gate_decision.target_slot:
                        draft_update["awaiting_slot"] = gate_decision.target_slot
                        draft_update["record_asked_slot"] = gate_decision.target_slot
                    draft_update["last_bot_reply"] = reply
                    draft_update["last_bot_reply_hash"] = compute_reply_hash(reply)
                    dispatches = await self._maybe_send_whatsapp_reply(state, reply)
                    zone_out = (
                        unavailable_zone_obj.model_dump()
                        if unavailable_zone_obj is not None
                        else (resolved_zone.model_dump() if resolved_zone else None)
                    )
                    return {
                        "active_plan_id": plan.plan_id,
                        "agent_plan": self._select_persisted_plan(state, plan),
                        "planner_mode": self.last_planner_mode,
                        "active_phases": active_phases,
                        "extraction_result": merged_extraction.model_dump(),
                        "pending_clarification_state": merged_extraction.model_dump(),
                        "order_draft": self._emit_draft_update(
                            state, prior_draft, draft_update
                        ),
                        "matched_lines": [line.model_dump() for line in merged_lines],
                        "unmatched_queries": true_unmatched,
                        "delivery_zone": zone_out,
                        "clarification_needed": True,
                        "execution_path": "ORDER_SLOT_FILL",
                        "customer_reply": reply,
                        "existing_order": existing_order,
                        "whatsapp_dispatches": dispatches,
                        "audit_hashes": audit_hashes,
                        "chat_history": [{"role": "assistant", "text": reply}],
                        "trace_events": [
                            *trace_events,
                            {
                                "step": "agent_plan_execute",
                                "plan_id": plan.plan_id,
                                "gate_action": gate_decision.action,
                                "target_slot": gate_decision.target_slot,
                                "missing_slots": gate_decision.missing_slots,
                                "clarification_requested": True,
                                "anti_repetition_triggered": repeated_guarded,
                                "llm_errors": llm_errors,
                            },
                        ],
                    }

                if (
                    gate_decision.action == "NEEDS_CUSTOMER_CONFIRMATION"
                    and quote_pricing is not None
                    and quote_oven_slot is not None
                    and current_summary_hash is not None
                ):
                    # Record deterministic read-only quote facts for B6 numeric grounding
                    quote_fact_rows: list[dict[str, Any]] = [
                        {
                            "thread_id": thread_id,
                            "plan_id": plan.plan_id,
                            "fact_key": fk,
                            "value": val,
                            "tool_name": "price_order",
                            "args_hash": a_hash_slot,
                        }
                        for fk, val in (
                            ("subtotal_jod", quote_pricing.subtotal_jod),
                            ("delivery_fee_jod", quote_pricing.delivery_fee_jod),
                            ("total_jod", quote_pricing.total_jod),
                            ("deposit_required_jod", quote_pricing.deposit_required_jod),
                            ("remaining_on_delivery_jod", quote_pricing.remaining_on_delivery_jod),
                            ("discount_applied_jod", quote_pricing.discount_applied_jod),
                        )
                    ]
                    quote_fact_rows.append(
                        {
                            "thread_id": thread_id,
                            "plan_id": plan.plan_id,
                            "fact_key": "oven_slot_start",
                            "value": quote_oven_slot.requested_slot_start,
                            "tool_name": "find_oven_slots",
                            "args_hash": a_hash_slot,
                        }
                    )
                    if not quote_oven_slot.available and quote_oven_slot.suggested_slots:
                        quote_fact_rows.append(
                            {
                                "thread_id": thread_id,
                                "plan_id": plan.plan_id,
                                "fact_key": "oven_suggested_slots",
                                "value": {
                                    "suggested_slots": quote_oven_slot.suggested_slots,
                                    "conflict_reason": quote_oven_slot.conflict_reason,
                                },
                                "tool_name": "nearest_slots",
                                "args_hash": a_hash_slot,
                            }
                        )
                    self.ledger.record_facts_batch(quote_fact_rows)

                    already_echoed = prior_draft.last_echoed_summary_hash == current_summary_hash
                    same_run_already_sent = any(
                        r.event_type == "customer_echo_summary_sent"
                        and r.run_id == run_id
                        and r.payload.get("summary_hash") == current_summary_hash
                        for r in self.ledger.get_thread_records(thread_id)
                    )

                    if same_run_already_sent:
                        echo_reply = ""
                        draft_update["summary_hash"] = current_summary_hash
                        draft_update["last_echoed_summary_hash"] = current_summary_hash
                        draft_update["customer_confirmed"] = False
                        draft_update["awaiting_slot"] = "customer_confirmation"
                        dispatches = list(state.get("whatsapp_dispatches") or [])
                        trace_events.append(
                            {
                                "step": "customer_echo_summary",
                                "summary_hash": current_summary_hash,
                                "echo_summary_suppressed_replay": True,
                            }
                        )
                    elif already_echoed:
                        echo_reply = render_confirmation_reprompt(lang)
                        draft_update["summary_hash"] = current_summary_hash
                        draft_update["customer_confirmed"] = False
                        draft_update["awaiting_slot"] = "customer_confirmation"
                        draft_update["record_asked_slot"] = "customer_confirmation"
                        draft_update["last_bot_reply"] = echo_reply
                        draft_update["last_bot_reply_hash"] = compute_reply_hash(echo_reply)
                        dispatches = await self._maybe_send_whatsapp_reply(state, echo_reply)
                    else:
                        echo_raw = render_customer_echo_summary(
                            merged_draft,
                            merged_lines,
                            quote_pricing,
                            lang=lang,
                            oven_slot=quote_oven_slot,
                            zone=resolved_zone,
                            extra_notes=extra_notes,
                        )
                        echo_reply = self._grounded_reply(echo_raw, echo_raw, plan.plan_id)
                        echo_rec = self.ledger.append(
                            thread_id=thread_id,
                            run_id=run_id,
                            event_type="customer_echo_summary_sent",
                            actor="slot_gate",
                            payload={
                                "summary_hash": current_summary_hash,
                                "total_jod": quote_pricing.total_jod,
                                "deposit_jod": quote_pricing.deposit_required_jod,
                            },
                        )
                        audit_hashes.append(echo_rec.entry_hash)
                        draft_update["summary_hash"] = current_summary_hash
                        draft_update["last_echoed_summary_hash"] = current_summary_hash
                        draft_update["customer_confirmed"] = False
                        draft_update["awaiting_slot"] = "customer_confirmation"
                        draft_update["record_asked_slot"] = "customer_confirmation"
                        draft_update["last_bot_reply"] = echo_reply
                        draft_update["last_bot_reply_hash"] = compute_reply_hash(echo_reply)
                        dispatches = await self._maybe_send_whatsapp_reply(state, echo_reply)
                        trace_events.append(
                            {
                                "step": "customer_echo_summary",
                                "summary_hash": current_summary_hash,
                                "total_jod": quote_pricing.total_jod,
                                "echo_summary_suppressed_replay": False,
                            }
                        )

                    return {
                        "active_plan_id": plan.plan_id,
                        "agent_plan": self._select_persisted_plan(state, plan),
                        "planner_mode": self.last_planner_mode,
                        "active_phases": active_phases,
                        "extraction_result": merged_extraction.model_dump(),
                        "pending_clarification_state": merged_extraction.model_dump(),
                        "order_draft": self._emit_draft_update(
                            state, prior_draft, draft_update
                        ),
                        "matched_lines": [line.model_dump() for line in merged_lines],
                        "unmatched_queries": true_unmatched,
                        "delivery_zone": resolved_zone.model_dump() if resolved_zone else None,
                        "pricing": quote_pricing.model_dump(),
                        "oven_slot": quote_oven_slot.model_dump(),
                        "clarification_needed": True,
                        "execution_path": "ORDER_CUSTOMER_CONFIRM",
                        "customer_reply": echo_reply,
                        "existing_order": existing_order,
                        "whatsapp_dispatches": dispatches,
                        "audit_hashes": audit_hashes,
                        "chat_history": (
                            [{"role": "assistant", "text": echo_reply}] if echo_reply else []
                        ),
                        "trace_events": trace_events,
                    }

            matched_lines = merged_lines
            unmatched = true_unmatched
            zone = resolved_zone
            extraction = merged_extraction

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
                draft_update["last_bot_reply"] = critic_msg
                draft_update["last_bot_reply_hash"] = compute_reply_hash(critic_msg)
                dispatches = await self._maybe_send_whatsapp_reply(state, critic_msg)
                return {
                    "active_plan_id": plan.plan_id,
                    "agent_plan": self._select_persisted_plan(state, plan),
                    "planner_mode": self.last_planner_mode,
                    "active_phases": active_phases,
                    "extraction_result": extraction.model_dump(),
                    "pending_clarification_state": extraction.model_dump(),
                    "order_draft": self._emit_draft_update(
                        state, prior_draft, draft_update
                    ),
                    "matched_lines": [m.model_dump() for m in matched_lines],
                    "delivery_zone": zone.model_dump() if zone else None,
                    "unmatched_queries": unmatched,
                    "clarification_needed": True,
                    "execution_path": "ORDER_SLOT_FILL",
                    "customer_reply": critic_msg,
                    "whatsapp_dispatches": dispatches,
                    "audit_hashes": audit_hashes,
                    "chat_history": [{"role": "assistant", "text": critic_msg}],
                    "trace_events": [
                        {
                            "step": "pre_hitl_critic",
                            "unmatched_partial": unmatched,
                            "llm_errors": llm_errors,
                        }
                    ],
                }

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

            if not oven_slot.available and oven_slot.suggested_slots:
                self.ledger.record_facts_batch(
                    [
                        {
                            "thread_id": thread_id,
                            "plan_id": plan.plan_id,
                            "fact_key": "oven_suggested_slots",
                            "value": {
                                "suggested_slots": oven_slot.suggested_slots,
                                "conflict_reason": oven_slot.conflict_reason,
                            },
                            "tool_name": "nearest_slots",
                            "args_hash": stable_args_hash({"slot": oven_slot.requested_slot_start}),
                        }
                    ]
                )

            verified_existing_order_id: str | None = None
            has_cancel_effective = has_cancel_goal or merged_draft.cancel_requested
            if extraction.target_order_id or has_cancel_effective:
                owner_last = existing_order or await self.gateway.read_customer_last_order(customer_phone)
                if owner_last and (
                    not extraction.target_order_id
                    or owner_last.get("order_id") == extraction.target_order_id
                ):
                    verified_existing_order_id = str(owner_last["order_id"])
                    existing_order = owner_last

            exclusions = [ex for line in matched_lines for ex in line.allergy_exclusions]
            has_allergy = policy.allergy_flag or merged_draft.allergy_flag or len(exclusions) > 0
            allergy_banner: str | None = None
            if has_allergy:
                triggers = list(
                    dict.fromkeys([*policy.allergy_triggers, *merged_draft.allergy_triggers, *exclusions])
                )
                allergy_banner = (
                    f"⚠️ تنبيه حساسية ومكونات إلزامي: {', '.join(triggers) or 'مراجعة مكونات'}. "
                    "يرجى تأكيد سلامة التحضير يدوياً قبل القبول."
                )

            security_banner: str | None = None
            if (
                extraction.injection_detected
                or extraction.discount_request_ignored
                or merged_draft.injection_detected
                or merged_draft.discount_request_ignored
            ):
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

            resolved_name = (
                merged_draft.customer_name
                or (
                    state.get("customer_name")
                    if state.get("customer_name") not in (None, "", "عميل", "ضيف")
                    else "عميل"
                )
            )
            resolved_phone = merged_draft.customer_phone or customer_phone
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
            if has_cancel_effective:
                cancel_section = (
                    f"\n🔄 طلب إلغاء مرفق: {verified_existing_order_id or 'لا يوجد طلب مسجل سابقاً'}"
                )
            addr_line = (
                f"\nالعنوان: {merged_draft.delivery_address}"
                if merged_draft.delivery_address and extraction.delivery_mode == "delivery"
                else ""
            )

            summary_ar = (
                f"العميل: {resolved_name} ({resolved_phone})\n"
                f"الأصناف: {items_summary}\n"
                f"التسليم: {zone.name_ar if zone else extraction.delivery_mode}"
                f"{addr_line}\n"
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
                customer_phone=resolved_phone,
                customer_name=resolved_name or "عميل",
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
                delivery_address=merged_draft.delivery_address,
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
                    "llm_errors": llm_errors,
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
                        "llm_errors": llm_errors,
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

            draft_update["requested_datetime"] = oven_slot.requested_slot_start
            draft_update["awaiting_slot"] = "ready_for_hitl"

            return {
                "active_plan_id": plan.plan_id,
                "agent_plan": self._select_persisted_plan(state, plan),
                "evidence_bundle": evidence_bundle,
                "planner_mode": self.last_planner_mode,
                "active_phases": active_phases,
                "execution_path": "FULL_ORDER",
                "multi_intent_summary": "\n".join(inquiry_lines) if inquiry_lines else None,
                "extraction_result": extraction.model_dump(),
                "pending_clarification_state": None,
                "order_draft": self._emit_draft_update(state, prior_draft, draft_update),
                "clarification_needed": False,
                "customer_reply": "",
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
            draft_items = list(getattr(extraction, "items", None) or [])
            if lang == "en":
                customer_notice = (
                    "We experienced heavy system load and escalated your request to the bakery owner for review. "
                    "Please try again in a moment."
                )
            else:
                customer_notice = (
                    "صار في ضغط بسيط على النظام وما قدرنا نكمل طلبك هلق. "
                    "تم تحويل الطلب إلى المالك للمراجعة، وجرب تبعت الرسالة مرة تانية بعد لحظات 🙏"
                )
            if draft_items:
                customer_notice += (
                    " Saved draft: "
                    if lang == "en"
                    else " حفظنا طلبك المؤقت: "
                ) + "، ".join(f"{item.quantity:g}x {item.raw_name}" for item in draft_items) + "."
            return {
                "active_plan_id": plan_id,
                "execution_path": "OWNER_ESCALATE",
                "clarification_needed": False,
                "customer_reply": customer_notice,
                "pending_clarification_state": (
                    extraction.model_dump()
                    if extraction is not None and draft_items
                    else state.get("pending_clarification_state")
                ),
                "approval_card": esc_card.model_dump(),
                "audit_hashes": audit_hashes,
                "trace_events": [{"step": ev_type, "reason": str(stop_err), "llm_errors": llm_errors}],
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
        llm_errors: list[dict[str, Any]] = []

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
                if not pending_reply:
                    audio_bytes, audio_mime = self._turn_audio(state)
                    try:
                        pending_reply = await asyncio.to_thread(
                            self.s2_responder.format_pending_owner_reply,
                            card,
                            raw_customer_text=state.get("raw_input_text", ""),
                            audio_bytes=audio_bytes,
                            audio_mime=audio_mime,
                            chat_history=state.get("chat_history"),
                        )
                        llm_errors.extend(getattr(self.s2_responder, "last_llm_errors", []))
                    except Exception as exc:
                        llm_errors.append({"stage": "pending_owner_reply", "error": f"{type(exc).__name__}: {exc}"})
                        lang = detect_reply_language(
                            state.get("raw_input_text", ""), state.get("chat_history")
                        )
                        total = card.pricing.total_jod if card.pricing else 0.0
                        pending_reply = (
                            f"Your order summary ({card.approval_id}, Total: {total:.2f} JOD) has been sent to the bakery owner for confirmation."
                            if lang == "en"
                            else f"تم تجهيز ملخص طلبك ({card.approval_id}، الإجمالي {total:.2f} د.أ) وإرساله لصاحب المخبز للتأكيد."
                        )
                if state.get("channel") == "whatsapp" and pending_reply:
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
                    "llm_errors": llm_errors,
                },
            )
            audit_hashes.append(rec.entry_hash)

        out: dict[str, Any] = {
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
                    "llm_errors": llm_errors,
                }
            ],
        }
        if pending_reply and state.get("order_draft"):
            out["order_draft"] = {
                "last_bot_reply": pending_reply,
                "last_bot_reply_hash": compute_reply_hash(pending_reply),
            }
        return out

    async def await_owner_decision_node(self, state: MicroCraftState) -> dict[str, Any]:
        """HITL Node 2: contains ONLY interrupt() plus post-resume validation.

        The interrupt payload is a lightweight wake-up signal: the full approval card
        already lives durably in graph state and `hitl_dispatch_guard`. Echoing the whole
        card here duplicated ~10 KB per HITL checkpoint.
        """
        card_payload = state["approval_card"]
        resume_payload = interrupt(
            {
                "approval_id": card_payload.get("approval_id"),
                "thread_id": card_payload.get("thread_id"),
                "card_version": card_payload.get("card_version", 1),
            }
        )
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
        # Deterministic id so a replayed node cannot fork a new fact namespace.
        new_plan_id = (
            "plan-patch-"
            + hashlib.sha256(f"{old_card.approval_id}:v{next_version}".encode()).hexdigest()[:8]
        )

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
        patch_error: str | None = None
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
            except Exception as exc:  # noqa: BLE001
                patch_error = str(exc)
                self.ledger.append(
                    thread_id=old_card.thread_id,
                    run_id=new_run_id,
                    event_type="plan_patch_rejected",
                    actor=decision.decided_by,
                    payload={
                        "approval_id": old_card.approval_id,
                        "error": patch_error,
                        "instruction": instr[:200],
                    },
                )

        if patch_error is None and qty_match and updated_lines:
            new_qty = float(qty_match.group(1))
            if new_qty > 0:
                first = updated_lines[0]
                updated_lines[0] = first.model_copy(update={"quantity": new_qty})
                updated_lines = [
                    line.model_copy(
                        update={
                            "line_total_jod": max(
                                0.001,
                                float(
                                    quantize_jod(
                                        to_decimal(line.unit_price_jod)
                                        * to_decimal(line.quantity)
                                    )
                                ),
                            )
                        }
                    )
                    for line in updated_lines
                ]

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

        # Record fresh facts for new_plan_id (one transaction for the whole patch)
        a_hash = stable_args_hash({"patch": instr, "approval_id": new_approval_id})
        patch_facts: list[dict[str, Any]] = []
        if pricing is not None:
            for fk in ("subtotal_jod", "delivery_fee_jod", "total_jod", "deposit_required_jod"):
                patch_facts.append(
                    {
                        "thread_id": old_card.thread_id,
                        "plan_id": new_plan_id,
                        "fact_key": fk,
                        "value": getattr(pricing, fk),
                        "tool_name": "price_order_patch",
                        "args_hash": a_hash,
                    }
                )
        for line in updated_lines:
            patch_facts.append(
                {
                    "thread_id": old_card.thread_id,
                    "plan_id": new_plan_id,
                    "fact_key": f"item:{line.item_id}",
                    "value": {
                        "name_ar": line.name_ar,
                        "quantity": line.quantity,
                        "line_total_jod": line.line_total_jod,
                    },
                    "tool_name": "patch_recompute",
                    "args_hash": a_hash,
                }
            )
        if patch_facts and not self.ledger.get_facts_for_plan(new_plan_id):
            self.ledger.record_facts_batch(patch_facts)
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
            "customer_reply": "",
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
            try:
                reply = await asyncio.to_thread(
                    self.s2_responder.format_owner_ops_summary,
                    procurement_count=len(items),
                    estimated_cost=est_cost,
                    approved=True,
                )
            except Exception:
                reply = (
                    f"تم اعتماد قائمة المشتريات ({len(items)} مكونات، "
                    f"التكلفة التقديرية {est_cost:.2f} د.أ) وتسجيلها ✅"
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

            try:
                reply = await asyncio.to_thread(
                    self.s2_responder.format_post_decision_customer_reply,
                    card=card,
                    decision=decision,
                    final_pricing=None,
                    chat_history=state.get("chat_history"),
                    raw_customer_text=state.get("raw_input_text", ""),
                )
            except Exception:
                reply = (
                    f"تم اعتماد قرار المالك بخصوص طلبك ({card.approval_id}). سيتابع فريقنا معك."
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
                "order_draft": {"reset_draft": True},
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

        # Re-check the /pause kill switch AFTER dry-run: an owner may pause while the
        # dry-run is in flight, and no external/mirror write may commit while paused.
        if self.ledger.get_runtime_kv("system_paused") == "true":
            paused_msg = (
                "⏸️ النظام متوقف مؤقتاً بأمر المالك (/pause) — تم حفظ الطلب دون تنفيذ كتابات خارجية وسيتابع الفريق معك قريباً."
            )
            self.ledger.append(
                thread_id=card.thread_id,
                run_id=card.run_id,
                event_type="writes_blocked_by_pause_after_dry_run",
                actor="kill_switch",
                payload={"approval_id": card.approval_id},
            )
            return {
                "dry_run_report": {**dry_run.model_dump(), "passed": False, "paused": True},
                "customer_reply": paused_msg,
                "audit_hashes": audit_hashes,
                "trace_events": [{"step": "execute_approved_writes", "blocked_by_pause": True}],
            }

        def _safe_reply_builder(
            *,
            card: OwnerApprovalCard,
            decision: OwnerDecision,
            final_pricing: PricingBreakdown | None,
            invoice_url: str | None = None,
        ) -> str:
            try:
                return self.s2_responder.format_post_decision_customer_reply(
                    card=card,
                    decision=decision,
                    final_pricing=final_pricing,
                    invoice_url=invoice_url,
                    chat_history=state.get("chat_history"),
                    raw_customer_text=state.get("raw_input_text", ""),
                )
            except Exception:
                total = final_pricing.total_jod if final_pricing else 0.0
                lang = detect_reply_language(
                    state.get("raw_input_text", ""), state.get("chat_history")
                )
                return (
                    f"Order {card.approval_id} confirmed (Total: {total:.2f} JOD)."
                    if lang == "en"
                    else f"تم تأكيد طلبك ({card.approval_id}) بقيمة {total:.2f} د.أ."
                )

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
            reply_builder=_safe_reply_builder,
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
            "order_draft": {"reset_draft": True},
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
            try:
                reply = await asyncio.to_thread(
                    self.s2_responder.format_owner_ops_summary,
                    procurement_count=len(card.procurement_items),
                    estimated_cost=0.0,
                    approved=False,
                )
            except Exception:
                reply = "تم إلغاء اعتماد مسودة المشتريات من قبل المالك ❌"
            if card.channel == "telegram":
                await self._finalize_telegram_card_if_sent(
                    card,
                    status_label="مرفوض ❌",
                    actor=decision.decided_by,
                    note=decision.owner_reason,
                )
        else:
            try:
                reply = await asyncio.to_thread(
                    self.s2_responder.format_post_decision_customer_reply,
                    card=card,
                    decision=decision,
                    final_pricing=None,
                    chat_history=state.get("chat_history"),
                    raw_customer_text=state.get("raw_input_text", ""),
                )
            except Exception:
                reply = (
                    f"نعتذر، لم يتم اعتماد الطلب ({card.approval_id}) من قبل المالك."
                    + (f" السبب: {decision.owner_reason}" if decision.owner_reason else "")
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
            "order_draft": {"reset_draft": True},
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
