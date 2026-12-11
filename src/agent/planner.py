"""Runtime planner (Gemini structured plans + deterministic fallback + PlanPatch)."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
import uuid
from typing import Any, Protocol

from pydantic import BaseModel, Field

from contracts.schemas import System1TriageResult, System2ExtractionResult
from src.agent.artifacts import load_behavior_artifacts
from src.agent.policy_gate import (
    AgentPlan,
    ContextBlock,
    PlannerPhase,
    PlanPatch,
    PlanStep,
    PlanValidationError,
    PlanValidator,
    ProposedAction,
    SubGoal,
    allowed_tools_for_phases,
    build_provenance_context,
    compute_active_phases,
)
from src.agent.tools import ToolRegistry
from src.agent.trace import TraceBroadcaster, WatchdogTracker
from src.config import Settings
from src.engine.menu_matcher import MenuMatcher, normalize_arabic
from src.llm.providers import (
    STRUCTURED_TEMPERATURE,
    CloudflareWorkersAI,
    CoarenaLLM,
    extract_first_balanced_json,
)
from src.system2.extractor import System2Extractor
from src.system2.guardrails import inspect_untrusted_text

logger = logging.getLogger(__name__)


class _GeminiSubGoalDTO(BaseModel):
    id: str
    kind: str
    description: str


class _GeminiPlanStepDTO(BaseModel):
    id: str
    tool: str
    args_json: str = "{}"
    why: str = ""
    depends_on: list[str] = Field(default_factory=list)


class _GeminiProposedActionDTO(BaseModel):
    action_type: str
    summary_ar: str
    params_json: str = "{}"


class _GeminiPlanDTO(BaseModel):
    goal: str
    sub_goals: list[_GeminiSubGoalDTO] = Field(default_factory=list)
    steps: list[_GeminiPlanStepDTO] = Field(default_factory=list)
    clarifying_question: str | None = None
    risk_flags: list[str] = Field(default_factory=list)
    proposed_actions: list[_GeminiProposedActionDTO] = Field(default_factory=list)


class _GeminiPatchOpDTO(BaseModel):
    op: str
    step_id: str | None = None
    value: float | None = None
    tool: str | None = None
    args_json: str = "{}"


class _GeminiPlanPatchDTO(BaseModel):
    reason: str = ""
    operations: list[_GeminiPatchOpDTO] = Field(default_factory=list)


class PlannerInterface(Protocol):
    """Interface enabling offline scripted/deterministic planners and live LLM planners."""

    async def create_plan(
        self,
        *,
        plan_id: str,
        raw_text: str,
        customer_phone: str,
        triage: System1TriageResult | None,
        extraction: System2ExtractionResult | None,
        compacted_memory: dict[str, Any],
        customer_profile: dict[str, Any] | None,
        registry: ToolRegistry,
        phases: list[PlannerPhase],
        watchdog: WatchdogTracker,
        broadcaster: TraceBroadcaster,
        thread_id: str,
        run_id: str,
    ) -> AgentPlan:
        ...


class CircuitBreaker:
    """Bounded consecutive-failure circuit breaker for external LLM calls (D2)."""

    def __init__(self, failure_threshold: int = 3, reset_after_sec: float = 45.0) -> None:
        self.failure_threshold = failure_threshold
        self.reset_after_sec = reset_after_sec
        self.failures = 0
        self.opened_at: float | None = None

    def allow(self) -> bool:
        if self.opened_at is None:
            return True
        if (time.monotonic() - self.opened_at) >= self.reset_after_sec:
            self.failures = 0
            self.opened_at = None
            return True
        return False

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.opened_at = time.monotonic()


_SUBGOAL_CLAUSE_RE = re.compile(
    r"[,،\n]+|\b(?:و|and)\b(?=\s+(?:قديش|بكم|الغي|لغيلها|بدي|اطلب|what|how|cancel|order))"
)


def _split_clauses(raw_text: str) -> list[str]:
    parts = _SUBGOAL_CLAUSE_RE.split(raw_text)
    return [p.strip() for p in parts if p and p.strip()]


class DeterministicPlanner:
    """Offline/fallback runtime planner producing validated AgentPlan DAGs."""

    def __init__(self, settings: Settings, menu_matcher: MenuMatcher) -> None:
        self.settings = settings
        self.menu_matcher = menu_matcher
        self.extractor = System2Extractor(settings, menu_matcher)

    def decompose_sub_goals(
        self,
        raw_text: str,
        triage: System1TriageResult | None,
    ) -> list[SubGoal]:
        clauses = _split_clauses(raw_text)
        sub_goals: list[SubGoal] = []
        idx = 1

        def _classify_clause(clause: str) -> str:
            norm = normalize_arabic(clause)
            low = clause.lower()
            if any(w in norm or w in low for w in ("الغي", "لغيلها", "الغاء", "cancel", "كنسل", "استرداد")):
                return "cancel_request"
            if any(w in norm or w in low for w in ("شكوي", "خربان", "غلط بالطلب", "complaint")):
                return "complaint"
            has_inq = any(
                w in norm or w in low
                for w in (
                    "قديش",
                    "بكم",
                    "كم سعر",
                    "كم التوصيل",
                    "بتوصلوا",
                    "في توصيل",
                    "شو عندكم",
                    "عندكم",
                    "delivery fee",
                    "how much",
                    "do you have",
                    "what's",
                    "what is",
                )
            )
            has_order_verb = any(
                w in norm or w in low
                for w in (
                    "بدي",
                    "عاوز",
                    "عاوزه",
                    "عاوزها",
                    "اطلب",
                    "احجز",
                    "ابعتولي",
                    "جهزولي",
                    "order",
                )
            )
            has_ord = any(
                w in norm or w in low
                for w in (
                    "بدي",
                    "عاوز",
                    "عاوزه",
                    "عاوزها",
                    "اطلب",
                    "احجز",
                    "ابعتولي",
                    "جهزولي",
                    "توصيل",
                    "استلام",
                    "order",
                    "pickup",
                    "deliver",
                    "صينيه",
                    "كيك",
                    "كيكه",
                    "كنافه",
                    "معمول",
                    "منسف",
                    "بقلاوه",
                    "knafeh",
                    "kunafa",
                    "cake",
                    "maamoul",
                    "vanilla",
                    "chocolate",
                    "baklava",
                    "brownies",
                )
            )
            if has_inq and not has_order_verb:
                return "inquiry"
            if has_ord:
                return "order"
            if any(w in norm or w in low for w in ("طقس", "weather", "اخبار", "سياسه", "football", "كرة")):
                return "out_of_scope"
            return "order" if (triage and triage.intent in {"new_order", "edit_existing_order", "repeat_last_order"}) else "inquiry"

        if len(clauses) > 1:
            for cl in clauses:
                kind = _classify_clause(cl)
                phase: PlannerPhase = "INQUIRY" if kind == "inquiry" else "ORDER_BUILD"
                sub_goals.append(
                    SubGoal(id=f"sg-{idx}", kind=kind, description=cl, phase=phase)  # type: ignore[arg-type]
                )
                idx += 1

        if not sub_goals:
            intent = triage.intent if triage else "new_order"
            if intent == "price_or_delivery_inquiry":
                sub_goals.append(
                    SubGoal(id="sg-1", kind="inquiry", description=raw_text, phase="INQUIRY")
                )
            elif intent == "cancel_or_refund":
                sub_goals.append(
                    SubGoal(id="sg-1", kind="cancel_request", description=raw_text, phase="ORDER_BUILD")
                )
            elif intent == "complaint_or_issue":
                sub_goals.append(
                    SubGoal(id="sg-1", kind="complaint", description=raw_text, phase="ORDER_BUILD")
                )
            elif intent == "out_of_scope_or_chitchat":
                sub_goals.append(
                    SubGoal(id="sg-1", kind="out_of_scope", description=raw_text, phase="INQUIRY")
                )
            else:
                sub_goals.append(
                    SubGoal(id="sg-1", kind="order", description=raw_text, phase="ORDER_BUILD")
                )
        return sub_goals

    async def create_plan(
        self,
        *,
        plan_id: str,
        raw_text: str,
        customer_phone: str,
        triage: System1TriageResult | None,
        extraction: System2ExtractionResult | None,
        compacted_memory: dict[str, Any],
        customer_profile: dict[str, Any] | None,
        registry: ToolRegistry,
        phases: list[PlannerPhase],
        watchdog: WatchdogTracker,
        broadcaster: TraceBroadcaster,
        thread_id: str,
        run_id: str,
    ) -> AgentPlan:
        sub_goals = self.decompose_sub_goals(raw_text, triage)
        active_phases = compute_active_phases(sub_goals)
        allowed = allowed_tools_for_phases(active_phases)

        ext = extraction or self.extractor._deterministic_extract(
            raw_text,
            is_repeat_hint=(triage.intent == "repeat_last_order" if triage else False),
            is_edit_hint=(triage.intent == "edit_existing_order" if triage else False),
        )
        guard = inspect_untrusted_text(raw_text)
        risk_flags: list[str] = []
        if guard.injection_detected:
            risk_flags.append("prompt_injection")
        if guard.discount_override_attempted:
            risk_flags.append("discount_override_attempt")
        if triage and triage.allergy_flag:
            risk_flags.append("allergy_risk")

        steps: list[PlanStep] = []
        proposed: list[ProposedAction] = []
        step_idx = 1

        def _next_id() -> str:
            nonlocal step_idx
            sid = f"s{step_idx}"
            step_idx += 1
            return sid

        # 1. Inquiry sub-goals -> INQUIRY tools
        for sg in sub_goals:
            if sg.kind == "inquiry":
                if "lookup_zone_fee" in allowed:
                    z = self.menu_matcher.match_zone(sg.description)
                    if z is not None or any(
                        w in sg.description.lower()
                        for w in ("توصيل", "delivery", "منطقة", "zone", "عبدون", "طبربور", "خلدا")
                    ):
                        steps.append(
                            PlanStep(
                                id=_next_id(),
                                tool="lookup_zone_fee",
                                args={"zone_query": sg.description},
                                why=f"Lookup delivery zone fee for inquiry: {sg.description[:60]}",
                            )
                        )
                if "match_menu" in allowed:
                    steps.append(
                        PlanStep(
                            id=_next_id(),
                            tool="match_menu",
                            args={"query_text": sg.description},
                            why=f"Lookup catalog prices for inquiry: {sg.description[:60]}",
                        )
                    )

        # 2. Order / Repeat / Cancel sub-goals -> ORDER_BUILD tools
        has_order = any(sg.kind == "order" for sg in sub_goals)
        has_cancel = any(sg.kind in {"cancel_request", "complaint"} for sg in sub_goals)

        if (ext.is_repeat_order or ext.is_edit_order or has_cancel) and "read_customer_last_order" in allowed:
            last_order_sid = _next_id()
            steps.append(
                PlanStep(
                    id=last_order_sid,
                    tool="read_customer_last_order",
                    args={"customer_phone": customer_phone},
                    why="Read customer's most recent order for repeat/edit/cancel context",
                )
            )
        else:
            last_order_sid = ""

        if has_order:
            items_payload = [i.model_dump() for i in ext.items]
            if not items_payload and not last_order_sid:
                # Try reading catalog/profile fallback if repeat implied
                items_payload = []

            if items_payload and "match_menu" in allowed:
                match_sid = _next_id()
                steps.append(
                    PlanStep(
                        id=match_sid,
                        tool="match_menu",
                        args={"items": items_payload},
                        why="Match extracted items to authoritative catalog",
                    )
                )
                zone_sid = ""
                if ext.delivery_zone_raw and "lookup_zone_fee" in allowed:
                    zone_sid = _next_id()
                    steps.append(
                        PlanStep(
                            id=zone_sid,
                            tool="lookup_zone_fee",
                            args={"zone_query": ext.delivery_zone_raw},
                            why="Resolve authoritative delivery zone fee",
                        )
                    )
                if "price_order" in allowed:
                    price_sid = _next_id()
                    deps = [match_sid] + ([zone_sid] if zone_sid else [])
                    steps.append(
                        PlanStep(
                            id=price_sid,
                            tool="price_order",
                            args={
                                "lines": f"$step:{match_sid}.matched_lines",
                                "delivery_mode": ext.delivery_mode,
                                "zone_id": f"$step:{zone_sid}.zone.zone_id" if zone_sid else None,
                            },
                            why="Compute deterministic JOD total and deposit tier",
                            depends_on=deps,
                        )
                    )
                else:
                    price_sid = ""

                if "check_bom" in allowed and price_sid:
                    bom_sid = _next_id()
                    steps.append(
                        PlanStep(
                            id=bom_sid,
                            tool="check_bom",
                            args={"lines": f"$step:{match_sid}.matched_lines"},
                            why="Check BOM ingredient availability against live inventory",
                            depends_on=[price_sid],
                        )
                    )

                if "find_oven_slots" in allowed:
                    slot_sid = _next_id()
                    steps.append(
                        PlanStep(
                            id=slot_sid,
                            tool="find_oven_slots",
                            args={
                                "lines": f"$step:{match_sid}.matched_lines",
                                "date_raw": ext.requested_date_raw,
                                "time_raw": ext.requested_time_raw,
                            },
                            why="Check oven capacity and lead time for requested slot",
                            depends_on=[match_sid],
                        )
                    )

            proposed.extend(
                [
                    ProposedAction(
                        action_type="generate_invoice",
                        summary_ar="إصدار فاتورة PDF عربية بعد اعتماد المالك",
                    ),
                    ProposedAction(
                        action_type="upsert_order",
                        summary_ar="حفظ الطلبية في Google Sheets / السجل",
                    ),
                    ProposedAction(
                        action_type="deduct_inventory_bom",
                        summary_ar="خصم مكونات الوصفة من المخزون",
                    ),
                    ProposedAction(
                        action_type="book_oven_slot",
                        summary_ar="حجز موعد الفرن في Google Calendar",
                    ),
                    ProposedAction(
                        action_type="send_order_confirmation",
                        summary_ar="إرسال تأكيد الطلب والفاتورة للعميل",
                    ),
                ]
            )

        if has_cancel:
            proposed.append(
                ProposedAction(
                    action_type="cancel_order",
                    summary_ar="مراجعة طلب الإلغاء / الاسترداد من قِبل المالك",
                )
            )

        plan = AgentPlan(
            plan_id=plan_id,
            goal=f"Handle customer request: {raw_text[:80]}",
            sub_goals=sub_goals,
            steps=steps,
            risk_flags=risk_flags,
            proposed_actions=proposed,
            model_used="deterministic_fallback",
        )
        PlanValidator.validate_plan(
            plan,
            allowed_tools=allowed,
            active_phases=active_phases,
            registry=registry,
        )
        return plan


class GeminiPlanner:
    """Live Gemini planner with provenance blocks, validation-repair retry, and fallback."""

    def __init__(self, settings: Settings, menu_matcher: MenuMatcher) -> None:
        self.settings = settings
        self.fallback = DeterministicPlanner(settings, menu_matcher)
        self.circuit = CircuitBreaker()
        self.artifacts = load_behavior_artifacts()
        self.coarena = CoarenaLLM(settings)
        self.cloudflare = CloudflareWorkersAI(settings)
        self.last_llm_errors: list[dict[str, Any]] = []
        self._client: Any = None

    @staticmethod
    def _to_agent_plan(
        dto: _GeminiPlanDTO, plan_id: str, model_name: str
    ) -> AgentPlan:
        sub_goals = [
            SubGoal(
                id=sg.id,
                kind=sg.kind if sg.kind in {"inquiry", "order", "cancel_request", "complaint", "out_of_scope"} else "order",  # type: ignore[arg-type]
                description=sg.description,
                phase="INQUIRY" if sg.kind == "inquiry" else "ORDER_BUILD",
            )
            for sg in dto.sub_goals
        ]
        steps: list[PlanStep] = []
        for s in dto.steps:
            try:
                args = json.loads(s.args_json) if s.args_json else {}
                if not isinstance(args, dict):
                    args = {}
            except json.JSONDecodeError:
                args = {}
            steps.append(
                PlanStep(
                    id=s.id,
                    tool=s.tool,
                    args=args,
                    why=s.why,
                    depends_on=list(s.depends_on),
                )
            )
        proposed: list[ProposedAction] = []
        valid_actions = {
            "upsert_order",
            "book_oven_slot",
            "deduct_inventory_bom",
            "generate_invoice",
            "send_order_confirmation",
            "cancel_order",
            "record_procurement_list",
        }
        for pa in dto.proposed_actions:
            if pa.action_type not in valid_actions:
                continue
            try:
                params = json.loads(pa.params_json) if pa.params_json else {}
                if not isinstance(params, dict):
                    params = {}
            except json.JSONDecodeError:
                params = {}
            proposed.append(
                ProposedAction(
                    action_type=pa.action_type,  # type: ignore[arg-type]
                    summary_ar=pa.summary_ar,
                    params=params,
                )
            )
        return AgentPlan(
            plan_id=plan_id,
            goal=dto.goal,
            sub_goals=sub_goals,
            steps=steps,
            clarifying_question=dto.clarifying_question,
            risk_flags=list(dto.risk_flags),
            proposed_actions=proposed,
            model_used=model_name,
        )

    async def create_plan(
        self,
        *,
        plan_id: str,
        raw_text: str,
        customer_phone: str,
        triage: System1TriageResult | None,
        extraction: System2ExtractionResult | None,
        compacted_memory: dict[str, Any],
        customer_profile: dict[str, Any] | None,
        registry: ToolRegistry,
        phases: list[PlannerPhase],
        watchdog: WatchdogTracker,
        broadcaster: TraceBroadcaster,
        thread_id: str,
        run_id: str,
    ) -> AgentPlan:
        async def _fallback() -> AgentPlan:
            return await self.fallback.create_plan(
                plan_id=plan_id,
                raw_text=raw_text,
                customer_phone=customer_phone,
                triage=triage,
                extraction=extraction,
                compacted_memory=compacted_memory,
                customer_profile=customer_profile,
                registry=registry,
                phases=phases,
                watchdog=watchdog,
                broadcaster=broadcaster,
                thread_id=thread_id,
                run_id=run_id,
            )

        self.last_llm_errors = []
        if (
            not (self.coarena.available or self.cloudflare.available or self.settings.gemini_api_key)
            or not self.circuit.allow()
        ):
            if self.settings.strict_live_ai and not self.settings.local_fallback:
                raise RuntimeError("No planner LLM provider available while STRICT_LIVE_AI=true")
            return await _fallback()



        allowed = allowed_tools_for_phases(phases)
        tool_schemas = registry.planner_tool_schemas(allowed)
        sys_prompt = self.artifacts["prompts"]["planner_system_prompt"]
        policy_block = (
            f"{sys_prompt}\n"
            f"Active phases: {phases}\n"
            f"Allowed read/compute tools ONLY: {json.dumps(tool_schemas, ensure_ascii=False)}\n"
            f"Rule: Put step arguments as JSON string in args_json. Never output write tools in steps[]. "
            f"Put intended writes ONLY in proposed_actions[]. If ORDER_BUILD includes check_bom, check_bom.depends_on MUST include price_order step id."
        )
        blocks = [
            ContextBlock(role="system_policy", source="artifacts/prompts_v1.json", content=policy_block),
            ContextBlock(
                role="memory",
                source="compacted_memory+profile",
                content=json.dumps(
                    {
                        "compacted_memory": compacted_memory,
                        "customer_profile": customer_profile,
                        "customer_ref": customer_phone,
                    },
                    ensure_ascii=False,
                    default=str,
                ),
            ),
            ContextBlock(role="user_input", source="inbound_message", content=raw_text),
        ]
        prompt = build_provenance_context(blocks)
        schema_hint = json.dumps(_GeminiPlanDTO.model_json_schema(), ensure_ascii=False)

        # Primary: Coarena (DeepSeek V4.1 Flash 1017) ordered failover chain.
        if self.coarena.available:
            validation_feedback = ""
            for _attempt in range(2):
                ca_prompt = (
                    prompt
                    if not validation_feedback
                    else f"{prompt}\n\n<block role=\"system_policy\" source=\"plan_validator\">Fix the plan validation error and regenerate valid JSON: {validation_feedback}</block>"
                )
                ca = await asyncio.to_thread(
                    self.coarena.generate,
                    prompt=ca_prompt,
                    json_mode=True,
                    schema_hint=schema_hint,
                    max_tokens=1500,
                    temperature=STRUCTURED_TEMPERATURE,
                    require_valid_json=True,
                    response_model=_GeminiPlanDTO,
                )
                self.last_llm_errors.extend(self.coarena.last_errors)
                if ca is None:
                    break
                watchdog.record_tokens(ca.prompt_tokens, ca.completion_tokens)
                try:
                    cleaned = extract_first_balanced_json(ca.text)
                    dto = _GeminiPlanDTO.model_validate_json(cleaned)
                    plan = self._to_agent_plan(
                        dto, plan_id=plan_id, model_name=f"coarena:{ca.model}"
                    )
                    active = compute_active_phases(plan.sub_goals) if plan.sub_goals else phases
                    PlanValidator.validate_plan(
                        plan,
                        allowed_tools=allowed_tools_for_phases(active),
                        active_phases=active,
                        registry=registry,
                    )
                    self.circuit.record_success()
                    return plan
                except PlanValidationError as verr:
                    validation_feedback = str(verr)
                    self.last_llm_errors.append(
                        {
                            "model": f"coarena:{ca.model}",
                            "error_type": "PlanValidationError",
                            "detail": validation_feedback[:220],
                        }
                    )
                    broadcaster.emit(
                        event_type="gate_blocked",
                        thread_id=thread_id,
                        run_id=run_id,
                        plan_id=plan_id,
                        model_id=f"coarena:{ca.model}",
                        payload={"attempt": _attempt + 1, "validation_error": validation_feedback},
                    )
                    continue
                except Exception as exc:  # noqa: BLE001
                    self.last_llm_errors.append(
                        {
                            "model": f"coarena:{ca.model}",
                            "error_type": type(exc).__name__,
                            "detail": str(exc)[:220],
                        }
                    )
                    logger.warning("Coarena planner failed: %s", exc)
                    break

        # Failover: Cloudflare Workers AI ordered failover chain.
        if self.cloudflare.available:
            validation_feedback = ""
            for _attempt in range(2):
                cf_prompt = (
                    prompt
                    if not validation_feedback
                    else f"{prompt}\n\n<block role=\"system_policy\" source=\"plan_validator\">Fix the plan validation error and regenerate valid JSON: {validation_feedback}</block>"
                )
                cf = await asyncio.to_thread(
                    self.cloudflare.generate,
                    prompt=cf_prompt,
                    json_mode=True,
                    schema_hint=schema_hint,
                    max_tokens=1500,
                    temperature=STRUCTURED_TEMPERATURE,
                    require_valid_json=True,
                    response_model=_GeminiPlanDTO,
                )
                self.last_llm_errors.extend(self.cloudflare.last_errors)
                if cf is None:
                    break
                watchdog.record_tokens(cf.prompt_tokens, cf.completion_tokens)
                try:
                    cleaned = extract_first_balanced_json(cf.text)
                    dto = _GeminiPlanDTO.model_validate_json(cleaned)
                    plan = self._to_agent_plan(
                        dto, plan_id=plan_id, model_name=f"cloudflare:{cf.model}"
                    )
                    active = compute_active_phases(plan.sub_goals) if plan.sub_goals else phases
                    PlanValidator.validate_plan(
                        plan,
                        allowed_tools=allowed_tools_for_phases(active),
                        active_phases=active,
                        registry=registry,
                    )
                    self.circuit.record_success()
                    return plan
                except PlanValidationError as verr:
                    validation_feedback = str(verr)
                    self.last_llm_errors.append(
                        {
                            "model": f"cloudflare:{cf.model}",
                            "error_type": "PlanValidationError",
                            "detail": validation_feedback[:220],
                        }
                    )
                    broadcaster.emit(
                        event_type="gate_blocked",
                        thread_id=thread_id,
                        run_id=run_id,
                        plan_id=plan_id,
                        model_id=f"cloudflare:{cf.model}",
                        payload={"attempt": _attempt + 1, "validation_error": validation_feedback},
                    )
                    continue
                except Exception as exc:  # noqa: BLE001
                    self.last_llm_errors.append(
                        {
                            "model": f"cloudflare:{cf.model}",
                            "error_type": type(exc).__name__,
                            "detail": str(exc)[:220],
                        }
                    )
                    logger.warning("Cloudflare planner failed: %s", exc)
                    break

        # Fallback: Gemini ordered planner chain.
        try:
            from google import genai  # type: ignore[import-not-found]
            from google.genai import types  # type: ignore[import-not-found]
        except ImportError:
            if self.settings.strict_live_ai:
                raise
            return await _fallback()
        if not self.settings.gemini_api_key:
            return await _fallback()
        if self._client is None:
            self._client = genai.Client(api_key=self.settings.gemini_api_key)
        client = self._client

        for model_name in self.settings.gemini_planner_chain:
            validation_feedback = ""
            for attempt in range(2):  # initial + 1 validation repair retry (B3)
                try:
                    full_prompt = (
                        prompt
                        if not validation_feedback
                        else f"{prompt}\n\n<block role=\"system_policy\" source=\"plan_validator\">Fix the plan validation error and regenerate valid JSON: {validation_feedback}</block>"
                    )
                    resp = await asyncio.wait_for(
                        client.aio.models.generate_content(
                            model=model_name,
                            contents=full_prompt,
                            config=types.GenerateContentConfig(
                                temperature=STRUCTURED_TEMPERATURE,
                                seed=42,
                                response_mime_type="application/json",
                                response_schema=_GeminiPlanDTO,
                            ),
                        ),
                        timeout=max(0.05, watchdog.remaining_sec()),
                    )
                    usage = getattr(resp, "usage_metadata", None)
                    if usage:
                        watchdog.record_tokens(
                            int(getattr(usage, "prompt_token_count", 0) or 0),
                            int(getattr(usage, "candidates_token_count", 0) or 0),
                        )
                    cleaned = extract_first_balanced_json((resp.text or "").strip())
                    dto = _GeminiPlanDTO.model_validate_json(cleaned)
                    plan = self._to_agent_plan(dto, plan_id=plan_id, model_name=model_name)
                    active = compute_active_phases(plan.sub_goals) if plan.sub_goals else phases
                    PlanValidator.validate_plan(
                        plan,
                        allowed_tools=allowed_tools_for_phases(active),
                        active_phases=active,
                        registry=registry,
                    )
                    self.circuit.record_success()
                    return plan
                except PlanValidationError as verr:
                    validation_feedback = str(verr)
                    broadcaster.emit(
                        event_type="gate_blocked",
                        thread_id=thread_id,
                        run_id=run_id,
                        plan_id=plan_id,
                        model_id=model_name,
                        payload={"attempt": attempt + 1, "validation_error": validation_feedback},
                    )
                    continue
                except Exception as exc:  # noqa: BLE001
                    self.circuit.record_failure()
                    logger.warning("Gemini planner %s failed: %s", model_name, exc)
                    # Bounded jittered sleep before model fallback
                    await _async_jitter_backoff(attempt)
                    break

        if self.settings.strict_live_ai and not self.settings.local_fallback:
            raise RuntimeError("All planner models failed while STRICT_LIVE_AI=true and LOCAL_FALLBACK=false")
        return await _fallback()


async def _async_jitter_backoff(attempt: int) -> None:
    import asyncio

    delay = min(1.5, (0.2 * (2**attempt)) + random.uniform(0.05, 0.2))
    await asyncio.sleep(delay)


def apply_plan_patch(
    plan: AgentPlan,
    patch: PlanPatch,
    *,
    allowed_tools: frozenset[str],
    phases: list[PlannerPhase],
    registry: ToolRegistry,
) -> AgentPlan:
    """Apply explicit PlanPatch operations (B16) and re-run PlanValidator."""
    mandatory_tools = {"match_menu", "price_order", "check_bom", "find_oven_slots"}
    steps = [s.model_copy(deep=True) for s in plan.steps]
    step_map = {s.id: s for s in steps}

    for op in patch.operations:
        if op.op == "set_quantity":
            target = step_map.get(op.step_id or "")
            if target is None:
                raise PlanValidationError(f"Patch set_quantity target step not found: {op.step_id}")
            if "items" in target.args and isinstance(target.args["items"], list) and target.args["items"]:
                target.args["items"][0]["quantity"] = float(op.value or 1.0)
            elif "quantity" in target.args:
                target.args["quantity"] = float(op.value or 1.0)
            else:
                target.args["quantity"] = float(op.value or 1.0)

        elif op.op == "remove_step":
            target = step_map.get(op.step_id or "")
            if target is None:
                raise PlanValidationError(f"Patch remove_step target not found: {op.step_id}")
            if target.tool in mandatory_tools:
                raise PlanValidationError(
                    f"Patch cannot remove mandatory skeleton step '{target.tool}' ({target.id})"
                )
            steps = [s for s in steps if s.id != target.id]
            step_map.pop(target.id, None)
            for rem in steps:
                rem.depends_on = [d for d in rem.depends_on if d != target.id]

        elif op.op == "add_step":
            tool_name = op.tool or ""
            spec = registry.get_spec(tool_name)
            if spec is None or spec.side_effect == "write":
                raise PlanValidationError(
                    f"Patch cannot add unknown or write tool '{tool_name}'"
                )
            new_id = f"patch-{uuid.uuid4().hex[:6]}"
            new_step = PlanStep(
                id=new_id,
                tool=tool_name,
                args=dict(op.args),
                why=f"Owner PlanPatch: {patch.reason}",
            )
            steps.append(new_step)
            step_map[new_id] = new_step

    updated = plan.model_copy(
        update={
            "plan_id": f"{plan.plan_id.split('-p')[0]}-p{uuid.uuid4().hex[:4]}",
            "steps": steps,
        }
    )
    PlanValidator.validate_plan(
        updated,
        allowed_tools=allowed_tools,
        active_phases=phases,
        registry=registry,
    )
    return updated


class ScriptedPlanner:
    """Deterministic scripted planner for offline agent evals & unit tests (Section 0)."""

    def __init__(self, plans_by_text: dict[str, AgentPlan] | None = None, fallback: DeterministicPlanner | None = None) -> None:
        self.plans_by_text = plans_by_text or {}
        self.fallback = fallback

    async def create_plan(
        self,
        *,
        plan_id: str,
        raw_text: str,
        customer_phone: str,
        triage: System1TriageResult | None,
        extraction: System2ExtractionResult | None,
        compacted_memory: dict[str, Any],
        customer_profile: dict[str, Any] | None,
        registry: ToolRegistry,
        phases: list[PlannerPhase],
        watchdog: WatchdogTracker,
        broadcaster: TraceBroadcaster,
        thread_id: str,
        run_id: str,
    ) -> AgentPlan:
        if raw_text in self.plans_by_text:
            return self.plans_by_text[raw_text].model_copy(update={"plan_id": plan_id})
        if self.fallback is not None:
            return await self.fallback.create_plan(
                plan_id=plan_id,
                raw_text=raw_text,
                customer_phone=customer_phone,
                triage=triage,
                extraction=extraction,
                compacted_memory=compacted_memory,
                customer_profile=customer_profile,
                registry=registry,
                phases=phases,
                watchdog=watchdog,
                broadcaster=broadcaster,
                thread_id=thread_id,
                run_id=run_id,
            )
        raise RuntimeError(f"No scripted plan matched: {raw_text}")
