"""Plan executor, mandatory completeness gate, numeric grounding, dry-run, effects & verification."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from contracts.mcp_contracts import (
    BookOvenSlotRequest,
    DeductInventoryRequest,
    GenerateInvoiceRequest,
    SendTelegramDocumentRequest,
    SendTelegramTextRequest,
    SendWhatsAppDocumentRequest,
    SendWhatsAppTextRequest,
    UpsertOrderRequest,
)
from contracts.schemas import (
    DeliveryMode,
    DeliveryZone,
    MatchedOrderLine,
    OwnerApprovalCard,
    OwnerDecision,
    PricingBreakdown,
)
from src.agent.policy_gate import (
    AgentPlan,
    GuardChain,
    GuardContext,
    PlanStep,
    allowed_tools_for_phases,
    compute_active_phases,
)
from src.agent.tools import ToolRegistry, stable_args_hash
from src.agent.trace import PlannerStuckError, TraceBroadcaster, WatchdogTracker
from src.audit.ledger import AuditLedger
from src.config import Settings
from src.engine.menu_matcher import ARABIC_DIGITS


class DryRunReport(BaseModel):
    """Pre-commit dry-run validation report (B15)."""

    approval_id: str
    passed: bool
    paused: bool = False
    checks: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    pdf_bytes_preview: int = 0


class VerificationReport(BaseModel):
    """Post-execution read-back verification report (B8)."""

    approval_id: str
    order_id: str
    verified: bool
    checks: list[dict[str, Any]] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    compensating_actions: list[str] = Field(default_factory=list)


# Arabic number words used to detect ungrounded written-out prices/quantities in replies (B6)
_AR_NUMBER_WORDS: dict[str, float] = {
    "واحد": 1,
    "واحدة": 1,
    "اثنين": 2,
    "ثنتين": 2,
    "اتنين": 2,
    "ثلاث": 3,
    "ثلاثة": 3,
    "اربعة": 4,
    "أربعة": 4,
    "خمسة": 5,
    "ستة": 6,
    "سبعة": 7,
    "ثمانية": 8,
    "تسعة": 9,
    "عشرة": 10,
    "عشرين": 20,
    "ثلاثين": 30,
    "اربعين": 40,
    "أربعين": 40,
    "خمسين": 50,
    "مية": 100,
    "مئة": 100,
}

_CURRENCY_UNIT_CONTEXT = re.compile(
    r"(?:د\.أ|دينار|دنانير|جود|jod|عربون|إجمالي|اجمالي|مجموع|سعر|توصيل|متبقي|صينية|صواني|كيلو|حبة|حبات|سدر|كيكة|قطعة|×|x\b)",
    re.IGNORECASE,
)
_NUM_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_NUM_GROUP_RE = re.compile(r"\b(\d+(?:\.\d+)?)\b")
_CLOCK_RE = re.compile(r"(?<!\d)\d{2}:\d{2}(?!\d)")
_CLOCK_LOOSE_RE = re.compile(r"(?<!\d)\d{1,2}:\d{2}(?!\d)")
_ISO_DATE_RE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
_APPROVAL_ID_RE = re.compile(r"\b(?:ORD|APR|ESC|OPS|CAL)-[A-Za-z0-9\-]+\b")
_INVOICE_URL_RE = re.compile(r"/api/invoices/[^\s]+")
_AR_NUMBER_WORD_PATTERNS: list[tuple[str, float, re.Pattern[str]]] = [
    (
        word,
        val,
        re.compile(rf"(?<!\S){re.escape(word)}\s+(?:د\.أ|دينار|دنانير|صواني|صينية|كيلو)"),
    )
    for word, val in _AR_NUMBER_WORDS.items()
]


def _normalize_numeric_str(val: float) -> set[str]:
    out = {f"{val:.2f}", f"{val:g}"}
    if float(val).is_integer():
        out.add(str(int(val)))
    return out


def verify_numeric_grounding(
    reply: str,
    fact_rows: list[dict[str, Any]],
) -> tuple[bool, list[str]]:
    """Verify every numeric price, fee, quantity, date, and time in `reply` against `fact_ledger` (B6).

    Ignores superseded facts (`superseded=True` already filtered by `get_facts_for_plan`).
    """
    if not reply.strip():
        return True, []

    active_facts = [f for f in fact_rows if not f.get("superseded")]
    grounded_tokens: set[str] = set()
    for fact in active_facts:
        val = fact.get("value")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            grounded_tokens |= _normalize_numeric_str(float(val))
        elif isinstance(val, str):
            norm_v = val.translate(ARABIC_DIGITS)
            grounded_tokens.add(norm_v)
            for m in _NUM_TOKEN_RE.findall(norm_v):
                grounded_tokens.add(m)
                with_dot = float(m)
                grounded_tokens |= _normalize_numeric_str(with_dot)
            for t in _CLOCK_RE.findall(norm_v):
                grounded_tokens.add(t)
            for d in _ISO_DATE_RE.findall(norm_v):
                grounded_tokens.add(d)
        elif isinstance(val, (list, dict)):
            dumped = str(val).translate(ARABIC_DIGITS)
            for m in _NUM_TOKEN_RE.findall(dumped):
                grounded_tokens.add(m)
                grounded_tokens |= _normalize_numeric_str(float(m))
            for t in _CLOCK_RE.findall(dumped):
                grounded_tokens.add(t)
            for d in _ISO_DATE_RE.findall(dumped):
                grounded_tokens.add(d)

    reply_clean = reply.translate(ARABIC_DIGITS)
    # Remove order/approval IDs and invoice URLs so hexadecimal/numeric IDs don't trigger false alerts
    scrubbed = _APPROVAL_ID_RE.sub(" ", reply_clean)
    scrubbed = _INVOICE_URL_RE.sub(" ", scrubbed)

    ungrounded: list[str] = []

    # 1. Explicit ISO dates in reply
    for d in _ISO_DATE_RE.findall(scrubbed):
        if d not in grounded_tokens:
            ungrounded.append(d)

    # 2. Explicit clock times HH:MM in reply
    for t in _CLOCK_LOOSE_RE.findall(scrubbed):
        hh_mm = t.zfill(5)
        if hh_mm not in grounded_tokens and t not in grounded_tokens:
            ungrounded.append(t)

    # 3. Numbers adjacent to price/fee/deposit/quantity contexts
    for m in _NUM_GROUP_RE.finditer(scrubbed):
        num_str = m.group(1)
        start, end = max(0, m.start() - 28), min(len(scrubbed), m.end() + 28)
        window = scrubbed[start:end]
        # Skip already-checked date/time substrings
        if (
            _ISO_DATE_RE.search(window)
            and num_str in window
            and any(num_str in dt for dt in _ISO_DATE_RE.findall(window) if dt in grounded_tokens)
        ):
            continue
        if _CLOCK_LOOSE_RE.search(window) and any(
            num_str in tm for tm in _CLOCK_LOOSE_RE.findall(window) if tm.zfill(5) in grounded_tokens or tm in grounded_tokens
        ):
            continue
        if _CURRENCY_UNIT_CONTEXT.search(window):
            cand_norms = _normalize_numeric_str(float(num_str))
            if not (cand_norms & grounded_tokens):
                ungrounded.append(num_str)

    # 4. Spelled-out Arabic number words immediately preceding currency/unit
    for word, val, pattern in _AR_NUMBER_WORD_PATTERNS:
        if pattern.search(scrubbed):
            cand_norms = _normalize_numeric_str(val)
            if not (cand_norms & grounded_tokens):
                ungrounded.append(word)

    return len(ungrounded) == 0, ungrounded


def _resolve_step_refs(args: dict[str, Any], step_outputs: dict[str, Any]) -> dict[str, Any]:
    """Hydrate `$step:<step_id>.<field_path>` references from prior executed step outputs."""
    resolved: dict[str, Any] = {}
    for k, v in args.items():
        if isinstance(v, str) and v.startswith("$step:"):
            expr = v[len("$step:") :]
            parts = expr.split(".")
            cur: Any = step_outputs.get(parts[0])
            for p in parts[1:]:
                if isinstance(cur, dict):
                    cur = cur.get(p)
                else:
                    cur = None
                    break
            resolved[k] = cur
        else:
            resolved[k] = v
    return resolved


def _hydrate_implicit_step_args(
    step: PlanStep,
    args: dict[str, Any],
    step_outputs: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically backfill omitted `$step:` args from upstream step outputs."""
    hydrated = dict(args)
    dep_order = [sid for sid in step.depends_on if sid in step_outputs] + [
        sid for sid in step_outputs if sid not in step.depends_on
    ]
    upstream_lines: list[Any] | None = None
    upstream_zone_id: str | None = None
    for sid in dep_order:
        out = step_outputs.get(sid)
        if not isinstance(out, dict):
            continue
        if upstream_lines is None and isinstance(out.get("matched_lines"), list):
            upstream_lines = out["matched_lines"]
        if upstream_zone_id is None and out.get("found") and isinstance(out.get("zone"), dict):
            zid = out["zone"].get("zone_id")
            if zid:
                upstream_zone_id = str(zid)

    if (
        step.tool in {"price_order", "check_bom", "find_oven_slots", "nearest_slots"}
        and hydrated.get("lines") is None
    ):
        hydrated["lines"] = list(upstream_lines) if upstream_lines is not None else []

    if step.tool == "price_order":
        if hydrated.get("zone_id") is None and upstream_zone_id:
            hydrated["zone_id"] = upstream_zone_id
        if not hydrated.get("delivery_mode"):
            zid = hydrated.get("zone_id")
            if zid == "PICKUP":
                hydrated["delivery_mode"] = "pickup"
            elif zid:
                hydrated["delivery_mode"] = "delivery"
            else:
                hydrated["delivery_mode"] = "unknown"

    return hydrated


class PlanExecutor:
    """Trusted executor running validated Plans, GuardChains, skeleton, dry-run & verification."""

    def __init__(
        self,
        *,
        settings: Settings,
        ledger: AuditLedger,
        registry: ToolRegistry,
        broadcaster: TraceBroadcaster,
    ) -> None:
        self.settings = settings
        self.ledger = ledger
        self.registry = registry
        self.broadcaster = broadcaster
        self.guard_chain = GuardChain(registry)
        self.on_bom_deducted: Any = None

    async def execute_plan_steps(
        self,
        *,
        plan: AgentPlan,
        thread_id: str,
        run_id: str,
        customer_ref: str,
        is_owner: bool,
        watchdog: WatchdogTracker,
    ) -> dict[str, Any]:
        """Execute validated plan DAG in parallel topological waves via GuardChain + fact_ledger."""
        active_phases = compute_active_phases(plan.sub_goals) if plan.sub_goals else ["ORDER_BUILD"]
        allowed = allowed_tools_for_phases(active_phases)
        ctx = GuardContext(
            caller="planner",
            allowed_tools=allowed,
            approval_id=None,
            plan_id=plan.plan_id,
            current_customer_ref=customer_ref,
            is_owner=is_owner,
            system_paused=(self.ledger.get_runtime_kv("system_paused") == "true"),
            ledger=self.ledger,
            registry=self.registry,
        )

        remaining: dict[str, PlanStep] = {s.id: s for s in plan.steps}
        step_outputs: dict[str, Any] = {}

        while remaining:
            ready = [
                step
                for step in remaining.values()
                if all(dep in step_outputs for dep in step.depends_on)
            ]
            if not ready:
                raise PlannerStuckError("Plan DAG stalled: unsatisfied step dependencies")

            # Phase 1 (synchronous): hydrate, guard, and announce the whole wave.
            # Phase 2: execute the wave concurrently.
            prepared: list[tuple[PlanStep, dict[str, Any], str]] = []
            for step in ready:
                watchdog.record_step(1)
                hydrated_args = _resolve_step_refs(step.args, step_outputs)
                hydrated_args = _hydrate_implicit_step_args(step, hydrated_args, step_outputs)
                ok, err = self.guard_chain.check(step.tool, hydrated_args, ctx)
                if not ok:
                    self.broadcaster.emit(
                        event_type="guard_blocked",
                        thread_id=thread_id,
                        run_id=run_id,
                        plan_id=plan.plan_id,
                        model_id=plan.model_used,
                        payload={"step_id": step.id, "tool": step.tool, "reason": err},
                    )
                    raise PermissionError(err or "Guard blocked tool")
                a_hash = stable_args_hash(hydrated_args)
                self.broadcaster.emit(
                    event_type="tool_called",
                    thread_id=thread_id,
                    run_id=run_id,
                    plan_id=plan.plan_id,
                    model_id=plan.model_used,
                    payload={"step_id": step.id, "tool": step.tool, "args_hash": a_hash},
                )
                prepared.append((step, hydrated_args, a_hash))

            async def _run_prepared(
                step: PlanStep, hydrated_args: dict[str, Any], a_hash: str
            ) -> tuple[str, Any]:
                try:
                    result = await self.registry.invoke(step.tool, hydrated_args)
                except ValidationError as exc:
                    self.broadcaster.emit(
                        event_type="tool_result",
                        thread_id=thread_id,
                        run_id=run_id,
                        plan_id=plan.plan_id,
                        model_id=plan.model_used,
                        payload={
                            "step_id": step.id,
                            "tool": step.tool,
                            "args_hash": a_hash,
                            "skipped_validation_error": True,
                        },
                    )
                    return step.id, {"skipped": True, "error": str(exc)}
                self._record_step_facts(
                    thread_id=thread_id,
                    plan_id=plan.plan_id,
                    tool_name=step.tool,
                    args_hash=a_hash,
                    result=result,
                )
                self.broadcaster.emit(
                    event_type="tool_result",
                    thread_id=thread_id,
                    run_id=run_id,
                    plan_id=plan.plan_id,
                    model_id=plan.model_used,
                    payload={"step_id": step.id, "tool": step.tool, "args_hash": a_hash},
                )
                return step.id, result

            batch_results = await asyncio.gather(
                *(_run_prepared(step, args, a_hash) for step, args, a_hash in prepared)
            )
            for sid, res in batch_results:
                step_outputs[sid] = res
                remaining.pop(sid, None)

        return step_outputs

    def _step_fact_rows(
        self,
        *,
        thread_id: str,
        plan_id: str,
        tool_name: str,
        args_hash: str,
        result: Any,
    ) -> list[dict[str, Any]]:
        """Build provenance-tagged fact rows for one executed tool result."""
        rows: list[dict[str, Any]] = []

        def add(fact_key: str, value: Any) -> None:
            rows.append(
                {
                    "thread_id": thread_id,
                    "plan_id": plan_id,
                    "fact_key": fact_key,
                    "value": value,
                    "tool_name": tool_name,
                    "args_hash": args_hash,
                }
            )

        if not isinstance(result, dict):
            add(tool_name, result)
            return rows

        if tool_name == "price_order":
            for fk in (
                "subtotal_jod",
                "delivery_fee_jod",
                "total_jod",
                "deposit_required_jod",
                "remaining_on_delivery_jod",
                "discount_applied_jod",
            ):
                if fk in result:
                    add(fk, result[fk])
        elif tool_name == "match_menu":
            for line in result.get("matched_lines") or []:
                add(
                    f"item:{line['item_id']}",
                    {
                        "name_ar": line["name_ar"],
                        "quantity": line["quantity"],
                        "unit_price_jod": line["unit_price_jod"],
                        "line_total_jod": line["line_total_jod"],
                    },
                )
            for item in result.get("inquiry_matches") or []:
                add(
                    f"catalog:{item['item_id']}",
                    {"name_ar": item["name_ar"], "price_jod": item["price_jod"]},
                )
        elif tool_name == "lookup_zone_fee":
            z = result.get("zone")
            if isinstance(z, dict):
                add(
                    f"zone:{z['zone_id']}",
                    {
                        "name_ar": z["name_ar"],
                        "fee_jod": z["fee_jod"],
                        "available": z["available"],
                    },
                )
        elif tool_name == "check_bom":
            add("bom_sufficient", bool(result.get("sufficient", True)))
            add("bom_shortages_count", len(result.get("shortages") or []))
        elif tool_name == "find_oven_slots":
            add("oven_slot_start", result.get("requested_slot_start"))
            add("oven_slot_available", bool(result.get("available", False)))
        elif tool_name == "nearest_slots":
            add("nearest_slots", result.get("suggested_slots") or [])

        return rows

    def _record_step_facts(
        self,
        *,
        thread_id: str,
        plan_id: str,
        tool_name: str,
        args_hash: str,
        result: Any,
    ) -> None:
        """Persist structured tool outputs into `fact_ledger` (one transaction)."""
        self.ledger.record_facts_batch(
            self._step_fact_rows(
                thread_id=thread_id,
                plan_id=plan_id,
                tool_name=tool_name,
                args_hash=args_hash,
                result=result,
            )
        )

    async def enforce_mandatory_skeleton(
        self,
        *,
        plan: AgentPlan,
        matched_lines: list[MatchedOrderLine],
        delivery_mode: DeliveryMode,
        zone: DeliveryZone | None,
        date_raw: str | None,
        time_raw: str | None,
        thread_id: str,
        run_id: str,
        customer_ref: str,
        watchdog: WatchdogTracker,
    ) -> dict[str, Any]:
        """Mandatory Completeness Gate (B5): executor guarantees price, deposit, slot & BOM exist."""
        if not matched_lines:
            return {}

        ctx = GuardContext(
            caller="executor_skeleton",
            allowed_tools=frozenset(),
            approval_id=None,
            plan_id=plan.plan_id,
            current_customer_ref=customer_ref,
            is_owner=False,
            system_paused=False,
            ledger=self.ledger,
            registry=self.registry,
        )
        lines_dicts = [m.model_dump() for m in matched_lines]
        out: dict[str, Any] = {}

        # Price, BOM, and slot depend only on matched_lines/zone/date; they are
        # independent and run concurrently. Facts are written once afterwards.
        watchdog.record_step(3)

        async def _price() -> tuple[dict[str, Any], dict[str, Any]]:
            p_args = {
                "lines": lines_dicts,
                "delivery_mode": delivery_mode,
                "zone_id": zone.zone_id if zone else None,
            }
            ok, err = self.guard_chain.check("price_order", p_args, ctx)
            if not ok:
                raise PermissionError(err or "Skeleton price_order blocked")
            return await self.registry.invoke("price_order", p_args), p_args

        async def _bom() -> tuple[dict[str, Any], dict[str, Any]]:
            b_args = {"lines": lines_dicts}
            ok, err = self.guard_chain.check("check_bom", b_args, ctx)
            if not ok:
                raise PermissionError(err or "Skeleton check_bom blocked")
            return await self.registry.invoke("check_bom", b_args), b_args

        async def _slot() -> tuple[dict[str, Any], dict[str, Any]]:
            s_args = {"lines": lines_dicts, "date_raw": date_raw, "time_raw": time_raw}
            ok, err = self.guard_chain.check("find_oven_slots", s_args, ctx)
            if not ok:
                raise PermissionError(err or "Skeleton find_oven_slots blocked")
            return await self.registry.invoke("find_oven_slots", s_args), s_args

        (p_res, p_args), (b_res, b_args), (s_res, s_args) = await asyncio.gather(
            _price(), _bom(), _slot()
        )

        fact_rows: list[dict[str, Any]] = []
        for tool_name, tool_args, tool_res in (
            ("price_order", p_args, p_res),
            ("check_bom", b_args, b_res),
            ("find_oven_slots", s_args, s_res),
        ):
            fact_rows.extend(
                self._step_fact_rows(
                    thread_id=thread_id,
                    plan_id=plan.plan_id,
                    tool_name=tool_name,
                    args_hash=stable_args_hash(tool_args),
                    result=tool_res,
                )
            )
        self.ledger.record_facts_batch(fact_rows)
        out["pricing"] = p_res
        out["inventory_check"] = b_res
        out["oven_slot"] = s_res

        return out

    async def run_dry_run(
        self,
        *,
        card: OwnerApprovalCard,
        decision: OwnerDecision,
        slot_start: str,
        slot_end: str,
        final_pricing: PricingBreakdown,
        gateway: Any,
    ) -> DryRunReport:
        """Dry-run validation before committing external writes (B15)."""
        errors: list[str] = []
        checks: list[dict[str, Any]] = []

        paused = self.ledger.get_runtime_kv("system_paused") == "true"
        if paused:
            errors.append("System is paused by owner (/pause)")
            checks.append({"check": "kill_switch", "ok": False})
            return DryRunReport(
                approval_id=card.approval_id,
                passed=False,
                paused=True,
                checks=checks,
                errors=errors,
            )
        checks.append({"check": "kill_switch", "ok": True})

        order_id = card.existing_order_id or card.approval_id
        # Re-check oven availability (ignoring own order_id if already committed on replay!)
        oven_effect = self.ledger.get_effect(card.approval_id, "book_oven_slot")
        if not (oven_effect and oven_effect.get("status") == "committed"):
            bookings = await gateway.list_oven_bookings()
            other_bookings = [b for b in bookings if b.get("order_id") != order_id]
            from datetime import datetime

            try:
                s_dt = datetime.fromisoformat(slot_start)
                used = self.registry.scheduler._used_units_in_window(s_dt, other_bookings)
                req_units = card.oven_slot.required_oven_units if card.oven_slot else 1
                max_u = self.registry.scheduler.max_oven_units
                slot_ok = (used + req_units) <= max_u
                checks.append({"check": "live_oven_capacity", "ok": slot_ok, "used": used, "req": req_units})
                if not slot_ok and decision.action == "approve" and card.oven_slot and card.oven_slot.available:
                    errors.append(
                        f"Oven slot capacity changed since card dispatch ({used}+{req_units} > {max_u})"
                    )
            except ValueError as exc:
                checks.append({"check": "live_oven_capacity", "ok": False, "error": str(exc)})
        else:
            checks.append({"check": "live_oven_capacity", "ok": True, "replayed_already_committed": True})

        # Re-check inventory availability
        stock = await gateway.read_inventory()
        checks.append({"check": "live_inventory_read", "ok": len(stock) > 0, "items": len(stock)})

        # Render invoice PDF in memory to prove PDF layout succeeds before writing
        pdf_preview_bytes = 0
        if card.lines:
            try:
                from contracts.mcp_contracts import GenerateInvoiceRequest
                from src.mcp_servers.invoice_server import InvoiceBackend

                inv_req = GenerateInvoiceRequest(
                    order_id=order_id,
                    bakery_name_ar=self.settings.bakery_name_ar,
                    bakery_name_en=self.settings.bakery_name_en,
                    customer_name=card.customer_name,
                    customer_phone=card.customer_phone,
                    delivery_mode=decision.edited_delivery_mode or card.delivery_mode,
                    delivery_zone=card.delivery_zone,
                    scheduled_slot_start=slot_start,
                    lines=card.lines,
                    pricing=final_pricing,
                    allergy_notes=card.allergy_banner,
                    owner_notes=decision.edited_notes,
                )
                import tempfile

                with tempfile.TemporaryDirectory() as tmp_inv_dir:
                    tmp_settings = self.settings.model_copy(
                        update={"invoice_output_dir": tmp_inv_dir}
                    )
                    tmp_res = await asyncio.to_thread(
                        InvoiceBackend(tmp_settings).generate_arabic_pdf, inv_req
                    )
                    pdf_preview_bytes = tmp_res.file_size_bytes
                checks.append({"check": "pdf_in_memory_render", "ok": pdf_preview_bytes > 500, "bytes": pdf_preview_bytes})
            except Exception as exc:  # noqa: BLE001
                errors.append(f"PDF dry-run render failed: {exc}")
                checks.append({"check": "pdf_in_memory_render", "ok": False})

        return DryRunReport(
            approval_id=card.approval_id,
            passed=len(errors) == 0,
            paused=False,
            checks=checks,
            errors=errors,
            pdf_bytes_preview=pdf_preview_bytes,
        )

    async def execute_approved_effects(
        self,
        *,
        card: OwnerApprovalCard,
        decision: OwnerDecision,
        final_pricing: PricingBreakdown,
        slot_start: str,
        slot_end: str,
        delivery_mode: DeliveryMode,
        gateway: Any,
        reply_builder: Any,
        customer_chat_id: str | None,
        simulate_crash_after_effect: str | None = None,
    ) -> dict[str, Any]:
        """Execute approved write effects idempotently through the `effects` table (D3, D7)."""
        order_id = card.existing_order_id or card.approval_id
        invoice_res: dict[str, Any] | None = None
        order_res: dict[str, Any] | None = None
        cal_res: dict[str, Any] | None = None
        dispatches: list[dict[str, Any]] = []

        async def _compensate_committed(reason: str) -> None:
            # Compensate reversible prior effects on commit-time race or partial failure
            up_eff = self.ledger.get_effect(card.approval_id, "upsert_order")
            if up_eff and up_eff.get("status") == "committed":
                await gateway.upsert_order(
                    UpsertOrderRequest(
                        order_id=order_id,
                        thread_id=card.thread_id,
                        customer_phone=card.customer_phone,
                        customer_name=card.customer_name,
                        status="cancelled_pending_owner",
                        delivery_mode=delivery_mode,
                        delivery_zone=card.delivery_zone,
                        delivery_address=card.delivery_address,
                        scheduled_slot_start=slot_start,
                        scheduled_slot_end=slot_end,
                        lines=card.lines,
                        pricing=final_pricing,
                        owner_notes=f"Auto-compensated: {reason}",
                    )
                )
                self.ledger.mark_effect_compensated(
                    approval_id=card.approval_id,
                    effect_key="upsert_order",
                    info={"compensated_reason": reason},
                )
            cal_eff = self.ledger.get_effect(card.approval_id, "book_oven_slot")
            if cal_eff and cal_eff.get("status") == "committed":
                await gateway.cancel_oven_slot(order_id)
                self.ledger.mark_effect_compensated(
                    approval_id=card.approval_id,
                    effect_key="book_oven_slot",
                    info={"compensated_reason": reason},
                )

        # Effect 1: Generate Arabic PDF invoice
        eff1_state = self.ledger.claim_effect(
            run_id=card.run_id,
            approval_id=card.approval_id,
            effect_key="generate_invoice",
            compensating_action="unlink_invoice_pdf",
        )
        if eff1_state == "already_committed":
            prev = self.ledger.get_effect(card.approval_id, "generate_invoice")
            invoice_res = (prev or {}).get("payload")
        else:
            invoice_res = await gateway.generate_arabic_pdf_invoice(
                GenerateInvoiceRequest(
                    order_id=order_id,
                    bakery_name_ar=self.settings.bakery_name_ar,
                    bakery_name_en=self.settings.bakery_name_en,
                    customer_name=card.customer_name,
                    customer_phone=card.customer_phone,
                    delivery_mode=delivery_mode,
                    delivery_zone=card.delivery_zone,
                    delivery_address=card.delivery_address,
                    scheduled_slot_start=slot_start,
                    lines=card.lines,
                    pricing=final_pricing,
                    allergy_notes=card.allergy_banner,
                    owner_notes=decision.edited_notes,
                )
            )
            self.ledger.mark_effect_committed(
                approval_id=card.approval_id,
                effect_key="generate_invoice",
                external_id=str(invoice_res["sha256_digest"]),
                payload=invoice_res,
            )

        if simulate_crash_after_effect == "generate_invoice":
            raise RuntimeError("Simulated crash after generate_invoice for D7 recovery test")

        # Effect 2: Upsert order record
        eff2_state = self.ledger.claim_effect(
            run_id=card.run_id,
            approval_id=card.approval_id,
            effect_key="upsert_order",
            compensating_action="mark_order_cancelled_pending_owner",
        )
        if eff2_state == "already_committed":
            prev = self.ledger.get_effect(card.approval_id, "upsert_order")
            order_res = (prev or {}).get("payload")
        else:
            order_res = await gateway.upsert_order(
                UpsertOrderRequest(
                    order_id=order_id,
                    thread_id=card.thread_id,
                    customer_phone=card.customer_phone,
                    customer_name=card.customer_name,
                    status="confirmed",
                    delivery_mode=delivery_mode,
                    delivery_zone=card.delivery_zone,
                    delivery_address=card.delivery_address,
                    scheduled_slot_start=slot_start,
                    scheduled_slot_end=slot_end,
                    lines=card.lines,
                    pricing=final_pricing,
                    allergy_flag=bool(card.allergy_banner),
                    allergy_notes=card.allergy_banner,
                    owner_notes=decision.edited_notes,
                    invoice_path=(invoice_res or {}).get("pdf_path"),
                )
            )
            self.ledger.mark_effect_committed(
                approval_id=card.approval_id,
                effect_key="upsert_order",
                external_id=str(order_res["sheet_row_id"]),
                payload=order_res,
            )

        if simulate_crash_after_effect == "upsert_order":
            raise RuntimeError("Simulated crash after upsert_order for D7 recovery test")

        # Effect 3: Deduct BOM inventory
        if card.inventory and card.inventory.requirements:
            eff3_state = self.ledger.claim_effect(
                run_id=card.run_id,
                approval_id=card.approval_id,
                effect_key="deduct_inventory_bom",
                compensating_action="restore_inventory_bom",
            )
            if eff3_state != "already_committed":
                ded_res = await gateway.deduct_inventory_bom(
                    DeductInventoryRequest(
                        order_id=order_id,
                        requirements=card.inventory.requirements,
                    )
                )
                self.ledger.mark_effect_committed(
                    approval_id=card.approval_id,
                    effect_key="deduct_inventory_bom",
                    external_id=order_id,
                    payload=ded_res,
                )
                if self.on_bom_deducted is not None:
                    with contextlib.suppress(Exception):
                        await self.on_bom_deducted(ded_res)

        if simulate_crash_after_effect == "deduct_inventory_bom":
            raise RuntimeError("Simulated crash after deduct_inventory_bom for D7 recovery test")

        # Effect 4: Book oven slot (with commit-time race re-check!)
        eff4_state = self.ledger.claim_effect(
            run_id=card.run_id,
            approval_id=card.approval_id,
            effect_key="book_oven_slot",
            compensating_action="cancel_oven_slot",
        )
        if eff4_state == "already_committed":
            prev = self.ledger.get_effect(card.approval_id, "book_oven_slot")
            cal_res = (prev or {}).get("payload")
        else:
            try:
                cal_res = await gateway.book_oven_slot(
                    BookOvenSlotRequest(
                        order_id=order_id,
                        customer_name=card.customer_name,
                        slot_start=slot_start,
                        slot_end=slot_end,
                        required_oven_units=card.oven_slot.required_oven_units if card.oven_slot else 1,
                        summary=f"{order_id} - {card.customer_name}",
                        description=card.summary_en,
                    )
                )
                self.ledger.mark_effect_committed(
                    approval_id=card.approval_id,
                    effect_key="book_oven_slot",
                    external_id=str(cal_res["event_id"]),
                    payload=cal_res,
                )
            except Exception as exc:  # noqa: BLE001
                self.ledger.mark_effect_failed(
                    approval_id=card.approval_id,
                    effect_key="book_oven_slot",
                    error_msg=str(exc),
                )
                await _compensate_committed(str(exc))
                raise

        if simulate_crash_after_effect == "book_oven_slot":
            raise RuntimeError("Simulated crash after book_oven_slot for D7 recovery test")

        # Effect 5 & 6: Customer notification + Invoice PDF send
        if inspect.iscoroutinefunction(reply_builder):
            reply = await reply_builder(
                card=card,
                decision=decision,
                final_pricing=final_pricing,
                invoice_url=(invoice_res or {}).get("pdf_url"),
            )
        else:
            reply = await asyncio.to_thread(
                reply_builder,
                card=card,
                decision=decision,
                final_pricing=final_pricing,
                invoice_url=(invoice_res or {}).get("pdf_url"),
            )
        eff5_state = self.ledger.claim_effect(
            run_id=card.run_id,
            approval_id=card.approval_id,
            effect_key="send_customer_confirmation",
            compensating_action="send_correction_notice_and_alert_owner",
        )
        if eff5_state == "already_committed":
            prev5 = self.ledger.get_effect(card.approval_id, "send_customer_confirmation")
            if prev5 and prev5.get("payload"):
                dispatches.append(prev5["payload"])
        else:
            if card.channel == "telegram":
                if customer_chat_id:
                    import html

                    d_txt = await gateway.send_telegram_text(
                        SendTelegramTextRequest(
                            chat_id=customer_chat_id,
                            text=html.escape(reply),
                            thread_id=card.thread_id,
                        )
                    )
                    dispatches.append(d_txt)
                    self.ledger.mark_effect_committed(
                        approval_id=card.approval_id,
                        effect_key="send_customer_confirmation",
                        external_id=str(d_txt.get("message_id", "")),
                        payload=d_txt,
                    )
                else:
                    self.ledger.mark_effect_committed(
                        approval_id=card.approval_id,
                        effect_key="send_customer_confirmation",
                        external_id="no_active_chat_id",
                        payload={"skipped": True},
                    )
            else:
                d_txt = await gateway.send_text_message(
                    SendWhatsAppTextRequest(
                        to_phone=card.customer_phone,
                        body=reply,
                        thread_id=card.thread_id,
                    )
                )
                dispatches.append(d_txt)
                self.ledger.mark_effect_committed(
                    approval_id=card.approval_id,
                    effect_key="send_customer_confirmation",
                    external_id=str(d_txt.get("message_id", "")),
                    payload=d_txt,
                )

        eff6_state = self.ledger.claim_effect(
            run_id=card.run_id,
            approval_id=card.approval_id,
            effect_key="send_invoice_pdf",
            compensating_action="send_correction_notice_and_alert_owner",
        )
        if eff6_state == "already_committed":
            prev6 = self.ledger.get_effect(card.approval_id, "send_invoice_pdf")
            if prev6 and prev6.get("payload"):
                dispatches.append(prev6["payload"])
        else:
            if card.channel == "telegram":
                if customer_chat_id and invoice_res:
                    import html

                    d_doc = await gateway.send_telegram_document(
                        SendTelegramDocumentRequest(
                            chat_id=customer_chat_id,
                            document_path=invoice_res["pdf_path"],
                            caption=html.escape(f"فاتورة طلب رقم {order_id}"),
                            filename=f"{order_id}.pdf",
                            thread_id=card.thread_id,
                        )
                    )
                    dispatches.append(d_doc)
                    self.ledger.mark_effect_committed(
                        approval_id=card.approval_id,
                        effect_key="send_invoice_pdf",
                        external_id=str(d_doc.get("message_id", "")),
                        payload=d_doc,
                    )
                else:
                    self.ledger.mark_effect_committed(
                        approval_id=card.approval_id,
                        effect_key="send_invoice_pdf",
                        external_id="no_active_chat_id",
                        payload={"skipped": True},
                    )
            else:
                d_doc = await gateway.send_document_media(
                    SendWhatsAppDocumentRequest(
                        to_phone=card.customer_phone,
                        document_path=(invoice_res or {})["pdf_path"],
                        caption=f"فاتورة طلب رقم {order_id}",
                        filename=f"{order_id}.pdf",
                        thread_id=card.thread_id,
                    )
                )
                dispatches.append(d_doc)
                self.ledger.mark_effect_committed(
                    approval_id=card.approval_id,
                    effect_key="send_invoice_pdf",
                    external_id=str(d_doc.get("message_id", "")),
                    payload=d_doc,
                )

        return {
            "order_id": order_id,
            "invoice_result": invoice_res,
            "order_record": order_res,
            "calendar_booking": cal_res,
            "customer_reply": reply,
            "dispatches": dispatches,
        }

    async def verify_committed_effects(
        self,
        *,
        approval_id: str,
        order_id: str,
        invoice_result: dict[str, Any] | None,
        gateway: Any,
    ) -> VerificationReport:
        """Post-execution read-back verification across Sheets, Calendar, Invoice & Messaging (B8)."""
        checks: list[dict[str, Any]] = []
        failures: list[str] = []
        compensating: list[str] = []

        # 1. Read back order from Sheets/SQLite
        orders, bookings = await asyncio.gather(
            gateway.list_orders(), gateway.list_oven_bookings()
        )
        found_order = next((o for o in orders if o.get("order_id") == order_id), None)
        if found_order and found_order.get("status") == "confirmed":
            checks.append({"target": "orders_store", "ok": True, "order_id": order_id})
        else:
            failures.append(f"Order {order_id} missing or not confirmed in orders_store")
            checks.append({"target": "orders_store", "ok": False})
            compensating.append(f"Retry upsert_order for {order_id}")

        # 2. Read back oven booking from Calendar
        found_booking = next((b for b in bookings if b.get("order_id") == order_id), None)
        if found_booking:
            checks.append(
                {
                    "target": "oven_calendar",
                    "ok": True,
                    "event_id": found_booking.get("event_id"),
                }
            )
        else:
            failures.append(f"Oven calendar booking missing for {order_id}")
            checks.append({"target": "oven_calendar", "ok": False})
            compensating.append(f"Re-book oven slot for {order_id} or notify owner")

        # 3. Verify PDF file on disk & SHA-256
        import hashlib
        from pathlib import Path

        if invoice_result and invoice_result.get("pdf_path"):
            pdf_p = Path(str(invoice_result["pdf_path"]))
            if pdf_p.exists() and pdf_p.stat().st_size > 500:
                actual_sha = hashlib.sha256(pdf_p.read_bytes()).hexdigest()
                sha_ok = actual_sha == invoice_result.get("sha256_digest")
                checks.append({"target": "arabic_pdf_invoice", "ok": sha_ok, "sha256": actual_sha[:16]})
                if not sha_ok:
                    failures.append(f"Invoice SHA-256 mismatch for {order_id}")
                    compensating.append("Regenerate Arabic PDF invoice")
            else:
                failures.append(f"Invoice PDF missing on disk for {order_id}")
                checks.append({"target": "arabic_pdf_invoice", "ok": False})
                compensating.append("Regenerate Arabic PDF invoice")

        # 4. Verify message dispatch effect proof
        msg_eff = self.ledger.get_effect(approval_id, "send_customer_confirmation")
        if msg_eff and msg_eff.get("status") == "committed" and msg_eff.get("external_id"):
            checks.append({"target": "customer_notification", "ok": True, "message_id": msg_eff["external_id"]})
        else:
            failures.append("Customer notification delivery proof missing")
            checks.append({"target": "customer_notification", "ok": False})
            compensating.append("Resend customer confirmation message")

        return VerificationReport(
            approval_id=approval_id,
            order_id=order_id,
            verified=len(failures) == 0,
            checks=checks,
            failures=failures,
            compensating_actions=compensating,
        )
