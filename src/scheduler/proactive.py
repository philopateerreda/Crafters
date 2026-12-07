"""Bounded in-process asyncio proactive scheduler (Phase C1)."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import html
import json
import logging
from datetime import UTC, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from contracts.mcp_contracts import SendTelegramCardRequest, SendTelegramTextRequest
from contracts.schemas import OwnerApprovalCard
from src.agent.trace import WatchdogTracker
from src.channels.cards import render_telegram_approval_card_html, telegram_card_keyboard
from src.channels.privacy import PseudonymService
from src.config import Settings
from src.observability.tracing import redact_secrets

if TYPE_CHECKING:
    from src.graph.workflow import MicroCraftWorkflowEngine

logger = logging.getLogger(__name__)


def _resolve_tz(name: str):
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        return timezone(timedelta(hours=3))


class ProactiveScheduler:
    """In-process asyncio scheduler for Amman 07:30 digest, deposit follow-ups, and BOM low-stock alerts."""

    def __init__(self, engine: MicroCraftWorkflowEngine, settings: Settings) -> None:
        self.engine = engine
        self.settings = settings
        self.ledger = engine.nodes.ledger
        self.gateway = engine.nodes.gateway
        self.privacy = PseudonymService(self.ledger, settings)
        self.tz = _resolve_tz(settings.timezone)
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    def is_paused(self) -> bool:
        return self.ledger.get_runtime_kv("system_paused") == "true"

    def _load_bom_thresholds(self) -> dict[str, tuple[float, str]]:
        """Load per-ingredient reorder thresholds and Arabic names from recipes_bom.json."""
        bom_path = self.settings.resolve_path(self.settings.recipes_bom_path)
        thresholds: dict[str, tuple[float, str]] = {}
        if not bom_path.exists():
            return thresholds
        bom_data = json.loads(bom_path.read_text(encoding="utf-8"))
        ingredients = bom_data.get("ingredients") or []
        if isinstance(ingredients, dict):
            for ing_id, meta in ingredients.items():
                thresholds[str(ing_id)] = (
                    float(meta.get("reorder_threshold", 0.0)),
                    str(meta.get("name_ar", ing_id)),
                )
        elif isinstance(ingredients, list):
            for meta in ingredients:
                ing_id = str(meta.get("ingredient_id") or "")
                if ing_id:
                    thresholds[ing_id] = (
                        float(meta.get("reorder_threshold", 0.0)),
                        str(meta.get("name_ar", ing_id)),
                    )
        return thresholds

    async def start(self) -> bool:
        if not self.settings.proactive_scheduler_enabled:
            return False
        if self._task is not None and not self._task.done():
            return True
        self._stop_event.clear()
        self._task = asyncio.create_task(self._loop(), name="proactive-scheduler")
        return True

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.run_tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("Proactive scheduler tick error: %s", redact_secrets(str(exc)))
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=self.settings.proactive_tick_interval_sec,
                )

    async def handle_command(self, cmd: str) -> dict[str, Any]:
        """Handle Owner `/digest_now` and `/followups_now` commands from ChannelRegistry."""
        if cmd == "/digest_now":
            return await self.daily_owner_digest(force=True)
        if cmd == "/followups_now":
            return await self.deposit_followup(force=True)
        return {
            "status": "ignored",
            "execution_path": "PROACTIVE_UNKNOWN_CMD",
            "customer_reply": f"أمر غير مدعوم للمجدول: {cmd}",
        }

    async def run_tick(self, *, now: datetime | None = None) -> dict[str, Any]:
        """Run one bounded scheduler sweep across all three proactive jobs."""
        if self.is_paused():
            self.ledger.append(
                thread_id="scheduler-proactive",
                run_id=f"sched-pause-{datetime.now(UTC).strftime('%Y%m%d%H%M')}",
                event_type="proactive_skipped_paused",
                actor="scheduler",
                payload={"reason": "system_paused"},
            )
            return {
                "status": "paused",
                "digest": {"status": "paused", "sent": False},
                "followups": {"status": "paused", "dispatched": 0},
                "low_stock": {"status": "paused", "triggered": False},
            }

        wd = WatchdogTracker(self.settings)
        wd.record_step(1)
        digest_res = await self.daily_owner_digest(now=now, force=False)
        wd.record_step(1)
        follow_res = await self.deposit_followup(now=now, force=False)
        wd.record_step(1)
        stock_res = await self.low_stock_trigger(now=now)
        return {
            "status": "ok",
            "digest": digest_res,
            "followups": follow_res,
            "low_stock": stock_res,
        }

    async def daily_owner_digest(
        self,
        *,
        now: datetime | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Compile morning Arabic digest at 07:30 Asia/Amman (read-only + owner notification)."""
        if self.is_paused():
            return {
                "status": "paused",
                "sent": False,
                "execution_path": "OWNER_CMD_PAUSED",
                "customer_reply": "⏸️ المجدول متوقف مؤقتاً بسبب تفعيل (/pause). أرسل /resume لاستئنافه.",
            }

        now_utc = now or datetime.now(UTC)
        amman_now = now_utc.astimezone(self.tz)
        due_today = (
            amman_now.hour > self.settings.proactive_digest_hour
            or (
                amman_now.hour == self.settings.proactive_digest_hour
                and amman_now.minute >= self.settings.proactive_digest_minute
            )
        )
        if not force and not due_today:
            return {"status": "not_due_yet", "sent": False, "amman_time": amman_now.isoformat()}

        day_key = f"proactive_digest:{amman_now.date().isoformat()}"
        if not force and self.ledger.get_runtime_kv(day_key):
            return {"status": "already_sent", "sent": False, "day_key": day_key}

        orders = await self.gateway.list_orders(status="confirmed")
        bookings = await self.gateway.list_oven_bookings()
        stock = await self.gateway.read_inventory()
        pending = self.ledger.list_pending_approvals()

        thresholds = self._load_bom_thresholds()

        low_items: list[str] = []
        for ing_id, qty in stock.items():
            thr, name_ar = thresholds.get(ing_id, (500.0, ing_id))
            if float(qty) <= thr:
                low_items.append(f"{name_ar} ({qty:g})")

        total_jod = sum(float((o.get("pricing") or {}).get("total_jod", 0.0)) for o in orders)
        digest_text = (
            f"🌅 الملخص الصباحي للمخبز ({amman_now.date().isoformat()}):\n"
            f"• الطلبيات المؤكدة: {len(orders)} (إجمالي {total_jod:.2f} د.أ)\n"
            f"• حجوزات الفرن النشطة: {len(bookings)}\n"
            f"• بطاقات بانتظار قرارك: {len(pending)}\n"
            + (
                f"• تنبيهات مخزون منخفض: {'، '.join(low_items[:5])}"
                if low_items
                else "• المخزون: جميع المواد الأساسية فوق حد إعادة الطلب ✅"
            )
        )

        dispatched_channel = "audit_only"
        owner_chat = self.privacy.resolve_owner_telegram_chat_id()
        if owner_chat:
            await self.gateway.send_telegram_text(
                SendTelegramTextRequest(
                    chat_id=owner_chat,
                    text=html.escape(digest_text),
                    thread_id=f"proactive-digest-{amman_now.date().isoformat()}",
                    parse_mode="HTML",
                )
            )
            dispatched_channel = "telegram"

        self.ledger.set_runtime_kv(day_key, now_utc.isoformat())
        self.ledger.append(
            thread_id=f"proactive-digest-{amman_now.date().isoformat()}",
            run_id=f"digest-{amman_now.strftime('%Y%m%d%H%M')}",
            event_type="proactive_daily_digest",
            actor="scheduler",
            payload={
                "day_key": day_key,
                "confirmed_orders": len(orders),
                "bookings": len(bookings),
                "pending_hitl": len(pending),
                "low_items_count": len(low_items),
                "channel": dispatched_channel,
            },
        )
        return {
            "status": "sent",
            "sent": True,
            "execution_path": "OWNER_CMD_DIGEST",
            "channel": dispatched_channel,
            "customer_reply": digest_text,
            "confirmed_orders": len(orders),
            "pending_hitl": len(pending),
            "low_items": low_items,
        }

    async def deposit_followup(
        self,
        *,
        now: datetime | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Detect unpaid deposits >= 2h old and queue Owner HITL follow-up cards (zero unapproved sends)."""
        if self.is_paused():
            return {
                "status": "paused",
                "dispatched": 0,
                "execution_path": "OWNER_CMD_PAUSED",
                "customer_reply": "⏸️ متابعة العربون متوقفة مؤقتاً بسبب تفعيل (/pause).",
            }

        now_utc = now or datetime.now(UTC)
        min_age = timedelta(hours=self.settings.proactive_followup_hours)
        pending = self.ledger.list_pending_approvals()
        orders = await self.gateway.list_orders()

        candidates: list[dict[str, Any]] = []
        # 1. Pending slot/order cards >= 2h awaiting decision with deposit > 0
        for rec in pending:
            card = rec.get("card") or {}
            if card.get("card_type") in {"deposit_followup", "owner_procurement"}:
                continue
            dep = float(((card.get("pricing") or {}).get("deposit_required_jod")) or 0.0)
            if dep <= 0.0:
                continue
            try:
                dt = datetime.fromisoformat(str(rec["dispatched_at"]))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                if (now_utc - dt) >= min_age:
                    candidates.append(
                        {
                            "target_id": str(rec["approval_id"]),
                            "thread_id": str(rec["thread_id"]),
                            "customer_phone": str(card.get("customer_phone") or ""),
                            "customer_name": str(card.get("customer_name") or "عميل"),
                            "deposit_jod": dep,
                            "channel": str(rec.get("channel") or card.get("channel") or "telegram"),
                        }
                    )
            except ValueError:
                continue

        # 2. Confirmed orders requiring deposit >= 2h old without deposit_paid flag
        for ord_row in orders:
            pricing = ord_row.get("pricing") or {}
            dep = float(pricing.get("deposit_required_jod") or 0.0)
            if dep <= 0.0 or ord_row.get("deposit_paid"):
                continue
            oid = str(ord_row.get("order_id") or "")
            tid = str(ord_row.get("thread_id") or "")
            if not oid or tid.startswith("seed-thread-") or any(c["target_id"] == oid for c in candidates):
                continue
            ts_str = str(ord_row.get("updated_at") or "")
            if not ts_str:
                continue
            try:
                dt = datetime.fromisoformat(ts_str)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                if (now_utc - dt) >= min_age:
                    candidates.append(
                        {
                            "target_id": oid,
                            "thread_id": str(ord_row.get("thread_id") or f"fu-{oid}"),
                            "customer_phone": str(ord_row.get("customer_phone") or ""),
                            "customer_name": str(ord_row.get("customer_name") or "عميل"),
                            "deposit_jod": dep,
                            "channel": "telegram",
                        }
                    )
            except ValueError:
                continue

        owner_chat = self.privacy.resolve_owner_telegram_chat_id()
        created_cards: list[str] = []
        for cand in candidates:
            kv_key = f"proactive_followup:{cand['target_id']}"
            if self.ledger.get_runtime_kv(kv_key):
                continue

            fu_id = f"FU-{hashlib.sha256(cand['target_id'].encode()).hexdigest()[:6].upper()}"
            fu_thread = f"proactive-followup-{cand['target_id']}"
            summary_ar = (
                f"⏰ متابعة عربون مقترحة للطلب/المرجع {cand['target_id']}\n"
                f"العميل: {cand['customer_name']} | العربون المطلوب: {cand['deposit_jod']:.2f} د.أ\n"
                f"هل تود إرسال تذكير لطيف للعميل بدفع العربون أو تحرير موعد الفرن؟"
            )
            card = OwnerApprovalCard(
                approval_id=fu_id,
                run_id=f"run-{fu_id.lower()}",
                thread_id=fu_thread,
                card_type="deposit_followup",
                channel=cand["channel"],  # type: ignore[arg-type]
                customer_phone=cand["customer_phone"],
                customer_name=cand["customer_name"],
                delivery_mode="pickup",
                existing_order_id=cand["target_id"],
                summary_ar=summary_ar,
                summary_en=f"Deposit follow-up {cand['target_id']} ({cand['deposit_jod']:.2f} JOD)",
                created_at=now_utc.isoformat(),
            )
            self.ledger.register_hitl_dispatch(
                run_id=card.run_id,
                approval_id=card.approval_id,
                thread_id=card.thread_id,
                card_payload=card.model_dump(),
                channel="telegram",
            )
            if owner_chat:
                resp = await self.gateway.send_telegram_approval_card(
                    SendTelegramCardRequest(
                        chat_id=owner_chat,
                        approval_id=card.approval_id,
                        run_id=card.run_id,
                        thread_id=card.thread_id,
                        body_html=render_telegram_approval_card_html(card),
                        buttons=telegram_card_keyboard(card.approval_id),
                    )
                )
                self.ledger.record_card_delivery(
                    card.run_id, owner_chat, str(resp["message_id"])
                )
            self.ledger.set_runtime_kv(kv_key, now_utc.isoformat())
            self.ledger.append(
                thread_id=card.thread_id,
                run_id=card.run_id,
                event_type="proactive_deposit_followup_card",
                actor="scheduler",
                payload={"approval_id": card.approval_id, "target_id": cand["target_id"]},
            )
            created_cards.append(card.approval_id)

        reply = (
            f"⏰ فحص متابعة العربون: تم رصد {len(candidates)} حالة مؤهلة وإنشاء {len(created_cards)} بطاقة موافقة للمالك."
            if (candidates or force)
            else "لا توجد طلبات بانتظار متابعة العربون حالياً."
        )
        return {
            "status": "ok",
            "dispatched": len(created_cards),
            "candidates": len(candidates),
            "approval_ids": created_cards,
            "execution_path": "OWNER_CMD_FOLLOWUPS",
            "customer_reply": reply,
        }

    async def low_stock_trigger(
        self,
        *,
        deduct_response: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Inspect BOM low-stock alerts and draft an Owner HITL procurement card (never commits writes)."""
        if self.is_paused():
            return {"status": "paused", "triggered": False}

        now_utc = now or datetime.now(UTC)
        amman_date = now_utc.astimezone(self.tz).date().isoformat()
        stock = await self.gateway.read_inventory()
        thresholds = self._load_bom_thresholds()

        low_ids: list[str] = []
        for ing_id, (thr, _name_ar) in thresholds.items():
            if ing_id in stock and float(stock[ing_id]) <= thr:
                low_ids.append(ing_id)

        explicit_alerts = list((deduct_response or {}).get("low_stock_alerts") or [])
        if not low_ids and not explicit_alerts:
            return {"status": "ok", "triggered": False, "low_items": []}

        # Deduplicate once per day for the exact set of low ingredients
        sig_input = ",".join(sorted(low_ids)) or ",".join(sorted(explicit_alerts))
        batch_hash = hashlib.sha256(sig_input.encode("utf-8")).hexdigest()[:8]
        kv_key = f"proactive_low_stock:{amman_date}:{batch_hash}"
        if self.ledger.get_runtime_kv(kv_key):
            return {"status": "already_triggered", "triggered": False, "low_items": low_ids}

        owner_chat = self.privacy.resolve_owner_telegram_chat_id()
        tid = f"proactive-lowstock-{amman_date}-{batch_hash}"
        self.ledger.set_runtime_kv(kv_key, now_utc.isoformat())

        res = await self.engine.process_message(
            thread_id=tid,
            customer_phone=self.settings.owner_whatsapp_number,
            customer_name="تنبيه المخزون التلقائي",
            text="جهّزلي طلبيات اليوم وقائمة المشتريات",
            channel="telegram" if owner_chat else "console",
            chat_id=owner_chat,
            is_owner=True,
        )
        self.ledger.append(
            thread_id=tid,
            run_id=str(res.get("run_id") or f"low-{batch_hash}"),
            event_type="proactive_low_stock_hitl_drafted",
            actor="scheduler",
            payload={
                "low_ids": low_ids,
                "explicit_alerts": explicit_alerts,
                "approval_id": (res.get("approval_card") or {}).get("approval_id"),
            },
        )
        return {
            "status": "triggered",
            "triggered": True,
            "thread_id": tid,
            "low_items": low_ids or explicit_alerts,
            "approval_card": res.get("approval_card"),
        }
