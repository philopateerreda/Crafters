"""Shared channel protocol, HITL resume parity, and unified handle_inbound entrypoint."""

from __future__ import annotations

import asyncio
import html
import logging
import uuid
from typing import TYPE_CHECKING, Any, Protocol

from contracts.mcp_contracts import (
    FinalizeTelegramCardRequest,
    SendTelegramTextRequest,
    SendWhatsAppTextRequest,
)
from contracts.schemas import InboundMessage, OwnerApprovalCard, OwnerDecision
from src.channels.cards import render_finalized_card_html
from src.channels.privacy import PseudonymService
from src.observability.tracing import redact_secrets

if TYPE_CHECKING:
    from src.graph.workflow import MicroCraftWorkflowEngine

logger = logging.getLogger(__name__)

_RESUME_LOCKS: dict[str, asyncio.Lock] = {}


class ChannelAdapter(Protocol):
    """Protocol implemented by every messaging channel adapter."""

    channel_name: str

    async def send_text(self, chat_id: str, text: str, *, thread_id: str) -> dict[str, Any]:
        """Deliver a plain or escaped conversational reply to the user."""
        ...


async def resume_hitl_decision(
    engine: MicroCraftWorkflowEngine,
    identifier: str,
    decision: OwnerDecision,
    *,
    is_approval_id: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Shared atomic HITL resume function used by Console (/api/hitl/resume), Telegram, and WhatsApp.

    Returns (claimed_and_executed, payload_dict). Serialized per thread inside the process;
    cross-process double taps remain guarded by the SQLite CAS in `try_claim_hitl_decision`.
    """
    ledger = engine.nodes.ledger
    rec = (
        ledger.get_dispatch_by_approval_id(identifier)
        if is_approval_id
        else ledger.get_dispatch_record(identifier)
    )
    lock_key = str(rec["thread_id"]) if rec else identifier
    lock = _RESUME_LOCKS.get(lock_key)
    if lock is None:
        lock = asyncio.Lock()
        _RESUME_LOCKS[lock_key] = lock
    async with lock:
        try:
            return await _resume_hitl_decision_locked(
                engine, identifier, decision, is_approval_id=is_approval_id
            )
        finally:
            # Event-loop single-threaded: safe to evict an idle lock with no waiters.
            if not lock.locked() and not getattr(lock, "_waiters", None):
                _RESUME_LOCKS.pop(lock_key, None)


async def _resume_hitl_decision_locked(
    engine: MicroCraftWorkflowEngine,
    identifier: str,
    decision: OwnerDecision,
    *,
    is_approval_id: bool,
) -> tuple[bool, dict[str, Any]]:
    ledger = engine.nodes.ledger
    rec = (
        ledger.get_dispatch_by_approval_id(identifier)
        if is_approval_id
        else ledger.get_dispatch_record(identifier)
    )
    if rec is None:
        # Console /api/hitl/resume passes thread_id directly; resolve latest pending card
        pending = [p for p in ledger.list_pending_approvals() if p["thread_id"] == identifier]
        if pending:
            rec = pending[0]
        else:
            state_now = await engine.get_thread_state(identifier)
            if not state_now["interrupted"]:
                return False, {
                    "error": "not_interrupted",
                    "detail": f"Thread {identifier} is not awaiting HITL approval",
                }
            next_nodes = state_now.get("next_nodes") or []
            if next_nodes and next_nodes[0] != "await_owner_decision":
                # Durable mid-node crash after the decision: continue the graph.
                res = await engine.resume_hitl(thread_id=identifier, decision=decision)
                return True, res
            # A concurrent decision already claimed the card (it no longer appears as
            # pending) or the durable card row is gone. Never blind-resume: doing so
            # bypassed the CAS and ran two graph turns concurrently on one thread.
            return False, {
                "error": "already_decided",
                "detail": (
                    f"Thread {identifier} is interrupted but has no pending approval card; "
                    "refusing blind resume (card already claimed or expired)."
                ),
            }

    # Recovery for a crash after the card was claimed/superseded but before the graph
    # checkpointed the next node: continue the durable graph instead of refusing forever.
    if (
        decision.action in {"approve", "edit"}
        and (
            rec.get("decision_status") == "superseded"
            or str(rec.get("decision_status") or "").startswith("claiming:")
        )
    ):
        state_now = await engine.get_thread_state(rec["thread_id"])
        next_nodes = state_now.get("next_nodes") or []
        if next_nodes and next_nodes[0] != "await_owner_decision":
            res = await engine.resume_hitl(thread_id=rec["thread_id"], decision=decision)
            return True, res

    if decision.action == "edit" and decision.recompute_only:
        if rec.get("decision_status") != "pending":
            return False, {
                "error": "already_decided",
                "status": rec.get("decision_status"),
                "approval_id": rec.get("approval_id"),
            }
        res = await engine.resume_hitl(thread_id=rec["thread_id"], decision=decision)
        return True, res

    if decision.action == "approve" and (
        (rec.get("card") or {}).get("card_type") == "deposit_followup"
    ) and ledger.get_runtime_kv("system_paused") == "true":
        return False, {
            "error": "system_paused",
            "status": "paused",
            "approval_id": rec.get("approval_id"),
            "detail": "System is paused via /pause; resume before dispatching deposit reminders.",
        }

    claimed, current_rec = ledger.try_claim_hitl_decision(
        rec["run_id"],
        {"action": f"claiming:{decision.action}", "decided_by": decision.decided_by},
    )
    if not claimed:
        status_now = (current_rec or rec).get("decision_status", "decided")
        return False, {
            "error": "already_decided",
            "status": status_now,
            "approval_id": (current_rec or rec).get("approval_id"),
            "thread_id": (current_rec or rec).get("thread_id"),
        }

    try:
        card_dict = rec.get("card") or {}
        if card_dict.get("card_type") == "deposit_followup":
            return await _execute_deposit_followup_decision(engine, rec, decision)
        res = await engine.resume_hitl(thread_id=rec["thread_id"], decision=decision)
        return True, res
    except Exception as exc:  # noqa: BLE001
        logger.exception("HITL resume failed for %s: %s", rec["run_id"], redact_secrets(str(exc)))
        # Roll the CAS back only when no external effect was committed, otherwise the
        # card stays claimed and requires explicit owner reconciliation.
        committed = any(
            e.get("status") == "committed"
            for e in ledger.list_effects(approval_id=rec.get("approval_id"))
        )
        if not committed:
            ledger.release_hitl_claim(rec["run_id"])
        raise


async def _execute_deposit_followup_decision(
    engine: MicroCraftWorkflowEngine,
    rec: dict[str, Any],
    decision: OwnerDecision,
) -> tuple[bool, dict[str, Any]]:
    """Execute or reject a proactive deposit follow-up HITL card via guarded effects."""
    ledger = engine.nodes.ledger
    gateway = engine.nodes.gateway
    card = OwnerApprovalCard.model_validate(rec["card"])

    if decision.action == "approve" and ledger.get_runtime_kv("system_paused") == "true":
        return False, {
            "error": "system_paused",
            "status": "paused",
            "approval_id": card.approval_id,
            "detail": "System is paused via /pause; resume before dispatching deposit reminders.",
        }

    dispatched: list[dict[str, Any]] = []
    if decision.action == "approve":
        eff_state = ledger.claim_effect(
            run_id=card.run_id,
            approval_id=card.approval_id,
            effect_key="send_deposit_followup_reminder",
            compensating_action="owner_manual_followup",
        )
        if eff_state != "already_committed":
            reminder_text = (
                f"مرحباً {card.customer_name}، تذكير لطيف بخصوص العربون للطلب/المرجع "
                f"({card.existing_order_id or card.approval_id}) لتثبيت موعد التحضير بالفرن."
            )
            privacy = PseudonymService(ledger, engine.settings)
            cust_chat = privacy.lookup_chat_id_by_ref("telegram", card.customer_phone)
            if card.channel == "telegram" and cust_chat:
                d_res = await gateway.send_telegram_text(
                    SendTelegramTextRequest(
                        chat_id=cust_chat,
                        text=html.escape(reminder_text),
                        thread_id=card.thread_id,
                    )
                )
            else:
                d_res = await gateway.send_text_message(
                    SendWhatsAppTextRequest(
                        to_phone=card.customer_phone or engine.settings.owner_whatsapp_number,
                        body=reminder_text,
                        thread_id=card.thread_id,
                    )
                )
            dispatched.append(d_res)
            ledger.mark_effect_committed(
                approval_id=card.approval_id,
                effect_key="send_deposit_followup_reminder",
                external_id=str(d_res.get("message_id", card.approval_id)),
                payload=d_res,
            )
        reply = f"✅ تم إرسال تذكير العربون للطلب {card.existing_order_id or card.approval_id}."
        final_label = "معتمد وتم إرسال التذكير ✅"
    else:
        reply = f"❌ تم رفض/إلغاء متابعة العربون ({card.approval_id}). لم يتم مراسلة العميل."
        final_label = "مرفوض ❌"

    if rec.get("delivery_message_id") and rec.get("owner_target"):
        await gateway.finalize_telegram_approval_card(
            FinalizeTelegramCardRequest(
                chat_id=str(rec["owner_target"]),
                message_id=str(rec["delivery_message_id"]),
                updated_html=render_finalized_card_html(card, final_label, decision.decided_by),
                thread_id=card.thread_id,
            )
        )

    ledger.append(
        thread_id=card.thread_id,
        run_id=card.run_id,
        event_type="proactive_followup_decision",
        actor=decision.decided_by,
        payload={"approval_id": card.approval_id, "action": decision.action},
    )
    return True, {
        "thread_id": card.thread_id,
        "run_id": card.run_id,
        "status": "completed",
        "interrupted": False,
        "execution_path": "PROACTIVE_FOLLOWUP_RESUMED",
        "owner_decision": decision.model_dump(),
        "customer_reply": reply,
        "whatsapp_dispatches": dispatched,
    }


def _status_summary_ar(engine: MicroCraftWorkflowEngine, user_ref: str) -> str:
    last = engine.nodes.gateway._sheets_backend.read_customer_last_order(user_ref)
    if not last:
        return "لا توجد طلبيات مسجلة لك حالياً. يمكنك إرسال طلب جديد نصاً أو برسالة صوتية."
    pricing = last.get("pricing") or {}
    return (
        f"📦 آخر طلب لك: {last.get('order_id')}\n"
        f"• الحالة: {last.get('status')}\n"
        f"• الإجمالي: {float(pricing.get('total_jod', 0.0)):.2f} د.أ\n"
        f"• الموعد: {last.get('scheduled_slot_start') or 'غير محدد'}"
    )


async def handle_inbound(
    message: InboundMessage,
    engine: MicroCraftWorkflowEngine,
    *,
    registry: Any = None,
) -> dict[str, Any]:
    """Unified inbound message entrypoint across Telegram, WhatsApp, Console, and CLI."""
    settings = engine.settings
    ledger = engine.nodes.ledger
    privacy = PseudonymService(ledger, settings)
    thread_id = message.thread_id or f"{message.channel}:{message.user_ref}"
    run_id = f"run-{uuid.uuid4().hex[:12]}"

    max_chars = settings.telegram_max_text_chars
    clean_text = (message.text or "").strip()
    if len(clean_text) > max_chars:
        clean_text = clean_text[:max_chars]

    # Handle commands consistently
    if message.kind == "command" or clean_text.startswith("/"):
        parts = clean_text.split(maxsplit=1)
        cmd = parts[0].lower().split("@")[0] if parts else ""
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/start":
            reply = (
                f"أهلاً بك في {settings.bakery_name_ar}! 🧁\n"
                "يمكنك إرسال طلبك أو استفسارك برسالة نصية أو صوتية باللهجة الأردنية.\n"
                "مثال: «بدي صينية كنافة لبكرا العصر توصيل عبدون» أو «قديش كيلو المعمول؟».\n\n"
                "⚠️ تنبيه خصوصية: هذه النسخة مخصصة للتجربة ببيانات اصطناعية فقط — يُرجى عدم إرسال معلومات شخصية حقيقية."
            )
            return {
                "thread_id": thread_id,
                "run_id": run_id,
                "status": "completed",
                "interrupted": False,
                "execution_path": "COMMAND_START",
                "customer_reply": reply,
            }

        if cmd == "/help":
            reply = (
                "الأوامر المتاحة:\n"
                "• /start — الترحيب ونبذة البوت\n"
                "• /status — متابعة حالة آخر طلب\n"
                "• /reset — مسح المسودة الحالية\n"
                "• /forget — حذف هويتك وبياناتك المخزنة\n"
                "• /cancel — طلب إلغاء (يُحوّل لموافقة المالك)\n"
                "أو أرسل طلبك مباشرة نصاً أو بصوت."
            )
            return {
                "thread_id": thread_id,
                "run_id": run_id,
                "status": "completed",
                "interrupted": False,
                "execution_path": "COMMAND_HELP",
                "customer_reply": reply,
            }

        if cmd == "/status":
            reply = _status_summary_ar(engine, message.user_ref)
            return {
                "thread_id": thread_id,
                "run_id": run_id,
                "status": "completed",
                "interrupted": False,
                "execution_path": "COMMAND_STATUS",
                "customer_reply": reply,
            }

        if cmd == "/reset":
            await engine.clear_thread_draft(thread_id)
            return {
                "thread_id": thread_id,
                "run_id": run_id,
                "status": "completed",
                "interrupted": False,
                "execution_path": "COMMAND_RESET",
                "customer_reply": "تم مسح المسودة الحالية بنجاح. يمكنك بدء طلب جديد الآن.",
            }

        if cmd == "/forget":
            wiped_tid = privacy.forget_user(message.channel, message.chat_id)
            target_tid = wiped_tid or thread_id
            await engine.purge_thread_checkpoints(target_tid)
            engine.nodes.ledger.expire_thread_pending_cards(target_tid, reason="forgotten")
            return {
                "thread_id": target_tid,
                "run_id": run_id,
                "status": "completed",
                "interrupted": False,
                "execution_path": "COMMAND_FORGET",
                "customer_reply": "تم حذف هويتك ومسوداتك وذاكرتك المخزنة بنجاح مع إبقاء سجل التدقيق مجهول الهوية.",
            }

        if cmd == "/become_owner":
            if not settings.demo_mode:
                return {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "status": "completed",
                    "interrupted": False,
                    "execution_path": "COMMAND_DENIED",
                    "customer_reply": "هذا الأمر غير متاح حالياً (DEMO_MODE غير مفعل).",
                }
            if privacy.elevate_demo_owner(message.channel, message.chat_id, arg):
                return {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "status": "completed",
                    "interrupted": False,
                    "execution_path": "COMMAND_DEMO_OWNER",
                    "customer_reply": "تم تفعيل صلاحية المالك التجريبية لهذا الحساب بنجاح. ستصلك بطاقات الاعتماد هنا.",
                }
            return {
                "thread_id": thread_id,
                "run_id": run_id,
                "status": "completed",
                "interrupted": False,
                "execution_path": "COMMAND_DENIED",
                "customer_reply": "رمز المالك التجريبي غير صحيح.",
            }

        if cmd == "/cancel":
            cancel_text = arg or "أرغب بإلغاء الطلب الحالي واسترجاع العربون"
            return await engine.process_message(
                thread_id=thread_id,
                customer_phone=message.user_ref,
                customer_name=message.display_name,
                text=cancel_text,
                channel=message.channel,
                message_kind="text",
                run_id=run_id,
                chat_id=message.chat_id,
                is_owner=message.is_owner,
            )

        # Owner-only commands
        if cmd in {
            "/pending",
            "/today",
            "/procurement",
            "/pause",
            "/resume",
            "/digest_now",
            "/followups_now",
        }:
            is_owner = message.is_owner or privacy.is_verified_owner(
                message.channel, message.chat_id
            )
            if not is_owner:
                ledger.append(
                    thread_id=thread_id,
                    run_id=run_id,
                    event_type="unauthorized_owner_command",
                    actor=f"{message.channel}:{message.user_ref}",
                    payload={"command": cmd},
                )
                return {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "status": "completed",
                    "interrupted": False,
                    "execution_path": "COMMAND_UNAUTHORIZED",
                    "customer_reply": "عذراً، هذا الأمر مخصص لحساب المالك المعتمد فقط.",
                }

            if cmd == "/pending":
                pending = ledger.list_pending_approvals()
                if not pending:
                    reply = "لا توجد بطاقات موافقة معلقة حالياً."
                else:
                    lines = [
                        f"• {p['approval_id']} ({p['card'].get('card_type')}) — {p['dispatched_at'][:16]}"
                        for p in pending[:10]
                    ]
                    reply = f"البطاقات المعلقة ({len(pending)}):\n" + "\n".join(lines)
                return {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "status": "completed",
                    "interrupted": False,
                    "execution_path": "OWNER_CMD_PENDING",
                    "customer_reply": reply,
                }

            if cmd == "/today":
                orders = await engine.nodes.gateway.list_orders(status="confirmed")
                bookings = await engine.nodes.gateway.list_oven_bookings()
                reply = (
                    f"📊 ملخص اليوم:\n"
                    f"• طلبيات مؤكدة: {len(orders)}\n"
                    f"• حجوزات الفرن النشطة: {len(bookings)}"
                )
                return {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "status": "completed",
                    "interrupted": False,
                    "execution_path": "OWNER_CMD_TODAY",
                    "customer_reply": reply,
                }

            if cmd == "/pause":
                ledger.set_runtime_kv("system_paused", "true")
                ledger.append(
                    thread_id=thread_id,
                    run_id=run_id,
                    event_type="kill_switch_paused",
                    actor="owner",
                    payload={"paused": True},
                )
                return {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "status": "completed",
                    "interrupted": False,
                    "execution_path": "OWNER_CMD_PAUSE",
                    "customer_reply": "⏸️ تم إيقاف تنفيذ الكتابات والوظائف المجدولة مؤقتاً (/pause). الاستفسارات القرائية مستمرة.",
                }

            if cmd == "/resume":
                ledger.set_runtime_kv("system_paused", "false")
                ledger.append(
                    thread_id=thread_id,
                    run_id=run_id,
                    event_type="kill_switch_resumed",
                    actor="owner",
                    payload={"paused": False},
                )
                return {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "status": "completed",
                    "interrupted": False,
                    "execution_path": "OWNER_CMD_RESUME",
                    "customer_reply": "▶️ تم استئناف تنفيذ الكتابات والوظائف المجدولة (/resume).",
                }

            if cmd == "/procurement":
                return await engine.process_message(
                    thread_id=thread_id,
                    customer_phone=message.user_ref,
                    customer_name=message.display_name,
                    text="جهّزلي طلبيات اليوم وقائمة المشتريات",
                    channel=message.channel,
                    message_kind="text",
                    run_id=run_id,
                    chat_id=message.chat_id,
                    is_owner=True,
                )

            if cmd in {"/digest_now", "/followups_now"}:
                if registry and getattr(registry, "scheduler_trigger", None):
                    res = await registry.scheduler_trigger(cmd)
                    return res
                orders = await engine.nodes.gateway.list_orders(status="confirmed")
                pending_cards = ledger.list_pending_approvals()
                return {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "status": "completed",
                    "interrupted": False,
                    "execution_path": "OWNER_CMD_SCHEDULER_PREVIEW",
                    "customer_reply": (
                        f"ملخص فوري ({cmd}): {len(orders)} طلبيات مؤكدة، "
                        f"{len(pending_cards)} بطاقة معلقة."
                    ),
                }

    if message.kind == "text" and not clean_text:
        return {
            "thread_id": thread_id,
            "run_id": run_id,
            "status": "completed",
            "interrupted": False,
            "execution_path": "EMPTY_INPUT",
            "customer_reply": "رسالتك فارغة. يمكنك كتابة طلبك أو إرسال رسالة صوتية وسأساعدك فوراً.",
        }

    try:
        return await engine.process_message(
            thread_id=thread_id,
            customer_phone=message.user_ref,
            customer_name=message.display_name,
            text=clean_text,
            channel=message.channel,
            message_kind="audio" if message.kind == "audio" else "text",
            audio_filename=message.audio_filename,
            audio_bytes_b64=message.audio_bytes_b64,
            transcript_hint=message.transcript_hint,
            stt_provider_override=message.stt_provider_override,
            run_id=run_id,
            chat_id=message.chat_id,
            is_owner=message.is_owner,
        )
    except Exception as exc:  # noqa: BLE001
        safe_err = redact_secrets(str(exc))[:240]
        logger.exception("Inbound pipeline recovery [thread=%s]: %s", thread_id, safe_err)
        ledger.append(
            thread_id=thread_id,
            run_id=run_id,
            event_type="inbound_error_recovery",
            actor="handle_inbound_boundary",
            payload={"error_type": type(exc).__name__, "detail": safe_err},
        )
        from src.system2.responder import detect_reply_language

        lang = detect_reply_language(clean_text)
        recovery_reply = (
            "I hit a brief hiccup processing that message — could you please repeat what you'd like to order or ask?"
            if lang == "en"
            else "صار عطل بسيط أثناء معالجة رسالتك، ممكن تعيد توضيح طلبك أو استفسارك وبساعدك فوراً؟"
        )
        return {
            "thread_id": thread_id,
            "run_id": run_id,
            "status": "completed",
            "interrupted": False,
            "execution_path": "ERROR_RECOVERY",
            "clarification_needed": True,
            "customer_reply": recovery_reply,
            "trace_events": [
                {
                    "step": "error_recovery",
                    "error_type": type(exc).__name__,
                    "detail": safe_err,
                }
            ],
        }
