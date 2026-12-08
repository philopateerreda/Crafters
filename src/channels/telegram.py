"""Primary Telegram Bot API channel adapter, polling runner, HITL handler, and reminder sweep."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import html
import logging
import os
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from contracts.mcp_contracts import (
    AnswerTelegramCallbackRequest,
    FinalizeTelegramCardRequest,
    SendTelegramTextRequest,
)
from contracts.schemas import InboundMessage, OwnerApprovalCard, OwnerDecision
from src.channels.base import handle_inbound, resume_hitl_decision
from src.channels.cards import parse_telegram_edit_reply, render_finalized_card_html
from src.channels.privacy import PseudonymService
from src.config import Settings
from src.mcp_servers.telegram_server import (
    TelegramBackend,
    TelegramConflictError,
)
from src.observability.tracing import redact_secrets

if TYPE_CHECKING:
    from src.graph.workflow import MicroCraftWorkflowEngine

logger = logging.getLogger(__name__)


class TelegramAdapter:
    """Primary channel adapter translating Telegram Updates into normalized InboundMessages."""

    channel_name = "telegram"

    def __init__(
        self,
        engine: MicroCraftWorkflowEngine,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | httpx.BaseTransport | None = None,
    ) -> None:
        self.engine = engine
        self.settings = settings
        self.backend = TelegramBackend(settings, transport=transport)
        self.privacy = PseudonymService(engine.nodes.ledger, settings)
        self._chat_locks: dict[str, asyncio.Lock] = {}

    def _get_chat_lock(self, chat_id: str) -> asyncio.Lock:
        lock = self._chat_locks.get(chat_id)
        if lock is None:
            if len(self._chat_locks) > 128:
                for key in [
                    k
                    for k, candidate in self._chat_locks.items()
                    if not candidate.locked() and not getattr(candidate, "_waiters", None)
                ][:64]:
                    self._chat_locks.pop(key, None)
            lock = asyncio.Lock()
            self._chat_locks[chat_id] = lock
        return lock

    async def send_text(
        self,
        chat_id: str,
        text: str,
        *,
        thread_id: str,
        reply_to_message_id: int | None = None,
        force_reply: bool = False,
    ) -> dict[str, Any]:
        """Send HTML-escaped message via Telegram FastMCP tool."""
        return await self.engine.nodes.gateway.send_telegram_text(
            SendTelegramTextRequest(
                chat_id=chat_id,
                text=html.escape(text),
                thread_id=thread_id,
                reply_to_message_id=reply_to_message_id,
                force_reply=force_reply,
                parse_mode="HTML",
            )
        )

    async def process_update(
        self, update: dict[str, Any], *, registry: Any = None
    ) -> dict[str, Any]:
        """Handle a single Telegram Update with dedup, per-chat lock, and exception safety."""
        update_id_raw = update.get("update_id")
        chat_id = self._extract_chat_id(update)
        if not chat_id:
            return {"status": "ignored", "reason": "no_chat_id"}

        chat_hash = self.privacy._lookup_key("telegram", chat_id)
        if update_id_raw is not None:
            uid = int(update_id_raw)
            if not self.engine.nodes.ledger.claim_telegram_update(uid, chat_hash):
                logger.info("Skipping duplicate Telegram update_id=%s", uid)
                return {"status": "duplicate", "update_id": uid}
        else:
            uid = -1

        lock = self._get_chat_lock(chat_id)
        async with lock:
            try:
                result = await self._process_update_locked(update, chat_id, registry=registry)
                if uid >= 0:
                    self.engine.nodes.ledger.complete_telegram_update(uid, "done")
                return result
            except Exception as exc:  # noqa: BLE001
                trace_id = uuid.uuid4().hex[:8]
                logger.exception(
                    "Telegram update error [trace=%s]: %s",
                    trace_id,
                    redact_secrets(str(exc)),
                )
                if uid >= 0:
                    self.engine.nodes.ledger.complete_telegram_update(uid, "error")
                _, thread_id = self.privacy.resolve_identity("telegram", chat_id)
                with contextlib.suppress(Exception):
                    await self.send_text(
                        chat_id,
                        f"عذراً، حدث خطأ غير متوقع أثناء معالجة رسالتك. رمز المتابعة: {trace_id}",
                        thread_id=thread_id,
                    )
                return {"status": "error", "trace_id": trace_id}

    @staticmethod
    def _extract_chat_id(update: dict[str, Any]) -> str:
        msg = update.get("message") or update.get("edited_message")
        if isinstance(msg, dict) and isinstance(msg.get("chat"), dict):
            return str(msg["chat"].get("id", ""))
        cb = update.get("callback_query")
        if isinstance(cb, dict):
            cb_msg = cb.get("message") or {}
            if isinstance(cb_msg.get("chat"), dict):
                return str(cb_msg["chat"].get("id", ""))
            if isinstance(cb.get("from"), dict):
                return str(cb["from"].get("id", ""))
        return ""

    async def _process_update_locked(
        self, update: dict[str, Any], chat_id: str, *, registry: Any = None
    ) -> dict[str, Any]:
        # 1. Handle edited_message politely
        if "edited_message" in update:
            _, thread_id = self.privacy.resolve_identity("telegram", chat_id)
            chat_type = (update["edited_message"].get("chat") or {}).get("type", "private")
            if chat_type == "private":
                await self.send_text(
                    chat_id,
                    "تم استلام تعديل الرسالة وتجاهله حفاظاً على دقة الحسابات. إذا رغبت بتعديل الطلب، أرسل رسالة جديدة أو /reset.",
                    thread_id=thread_id,
                )
            return {"status": "edited_ignored", "thread_id": thread_id}

        # 2. Handle inline callback_query (`hitl:{approval_id}:{a|e|r}`)
        if "callback_query" in update:
            return await self._handle_callback_query(update["callback_query"])

        msg = update.get("message")
        if not isinstance(msg, dict):
            return {"status": "ignored", "reason": "unsupported_update_shape"}

        chat = msg.get("chat") or {}
        chat_type = str(chat.get("type", "private"))
        user_ref, thread_id = self.privacy.resolve_identity("telegram", chat_id)

        # 3. Private chats only
        if chat_type != "private":
            if self.privacy.mark_group_notified_if_needed("telegram", chat_id):
                await self.send_text(
                    chat_id,
                    "عذراً، يعمل البوت في المحادثة الخاصة فقط لحماية خصوصية الطلبات.",
                    thread_id=thread_id,
                )
            return {"status": "group_rejected", "thread_id": thread_id}

        # 4. Per-chat rate limit (20 msgs/min)
        if not self.privacy.check_rate_limit("telegram", chat_id):
            await self.send_text(
                chat_id,
                "تم تجاوز الحد المسموح للرسائل خلال الدقيقة. يُرجى الانتظار لحظات ثم المحاولة.",
                thread_id=thread_id,
            )
            return {"status": "rate_limited", "thread_id": thread_id}

        from_user = msg.get("from") or {}
        raw_sender_id = str(from_user.get("id") or chat_id)
        is_owner = self.privacy.is_verified_owner("telegram", raw_sender_id)
        msg_id = str(msg.get("message_id") or "")
        reply_to = str((msg.get("reply_to_message") or {}).get("message_id") or "") or None
        ts = datetime.now(UTC).isoformat()

        # 5. Check pending Owner ForceReply edit flow
        text = str(msg.get("text") or "").strip()
        if is_owner and text and not text.startswith("/"):
            pending_edit_approval = self.engine.nodes.ledger.get_runtime_kv(
                f"tg_pending_edit:{raw_sender_id}"
            )
            if pending_edit_approval:
                self.engine.nodes.ledger.delete_runtime_kv(f"tg_pending_edit:{raw_sender_id}")
                return await self._apply_owner_edit_reply(
                    chat_id=chat_id,
                    approval_id=pending_edit_approval,
                    edit_text=text,
                    actor=f"owner_telegram:{user_ref}",
                )

        # 6. Voice / audio messages
        voice_or_audio = msg.get("voice") or msg.get("audio")
        if isinstance(voice_or_audio, dict):
            await self.backend.send_chat_action(chat_id, "typing")
            return await self._handle_voice_or_audio(
                msg=msg,
                media=voice_or_audio,
                chat_id=chat_id,
                user_ref=user_ref,
                thread_id=thread_id,
                is_owner=is_owner,
                registry=registry,
            )

        # 7. Unsupported media types (photo, sticker, video, location, contact, document, etc.)
        unsupported_keys = (
            "photo",
            "sticker",
            "video",
            "video_note",
            "location",
            "contact",
            "document",
            "animation",
            "poll",
        )
        if any(k in msg for k in unsupported_keys):
            await self.send_text(
                chat_id,
                "أهلاً بك! أدعم حالياً الرسائل النصية والرسائل الصوتية فقط لإتمام طلبك أو الإجابة على استفساراتك.",
                thread_id=thread_id,
            )
            return {"status": "unsupported_media", "thread_id": thread_id}

        # 8. Plain text / command
        await self.backend.send_chat_action(chat_id, "typing")
        kind = "command" if text.startswith("/") else "text"
        inbound = InboundMessage(
            channel="telegram",
            user_ref=user_ref,
            chat_id=chat_id,
            message_id=msg_id,
            kind=kind,  # type: ignore[arg-type]
            text=text,
            timestamp=ts,
            reply_to=reply_to,
            display_name="عميل تيليجرام",  # Untrusted Telegram profile names are never injected into prompts
            is_private=True,
            is_owner=is_owner,
            thread_id=thread_id,
        )
        res = await handle_inbound(inbound, self.engine, registry=registry)
        reply_text = str(res.get("customer_reply") or "").strip()
        if reply_text:
            await self.send_text(chat_id, reply_text, thread_id=thread_id)
        return res

    async def _handle_voice_or_audio(
        self,
        *,
        msg: dict[str, Any],
        media: dict[str, Any],
        chat_id: str,
        user_ref: str,
        thread_id: str,
        is_owner: bool,
        registry: Any,
    ) -> dict[str, Any]:
        duration = int(media.get("duration") or 0)
        file_size = int(media.get("file_size") or 0)
        if duration > self.settings.telegram_max_audio_duration_sec:
            await self.send_text(
                chat_id,
                f"مدة التسجيل الصوتي ({duration} ثانية) تتجاوز الحد المسموح ({self.settings.telegram_max_audio_duration_sec} ثانية). يُرجى إرسال رسالة أقصر أو كتابتها نصاً.",
                thread_id=thread_id,
            )
            return {"status": "audio_too_long", "thread_id": thread_id}
        if file_size > self.settings.telegram_max_audio_bytes:
            await self.send_text(
                chat_id,
                "حجم الملف الصوتي يتجاوز الحد المسموح. يُرجى إرسال تسجيل أقصر.",
                thread_id=thread_id,
            )
            return {"status": "audio_too_large", "thread_id": thread_id}

        file_id = str(media.get("file_id") or "")
        inline_b64 = media.get("bytes_b64")
        tmp_path: Path | None = None
        try:
            if inline_b64:
                audio_bytes = base64.b64decode(inline_b64)
                filename = str(media.get("file_name") or "telegram_voice.ogg")
            else:
                audio_bytes, filename = await self.backend.get_file_and_download(
                    file_id, max_bytes=self.settings.telegram_max_audio_bytes
                )
            suffix = Path(filename).suffix or ".ogg"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                tf.write(audio_bytes)
                tmp_path = Path(tf.name)
            # File handle is closed; read clean bytes and delete temp voice immediately in finally
            raw_for_stt = tmp_path.read_bytes()
            audio_b64 = base64.b64encode(raw_for_stt).decode("ascii")
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        inbound = InboundMessage(
            channel="telegram",
            user_ref=user_ref,
            chat_id=chat_id,
            message_id=str(msg.get("message_id") or ""),
            kind="audio",
            media_ref=file_id or None,
            timestamp=datetime.now(UTC).isoformat(),
            display_name="عميل تيليجرام",
            audio_filename=filename,
            audio_bytes_b64=audio_b64,
            is_private=True,
            is_owner=is_owner,
            thread_id=thread_id,
        )
        res = await handle_inbound(inbound, self.engine, registry=registry)
        reply_text = str(res.get("customer_reply") or "").strip()
        if reply_text:
            await self.send_text(chat_id, reply_text, thread_id=thread_id)
        return res

    async def _handle_callback_query(self, cb: dict[str, Any]) -> dict[str, Any]:
        cb_id = str(cb.get("id") or "")
        data = str(cb.get("data") or "")
        from_user = cb.get("from") or {}
        raw_sender_id = str(from_user.get("id") or "")
        cb_msg = cb.get("message") or {}
        chat_id = str((cb_msg.get("chat") or {}).get("id") or raw_sender_id)
        gateway = self.engine.nodes.gateway
        ledger = self.engine.nodes.ledger

        async def _ack(text: str, *, show_alert: bool = False) -> None:
            if cb_id:
                await gateway.answer_telegram_callback(
                    AnswerTelegramCallbackRequest(
                        callback_query_id=cb_id, text=text, show_alert=show_alert
                    )
                )

        # Strict owner-only enforcement
        if not self.privacy.is_verified_owner("telegram", raw_sender_id):
            ledger.append(
                thread_id="telegram:security",
                run_id="security-cb",
                event_type="unauthorized_telegram_callback",
                actor="non_owner_telegram",
                payload={"callback_data": data[:64]},
            )
            await _ack("غير مصرح لك بهذا الإجراء — للمالك فقط.", show_alert=True)
            return {"status": "unauthorized_callback"}

        parts = data.split(":")
        if len(parts) != 3 or parts[0] != "hitl" or parts[2] not in {"a", "e", "r"}:
            await _ack("بيانات الزر غير صالحة.")
            return {"status": "invalid_callback"}

        approval_id, op = parts[1], parts[2]
        rec = ledger.get_dispatch_by_approval_id(approval_id)
        if rec is None:
            await _ack("البطاقة غير موجودة.", show_alert=True)
            return {"status": "card_not_found"}

        if rec.get("decision_status") != "pending":
            await _ack(f"تمت معالجة البطاقة مسبقاً ({rec.get('decision_status')}).")
            return {"status": "already_decided", "approval_id": approval_id}

        owner_ref, _ = self.privacy.resolve_identity("telegram", raw_sender_id)
        if op == "e":
            ledger.set_runtime_kv(f"tg_pending_edit:{raw_sender_id}", approval_id)
            await _ack("أرسل التعديل المطلوب في الرد التالي.")
            await self.send_text(
                chat_id,
                f"✏️ لتعديل البطاقة {approval_id}، أرسل التعديل المطلوب في رسالة رد "
                "(مثلاً: الكمية 2 أو السعر 30 العربون 9 استلام):",
                thread_id=rec["thread_id"],
                force_reply=True,
            )
            return {"status": "awaiting_edit_reply", "approval_id": approval_id}

        action = "approve" if op == "a" else "reject"
        await _ack("جاري التنفيذ..." if op == "a" else "تم تسجيل الرفض...")
        claimed, outcome = await resume_hitl_decision(
            self.engine,
            approval_id,
            OwnerDecision(
                action=action,  # type: ignore[arg-type]
                owner_reason="رفض من المالك عبر تيليجرام" if op == "r" else None,
                decided_by=f"owner_telegram:{owner_ref}",
            ),
            is_approval_id=True,
        )
        if not claimed:
            await self.send_text(
                chat_id,
                f"تمت معالجة البطاقة ({approval_id}) مسبقاً: {outcome.get('status')}.",
                thread_id=rec["thread_id"],
            )
            return {"status": "already_decided", "approval_id": approval_id}
        return outcome

    async def _apply_owner_edit_reply(
        self, *, chat_id: str, approval_id: str, edit_text: str, actor: str
    ) -> dict[str, Any]:
        rec = self.engine.nodes.ledger.get_dispatch_by_approval_id(approval_id)
        if rec is None or rec.get("decision_status") != "pending":
            await self.send_text(
                chat_id,
                f"البطاقة {approval_id} لم تعد معلقة للتعديل.",
                thread_id=rec["thread_id"] if rec else "telegram:owner",
            )
            return {"status": "not_pending"}

        card = OwnerApprovalCard.model_validate(rec["card"])
        decision = parse_telegram_edit_reply(edit_text, card).model_copy(
            update={"recompute_only": True, "decided_by": actor}
        )
        claimed, outcome = await resume_hitl_decision(
            self.engine, approval_id, decision, is_approval_id=True
        )
        if not claimed:
            await self.send_text(
                chat_id,
                f"تعذر تطبيق التعديل على {approval_id}.",
                thread_id=card.thread_id,
            )
        return outcome


async def run_approval_reminder_sweep(
    engine: MicroCraftWorkflowEngine, settings: Settings
) -> dict[str, int]:
    """Send non-auto-approving owner reminders & handle 24h expired HITL cards."""
    ledger = engine.nodes.ledger
    due_remind, due_expire = ledger.list_due_approval_reminders(settings.approval_reminder_min)
    reminded = 0
    expired = 0
    privacy = PseudonymService(ledger, settings)
    owner_chat_id = privacy.resolve_owner_telegram_chat_id()

    for rec in due_remind:
        if rec.get("channel") == "telegram" and owner_chat_id:
            await engine.nodes.gateway.send_telegram_text(
                SendTelegramTextRequest(
                    chat_id=owner_chat_id,
                    text=html.escape(
                        f"⏰ تذكير: البطاقة {rec['approval_id']} ما زالت بانتظار قرارك منذ أكثر من {settings.approval_reminder_min} دقيقة."
                    ),
                    thread_id=rec["thread_id"],
                )
            )
        ledger.mark_reminder_sent(rec["approval_id"])
        reminded += 1

    for rec in due_expire:
        if ledger.mark_approval_expired(rec["approval_id"]):
            expired += 1
            card = OwnerApprovalCard.model_validate(rec["card"])
            if rec.get("channel") == "telegram":
                if rec.get("delivery_message_id") and rec.get("owner_target"):
                    await engine.nodes.gateway.finalize_telegram_approval_card(
                        FinalizeTelegramCardRequest(
                            chat_id=str(rec["owner_target"]),
                            message_id=str(rec["delivery_message_id"]),
                            updated_html=render_finalized_card_html(
                                card, "منتهية الصلاحية (24 ساعة)", "system"
                            ),
                            thread_id=card.thread_id,
                        )
                    )
                cust_chat = privacy.lookup_chat_id_by_ref("telegram", card.customer_phone)
                if cust_chat:
                    await engine.nodes.gateway.send_telegram_text(
                        SendTelegramTextRequest(
                            chat_id=cust_chat,
                            text="نعتذر عن التأخير، سيتابع فريق المخبز طلبك معك مباشرة قريباً.",
                            thread_id=card.thread_id,
                        )
                    )

    return {"reminded": reminded, "expired": expired}


class TelegramPoller:
    """Lifecycle-managed Telegram long-polling loop with reload guard and 409 backoff."""

    def __init__(
        self,
        adapter: TelegramAdapter,
        settings: Settings,
        *,
        registry: Any = None,
    ) -> None:
        self.adapter = adapter
        self.settings = settings
        self.registry = registry
        self.instance_id = f"poller-{uuid.uuid4().hex[:10]}"
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._offset: int | None = None

    async def start(self) -> bool:
        """Start polling if configured, using SQLite lease to prevent duplicate pollers."""
        if not (self.settings.telegram_bot_token or "").strip():
            return False
        if self.settings.telegram_mode.lower() != "polling":
            return False
        ledger = self.adapter.engine.nodes.ledger
        if not ledger.acquire_poller_lease("telegram_polling", self.instance_id, os.getpid()):
            logger.warning("Another Telegram poller instance holds active lease; skipping duplicate start.")
            return False

        # Telegram requires deleteWebhook before getUpdates
        try:
            await self.adapter.backend.delete_webhook(drop_pending_updates=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("deleteWebhook on polling start failed: %s", redact_secrets(str(exc)))

        self._stop_event.clear()
        self._task = asyncio.create_task(self._poll_loop(), name="telegram-poller")
        return True

    async def poll_once(self) -> int:
        """Fetch and process one batch of updates (useful in unit tests and single-tick runs)."""
        updates = await self.adapter.backend.get_updates(
            offset=self._offset,
            timeout=25,
            allowed_updates=["message", "edited_message", "callback_query"],
        )
        processed = 0
        for upd in updates:
            uid = int(upd.get("update_id", 0))
            if self._offset is None or uid >= self._offset:
                self._offset = uid + 1
            await self.adapter.process_update(upd, registry=self.registry)
            processed += 1
        return processed

    async def _poll_loop(self) -> None:
        ledger = self.adapter.engine.nodes.ledger
        backoff = 1.0
        try:
            while not self._stop_event.is_set():
                ledger.acquire_poller_lease("telegram_polling", self.instance_id, os.getpid())
                try:
                    await self.poll_once()
                    await run_approval_reminder_sweep(self.adapter.engine, self.settings)
                    backoff = 1.0
                except TelegramConflictError as exc:
                    logger.error(
                        "Telegram 409 Conflict (%s). Backing off %.1fs without crashing.",
                        exc,
                        backoff,
                    )
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2.0, 30.0)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Telegram poll iteration error (%s); retrying in %.1fs",
                        redact_secrets(str(exc)),
                        backoff,
                    )
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2.0, 15.0)
        finally:
            ledger.release_poller_lease("telegram_polling", self.instance_id)

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self.adapter.engine.nodes.ledger.release_poller_lease(
            "telegram_polling", self.instance_id
        )
