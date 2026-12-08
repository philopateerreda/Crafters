"""FastMCP Server 5: Telegram Bot API (thin async httpx client) + local mirror."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import html
import json
import logging
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from fastmcp import FastMCP

from contracts.mcp_contracts import (
    AnswerTelegramCallbackRequest,
    FinalizeTelegramCardRequest,
    SendTelegramCardRequest,
    SendTelegramDocumentRequest,
    SendTelegramMessageResponse,
    SendTelegramTextRequest,
)
from src.config import Settings, get_active_settings
from src.observability.tracing import redact_secrets
from src.sqlite_utils import connect_sqlite, ensure_wal_mode

logger = logging.getLogger(__name__)

_CUSTOM_TRANSPORT: httpx.AsyncBaseTransport | httpx.BaseTransport | None = None


def set_telegram_transport(
    transport: httpx.AsyncBaseTransport | httpx.BaseTransport | None,
) -> None:
    """Override httpx transport for Telegram API calls (used by MockTransport tests)."""
    global _CUSTOM_TRANSPORT
    _CUSTOM_TRANSPORT = transport


def get_telegram_transport() -> httpx.AsyncBaseTransport | httpx.BaseTransport | None:
    """Return active test transport override if configured."""
    return _CUSTOM_TRANSPORT


class TelegramApiError(RuntimeError):
    """Telegram Bot API error with redacted message and HTTP status code."""

    def __init__(self, message: str, status_code: int = 0) -> None:
        super().__init__(redact_secrets(message))
        self.status_code = status_code


class TelegramConflictError(TelegramApiError):
    """Raised on 409 Conflict (another poller or webhook active)."""


def split_telegram_text(text: str, max_len: int = 4096) -> list[str]:
    """Split text into chunks of at most max_len characters without breaking lines mid-tag."""
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= max_len:
            chunks.append(remaining)
            break
        split_at = remaining.rfind("\n", 0, max_len)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, max_len)
        if split_at <= 0:
            split_at = max_len
        # Avoid splitting inside an HTML tag `<...>`
        last_lt = remaining.rfind("<", 0, split_at)
        last_gt = remaining.rfind(">", 0, split_at)
        if last_lt > last_gt and last_lt > 0:
            split_at = last_lt
        chunk = remaining[:split_at].rstrip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_at:].lstrip("\n")
    return chunks or [text[:max_len]]


def _chat_hash(chat_id: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{chat_id}".encode()).hexdigest()[:24]


class TelegramBackend:
    """Thin async Telegram Bot API client with SQLite mirror fallback."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | httpx.BaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.transport = transport if transport is not None else get_telegram_transport()
        self.db_path = settings.sqlite_db_file
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self.db_path)

    def _init_schema(self) -> None:
        with contextlib.closing(self._connect()) as conn:
            ensure_wal_mode(conn)
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS telegram_outbox (
                    message_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    chat_hash TEXT NOT NULL,
                    message_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    status TEXT NOT NULL,
                    dispatched_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_tg_outbox_thread
                    ON telegram_outbox(thread_id, dispatched_at);
                """
            )
            conn.commit()

    def _has_token(self) -> bool:
        return bool((self.settings.telegram_bot_token or "").strip())

    def _endpoint(self, method: str) -> str:
        base = self.settings.telegram_api_base_url.rstrip("/")
        token = self.settings.telegram_bot_token.strip()
        return f"{base}/bot{token}/{method}"

    def _file_url(self, file_path: str) -> str:
        base = self.settings.telegram_api_base_url.rstrip("/")
        token = self.settings.telegram_bot_token.strip()
        return f"{base}/file/bot{token}/{file_path.lstrip('/')}"

    def _client_kwargs(self, timeout_sec: float) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"timeout": timeout_sec}
        if self.transport is not None:
            kwargs["transport"] = self.transport
        return kwargs

    async def api_call(
        self,
        method: str,
        *,
        json_payload: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        timeout_sec: float = 15.0,
        max_retries: int = 2,
    ) -> Any:
        """Execute a Telegram Bot API request with 429 retry_after handling and token redaction."""
        if not self._has_token():
            raise TelegramApiError("TELEGRAM_BOT_TOKEN is not configured")

        url = self._endpoint(method)
        attempt = 0
        while True:
            try:
                async with httpx.AsyncClient(**self._client_kwargs(timeout_sec)) as client:
                    if files is not None:
                        resp = await client.post(url, data=data or {}, files=files)
                    elif json_payload is not None:
                        resp = await client.post(url, json=json_payload)
                    else:
                        resp = await client.post(url, json={})
            except httpx.HTTPError as exc:
                raise TelegramApiError(f"Telegram HTTP transport error on {method}: {exc}") from exc

            if resp.status_code == 429 and attempt < max_retries:
                retry_after = 1.0
                try:
                    body = resp.json()
                    retry_after = float(
                        body.get("parameters", {}).get("retry_after", 1.0)
                    )
                except Exception:  # noqa: BLE001
                    retry_after = 1.0
                wait_sec = max(0.05, min(retry_after, 10.0))
                logger.warning("Telegram 429 on %s; sleeping %.2fs", method, wait_sec)
                await asyncio.sleep(wait_sec)
                attempt += 1
                continue

            if resp.status_code == 409:
                raise TelegramConflictError(
                    f"Telegram 409 Conflict on {method}: another poller or webhook is active",
                    status_code=409,
                )

            try:
                payload = resp.json()
            except Exception as exc:  # noqa: BLE001
                raise TelegramApiError(
                    f"Telegram invalid JSON ({resp.status_code}) on {method}",
                    status_code=resp.status_code,
                ) from exc

            if resp.status_code >= 400 or not payload.get("ok"):
                desc = redact_secrets(str(payload.get("description", resp.text[:200])))
                raise TelegramApiError(
                    f"Telegram API error {resp.status_code} on {method}: {desc}",
                    status_code=resp.status_code,
                )
            return payload.get("result")

    async def get_me(self) -> dict[str, Any]:
        res = await self.api_call("getMe", timeout_sec=10.0)
        return dict(res or {})

    async def get_webhook_info(self) -> dict[str, Any]:
        res = await self.api_call("getWebhookInfo", timeout_sec=10.0)
        return dict(res or {})

    async def delete_webhook(self, drop_pending_updates: bool = False) -> bool:
        res = await self.api_call(
            "deleteWebhook",
            json_payload={"drop_pending_updates": drop_pending_updates},
            timeout_sec=10.0,
        )
        return bool(res)

    async def set_webhook(
        self,
        url: str,
        secret_token: str,
        allowed_updates: list[str] | None = None,
    ) -> bool:
        updates = allowed_updates or ["message", "edited_message", "callback_query"]
        res = await self.api_call(
            "setWebhook",
            json_payload={
                "url": url,
                "secret_token": secret_token,
                "allowed_updates": updates,
            },
            timeout_sec=10.0,
        )
        return bool(res)

    async def get_updates(
        self,
        offset: int | None = None,
        timeout: int = 25,
        allowed_updates: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "timeout": timeout,
            "allowed_updates": allowed_updates or ["message", "edited_message", "callback_query"],
        }
        if offset is not None:
            payload["offset"] = offset
        res = await self.api_call(
            "getUpdates",
            json_payload=payload,
            timeout_sec=float(timeout + 10),
            max_retries=1,
        )
        return list(res or [])

    async def send_chat_action(self, chat_id: str, action: str = "typing") -> bool:
        if not self._has_token():
            return False
        try:
            res = await self.api_call(
                "sendChatAction",
                json_payload={"chat_id": chat_id, "action": action},
                timeout_sec=5.0,
                max_retries=0,
            )
            return bool(res)
        except Exception as exc:  # noqa: BLE001
            logger.debug("sendChatAction failed (non-fatal): %s", redact_secrets(str(exc)))
            return False

    async def get_file_and_download(
        self, file_id: str, max_bytes: int
    ) -> tuple[bytes, str]:
        """Download Telegram media file by file_id without ever logging the token URL."""
        meta = await self.api_call(
            "getFile", json_payload={"file_id": file_id}, timeout_sec=10.0
        )
        if not isinstance(meta, dict) or not meta.get("file_path"):
            raise TelegramApiError("Telegram getFile did not return file_path")
        declared_size = int(meta.get("file_size") or 0)
        if declared_size > max_bytes:
            raise TelegramApiError(
                f"Audio file size {declared_size} exceeds limit {max_bytes}"
            )
        file_path = str(meta["file_path"])
        url = self._file_url(file_path)
        try:
            async with httpx.AsyncClient(**self._client_kwargs(20.0)) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                content = resp.content
        except httpx.HTTPError as exc:
            raise TelegramApiError(f"Telegram file download failed: {exc}") from exc
        if len(content) > max_bytes:
            raise TelegramApiError(
                f"Downloaded audio size {len(content)} exceeds limit {max_bytes}"
            )
        filename = Path(file_path).name or "voice.ogg"
        return content, filename

    def _record_outbox(
        self,
        *,
        message_id: str,
        thread_id: str,
        chat_id: str,
        message_type: str,
        payload: dict[str, Any],
        backend: str,
        status: str,
    ) -> str:
        now_iso = datetime.now(UTC).isoformat()
        c_hash = _chat_hash(chat_id, self.settings.pseudonym_salt or "microcraft-outbox")
        with contextlib.closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO telegram_outbox (
                    message_id, thread_id, chat_hash, message_type,
                    payload_json, backend, status, dispatched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    thread_id,
                    c_hash,
                    message_type,
                    json.dumps(payload, ensure_ascii=False),
                    backend,
                    status,
                    now_iso,
                ),
            )
            conn.commit()
        return now_iso

    async def send_text_message(
        self, req: SendTelegramTextRequest
    ) -> SendTelegramMessageResponse:
        chunks = split_telegram_text(req.text, max_len=4096)
        last_msg_id = ""
        backend = "telegram_bot_api"
        status = "sent"
        dispatched_at = datetime.now(UTC).isoformat()

        for idx, chunk in enumerate(chunks):
            payload: dict[str, Any] = {
                "chat_id": req.chat_id,
                "text": chunk,
                "parse_mode": req.parse_mode,
            }
            if idx == 0 and req.reply_to_message_id is not None:
                payload["reply_to_message_id"] = req.reply_to_message_id
            if idx == len(chunks) - 1 and req.force_reply:
                payload["reply_markup"] = {"force_reply": True, "selective": True}

            if self._has_token():
                try:
                    res = await self.api_call("sendMessage", json_payload=payload)
                except TelegramApiError as exc:
                    # Fallback to escaped text if Telegram rejects malformed HTML
                    if exc.status_code == 400 and req.parse_mode == "HTML":
                        safe_payload = dict(payload)
                        safe_payload["text"] = html.escape(chunk)
                        res = await self.api_call("sendMessage", json_payload=safe_payload)
                    elif self.settings.local_fallback:
                        logger.warning("Telegram sendMessage failed (%s); using mirror", exc)
                        res = None
                    else:
                        raise
                if isinstance(res, dict) and res.get("message_id") is not None:
                    last_msg_id = str(res["message_id"])
                    backend = "telegram_bot_api"
                    status = "sent"
                else:
                    last_msg_id = f"mirror-tg-{uuid.uuid4().hex[:12]}"
                    backend = "telegram_mirror"
                    status = "queued_mirror"
            elif self.settings.local_fallback:
                last_msg_id = f"mirror-tg-{uuid.uuid4().hex[:12]}"
                backend = "telegram_mirror"
                status = "queued_mirror"
            else:
                raise RuntimeError("TELEGRAM_BOT_TOKEN missing and LOCAL_FALLBACK=false")

            sanitized_payload = {k: v for k, v in payload.items() if k != "chat_id"}
            dispatched_at = self._record_outbox(
                message_id=last_msg_id,
                thread_id=req.thread_id,
                chat_id=req.chat_id,
                message_type="text",
                payload=sanitized_payload,
                backend=backend,
                status=status,
            )

        return SendTelegramMessageResponse(
            message_id=last_msg_id,
            chat_id=req.chat_id,
            status=status,
            backend=backend,
            dispatched_at=dispatched_at,
        )

    async def send_document(
        self, req: SendTelegramDocumentRequest
    ) -> SendTelegramMessageResponse:
        doc_path = Path(req.document_path)
        if self._has_token():
            if not doc_path.exists():
                raise FileNotFoundError(f"Document not found: {doc_path}")
            doc_bytes = doc_path.read_bytes()
            try:
                res = await self.api_call(
                    "sendDocument",
                    data={
                        "chat_id": req.chat_id,
                        "caption": req.caption[:1024],
                        "parse_mode": "HTML",
                    },
                    files={"document": (req.filename, doc_bytes, "application/pdf")},
                    timeout_sec=20.0,
                )
                msg_id = str((res or {}).get("message_id") or uuid.uuid4().hex[:12])
                backend = "telegram_bot_api"
                status = "sent"
            except TelegramApiError as exc:
                if not self.settings.local_fallback:
                    raise
                logger.warning("Telegram sendDocument failed (%s); using mirror", exc)
                msg_id = f"mirror-tgdoc-{uuid.uuid4().hex[:12]}"
                backend = "telegram_mirror"
                status = "queued_mirror"
        elif self.settings.local_fallback:
            msg_id = f"mirror-tgdoc-{uuid.uuid4().hex[:12]}"
            backend = "telegram_mirror"
            status = "queued_mirror"
        else:
            raise RuntimeError("TELEGRAM_BOT_TOKEN missing and LOCAL_FALLBACK=false")

        dispatched_at = self._record_outbox(
            message_id=msg_id,
            thread_id=req.thread_id,
            chat_id=req.chat_id,
            message_type="document",
            payload={
                "filename": req.filename,
                "caption": req.caption,
                "document_path": str(doc_path),
            },
            backend=backend,
            status=status,
        )
        return SendTelegramMessageResponse(
            message_id=msg_id,
            chat_id=req.chat_id,
            status=status,
            backend=backend,
            dispatched_at=dispatched_at,
        )

    async def send_approval_card(
        self, req: SendTelegramCardRequest
    ) -> SendTelegramMessageResponse:
        keyboard = req.buttons or [
            [
                {"text": "✅ اعتماد", "callback_data": f"hitl:{req.approval_id}:a"},
                {"text": "✏️ تعديل", "callback_data": f"hitl:{req.approval_id}:e"},
                {"text": "❌ رفض", "callback_data": f"hitl:{req.approval_id}:r"},
            ]
        ]
        # Guarantee Telegram's 64-byte callback_data limit
        for row in keyboard:
            for btn in row:
                cb = str(btn.get("callback_data", ""))
                if len(cb.encode("utf-8")) > 64:
                    raise ValueError(f"Telegram callback_data exceeds 64 bytes: {cb}")

        body_html = req.body_html[:4096]
        payload = {
            "chat_id": req.chat_id,
            "text": body_html,
            "parse_mode": "HTML",
            "reply_markup": {"inline_keyboard": keyboard},
        }
        if self._has_token():
            try:
                res = await self.api_call("sendMessage", json_payload=payload)
                msg_id = str((res or {}).get("message_id") or uuid.uuid4().hex[:12])
                backend = "telegram_bot_api"
                status = "sent"
            except TelegramApiError as exc:
                if not self.settings.local_fallback:
                    raise
                logger.warning("Telegram send_approval_card failed (%s); using mirror", exc)
                msg_id = f"mirror-tgcard-{uuid.uuid4().hex[:12]}"
                backend = "telegram_mirror"
                status = "queued_mirror"
        elif self.settings.local_fallback:
            msg_id = f"mirror-tgcard-{uuid.uuid4().hex[:12]}"
            backend = "telegram_mirror"
            status = "queued_mirror"
        else:
            raise RuntimeError("TELEGRAM_BOT_TOKEN missing and LOCAL_FALLBACK=false")

        dispatched_at = self._record_outbox(
            message_id=msg_id,
            thread_id=req.thread_id,
            chat_id=req.chat_id,
            message_type="approval_card",
            payload={
                "approval_id": req.approval_id,
                "run_id": req.run_id,
                "text": body_html,
                "inline_keyboard": keyboard,
            },
            backend=backend,
            status=status,
        )
        return SendTelegramMessageResponse(
            message_id=msg_id,
            chat_id=req.chat_id,
            status=status,
            backend=backend,
            dispatched_at=dispatched_at,
        )

    async def finalize_approval_card(
        self, req: FinalizeTelegramCardRequest
    ) -> SendTelegramMessageResponse:
        updated_html = req.updated_html[:4096]
        if self._has_token() and not str(req.message_id).startswith("mirror-"):
            try:
                await self.api_call(
                    "editMessageText",
                    json_payload={
                        "chat_id": req.chat_id,
                        "message_id": int(req.message_id) if str(req.message_id).isdigit() else req.message_id,
                        "text": updated_html,
                        "parse_mode": "HTML",
                        "reply_markup": {"inline_keyboard": []},
                    },
                )
                backend = "telegram_bot_api"
                status = "finalized"
            except TelegramApiError as exc:
                if not self.settings.local_fallback:
                    raise
                logger.warning("Telegram editMessageText failed (%s); updating mirror", exc)
                backend = "telegram_mirror"
                status = "finalized_mirror"
        elif self.settings.local_fallback:
            backend = "telegram_mirror"
            status = "finalized_mirror"
        else:
            raise RuntimeError("TELEGRAM_BOT_TOKEN missing and LOCAL_FALLBACK=false")

        dispatched_at = self._record_outbox(
            message_id=f"final-{req.message_id}",
            thread_id=req.thread_id,
            chat_id=req.chat_id,
            message_type="card_finalized",
            payload={"original_message_id": req.message_id, "text": updated_html},
            backend=backend,
            status=status,
        )
        return SendTelegramMessageResponse(
            message_id=str(req.message_id),
            chat_id=req.chat_id,
            status=status,
            backend=backend,
            dispatched_at=dispatched_at,
        )

    async def answer_callback(
        self, req: AnswerTelegramCallbackRequest
    ) -> SendTelegramMessageResponse:
        if self._has_token():
            try:
                await self.api_call(
                    "answerCallbackQuery",
                    json_payload={
                        "callback_query_id": req.callback_query_id,
                        "text": req.text[:200],
                        "show_alert": req.show_alert,
                    },
                    timeout_sec=10.0,
                    max_retries=1,
                )
                return SendTelegramMessageResponse(
                    message_id=req.callback_query_id,
                    chat_id="callback",
                    status="answered",
                    backend="telegram_bot_api",
                    dispatched_at=datetime.now(UTC).isoformat(),
                )
            except TelegramApiError as exc:
                if not self.settings.local_fallback:
                    raise
                logger.warning("Telegram answerCallbackQuery failed (%s)", exc)
        return SendTelegramMessageResponse(
            message_id=req.callback_query_id,
            chat_id="callback",
            status="answered_mirror",
            backend="telegram_mirror",
            dispatched_at=datetime.now(UTC).isoformat(),
        )

    def list_outbox(self, thread_id: str | None = None) -> list[dict[str, Any]]:
        with contextlib.closing(self._connect()) as conn:
            if thread_id:
                rows = conn.execute(
                    "SELECT * FROM telegram_outbox WHERE thread_id = ? ORDER BY dispatched_at ASC",
                    (thread_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM telegram_outbox ORDER BY dispatched_at DESC LIMIT 100"
                ).fetchall()
        return [
            {
                "message_id": r["message_id"],
                "thread_id": r["thread_id"],
                "chat_hash": r["chat_hash"],
                "message_type": r["message_type"],
                "payload": json.loads(r["payload_json"]),
                "backend": r["backend"],
                "status": r["status"],
                "dispatched_at": r["dispatched_at"],
            }
            for r in rows
        ]


telegram_mcp = FastMCP("microcraft-telegram-mcp")

_BACKEND_CACHE: dict[tuple[Any, ...], TelegramBackend] = {}
_CACHE_LOCK = threading.Lock()


def _backend() -> TelegramBackend:
    s = get_active_settings()
    transport = get_telegram_transport()
    key = (str(s.sqlite_db_path), s.telegram_bot_token, s.telegram_api_base_url, id(transport))
    backend = _BACKEND_CACHE.get(key)
    if backend is None:
        with _CACHE_LOCK:
            backend = _BACKEND_CACHE.get(key)
            if backend is None:
                if len(_BACKEND_CACHE) > 32:
                    _BACKEND_CACHE.clear()
                backend = TelegramBackend(s, transport=transport)
                _BACKEND_CACHE[key] = backend
    return backend


@telegram_mcp.tool
async def send_text_message(request: SendTelegramTextRequest) -> SendTelegramMessageResponse:
    """Send an HTML-escaped Telegram message to a customer or owner."""
    return await _backend().send_text_message(request)


@telegram_mcp.tool
async def send_document(request: SendTelegramDocumentRequest) -> SendTelegramMessageResponse:
    """Send a generated Arabic PDF invoice document via Telegram."""
    return await _backend().send_document(request)


@telegram_mcp.tool
async def send_approval_card(request: SendTelegramCardRequest) -> SendTelegramMessageResponse:
    """Send an interactive Owner Approval Card to the owner on Telegram."""
    return await _backend().send_approval_card(request)


@telegram_mcp.tool
async def finalize_approval_card(
    request: FinalizeTelegramCardRequest,
) -> SendTelegramMessageResponse:
    """Edit an existing Telegram approval card with decision outcome and remove inline buttons."""
    return await _backend().finalize_approval_card(request)


@telegram_mcp.tool
async def answer_callback(
    request: AnswerTelegramCallbackRequest,
) -> SendTelegramMessageResponse:
    """Acknowledge a Telegram callback_query so the client spinner stops."""
    return await _backend().answer_callback(request)


if __name__ == "__main__":
    telegram_mcp.run()
