"""FastMCP Server 4: Meta WhatsApp Cloud API + local SQLite outbox mirror."""

from __future__ import annotations

import contextlib
import json
import logging
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from typing import Any

import httpx
from fastmcp import FastMCP

from contracts.mcp_contracts import (
    SendWhatsAppCardRequest,
    SendWhatsAppDocumentRequest,
    SendWhatsAppMessageResponse,
    SendWhatsAppTextRequest,
)
from src.config import Settings, get_active_settings
from src.sqlite_utils import connect_sqlite, ensure_wal_mode

logger = logging.getLogger(__name__)


class WhatsAppBackend:
    """Meta Graph API WhatsApp Cloud client with local SQLite outbox mirror."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db_path = settings.sqlite_db_file
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self.db_path)

    def _init_schema(self) -> None:
        with contextlib.closing(self._connect()) as conn, conn:
            ensure_wal_mode(conn)
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS whatsapp_outbox (
                    message_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    to_phone TEXT NOT NULL,
                    message_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    status TEXT NOT NULL,
                    dispatched_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_outbox_thread
                    ON whatsapp_outbox(thread_id, dispatched_at);
                """
            )

    @staticmethod
    def normalize_wa_number(phone: str) -> str:
        """Convert Jordanian local 079xxxxxxx to E.164 digits 96279xxxxxxx for Cloud API."""
        digits = "".join(c for c in phone if c.isdigit())
        if digits.startswith("07") and len(digits) == 10:
            return "962" + digits[1:]
        return digits

    def _post_graph_api(self, payload: dict[str, Any]) -> str | None:
        token = self.settings.whatsapp_access_token
        phone_id = self.settings.whatsapp_phone_number_id
        if not token or not phone_id:
            return None
        url = f"https://graph.facebook.com/{self.settings.whatsapp_api_version}/{phone_id}/messages"
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(
                    url,
                    headers={"Authorization": f"Bearer {token}"},
                    json=payload,
                )
                resp.raise_for_status()
                data = resp.json()
            messages = data.get("messages") or []
            if messages:
                return str(messages[0].get("id", ""))
            return f"wamid.{uuid.uuid4().hex[:16]}"
        except httpx.HTTPStatusError as exc:
            logger.warning(
                "WhatsApp Graph API HTTP %s: %s",
                exc.response.status_code,
                exc.response.text[:400],
            )
            return None
        except Exception as exc:  # noqa: BLE001
            logger.warning("WhatsApp Graph API send failed (%s); logging to outbox.", exc)
            return None

    def _record_outbox(
        self,
        message_id: str,
        thread_id: str,
        to_phone: str,
        message_type: str,
        payload: dict[str, Any],
        backend: str,
        status: str,
    ) -> str:
        now_iso = datetime.now(UTC).isoformat()
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO whatsapp_outbox (
                    message_id, thread_id, to_phone, message_type,
                    payload_json, backend, status, dispatched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    thread_id,
                    to_phone,
                    message_type,
                    json.dumps(payload, ensure_ascii=False),
                    backend,
                    status,
                    now_iso,
                ),
            )
            conn.commit()
        return now_iso

    def send_text_message(self, req: SendWhatsAppTextRequest) -> SendWhatsAppMessageResponse:
        """Send a WhatsApp text message via Cloud API or local outbox fallback."""
        graph_payload = {
            "messaging_product": "whatsapp",
            "to": self.normalize_wa_number(req.to_phone),
            "type": "text",
            "text": {"body": req.body},
        }
        wamid = self._post_graph_api(graph_payload)
        if wamid:
            backend = "whatsapp_cloud_api"
            msg_id = wamid
            status = "sent"
        elif self.settings.local_fallback:
            backend = "local_outbox"
            msg_id = f"local-wa-{uuid.uuid4().hex[:12]}"
            status = "queued_local"
        else:
            raise RuntimeError("WhatsApp credentials missing and LOCAL_FALLBACK=false")

        dispatched_at = self._record_outbox(
            message_id=msg_id,
            thread_id=req.thread_id,
            to_phone=req.to_phone,
            message_type="text",
            payload=graph_payload,
            backend=backend,
            status=status,
        )
        return SendWhatsAppMessageResponse(
            message_id=msg_id,
            to_phone=req.to_phone,
            status=status,
            backend=backend,
            dispatched_at=dispatched_at,
        )

    def send_interactive_approval_card(
        self,
        req: SendWhatsAppCardRequest,
    ) -> SendWhatsAppMessageResponse:
        """Send an interactive Approve/Edit/Reject WhatsApp button card to the Owner."""
        buttons = req.buttons or [
            {"id": f"approve:{req.run_id}", "title": "اعتماد ✅"},
            {"id": f"edit:{req.run_id}", "title": "تعديل ✏️"},
            {"id": f"reject:{req.run_id}", "title": "رفض ❌"},
        ]
        graph_payload = {
            "messaging_product": "whatsapp",
            "to": self.normalize_wa_number(req.to_phone),
            "type": "interactive",
            "interactive": {
                "type": "button",
                "header": {"type": "text", "text": req.header_text[:60]},
                "body": {"text": req.body_text[:1024]},
                "action": {
                    "buttons": [
                        {
                            "type": "reply",
                            "reply": {"id": b["id"], "title": b["title"][:20]},
                        }
                        for b in buttons[:3]
                    ]
                },
            },
        }
        wamid = self._post_graph_api(graph_payload)
        if wamid:
            backend = "whatsapp_cloud_api"
            msg_id = wamid
            status = "sent"
        elif self.settings.local_fallback:
            backend = "local_outbox"
            msg_id = f"local-card-{uuid.uuid4().hex[:12]}"
            status = "queued_local"
        else:
            raise RuntimeError("WhatsApp credentials missing and LOCAL_FALLBACK=false")

        dispatched_at = self._record_outbox(
            message_id=msg_id,
            thread_id=req.thread_id,
            to_phone=req.to_phone,
            message_type="interactive_card",
            payload={"approval_id": req.approval_id, "run_id": req.run_id, **graph_payload},
            backend=backend,
            status=status,
        )
        return SendWhatsAppMessageResponse(
            message_id=msg_id,
            to_phone=req.to_phone,
            status=status,
            backend=backend,
            dispatched_at=dispatched_at,
        )

    def send_document_media(self, req: SendWhatsAppDocumentRequest) -> SendWhatsAppMessageResponse:
        """Send an Arabic PDF invoice document via WhatsApp media API or local outbox."""
        graph_payload = {
            "messaging_product": "whatsapp",
            "to": self.normalize_wa_number(req.to_phone),
            "type": "document",
            "document": {
                "filename": req.filename,
                "caption": req.caption,
                "local_path": req.document_path,
            },
        }
        if self.settings.whatsapp_access_token and self.settings.whatsapp_phone_number_id:
            # First upload media via Graph API, then dispatch document message
            wamid = self._upload_and_send_document(req)
            if wamid:
                dispatched_at = self._record_outbox(
                    message_id=wamid,
                    thread_id=req.thread_id,
                    to_phone=req.to_phone,
                    message_type="document",
                    payload=graph_payload,
                    backend="whatsapp_cloud_api",
                    status="sent",
                )
                return SendWhatsAppMessageResponse(
                    message_id=wamid,
                    to_phone=req.to_phone,
                    status="sent",
                    backend="whatsapp_cloud_api",
                    dispatched_at=dispatched_at,
                )

        if not self.settings.local_fallback:
            raise RuntimeError("WhatsApp credentials missing and LOCAL_FALLBACK=false")

        msg_id = f"local-doc-{uuid.uuid4().hex[:12]}"
        dispatched_at = self._record_outbox(
            message_id=msg_id,
            thread_id=req.thread_id,
            to_phone=req.to_phone,
            message_type="document",
            payload=graph_payload,
            backend="local_outbox",
            status="queued_local",
        )
        return SendWhatsAppMessageResponse(
            message_id=msg_id,
            to_phone=req.to_phone,
            status="queued_local",
            backend="local_outbox",
            dispatched_at=dispatched_at,
        )

    def _upload_and_send_document(self, req: SendWhatsAppDocumentRequest) -> str | None:
        token = self.settings.whatsapp_access_token
        phone_id = self.settings.whatsapp_phone_number_id
        media_url = f"https://graph.facebook.com/{self.settings.whatsapp_api_version}/{phone_id}/media"
        try:
            with open(req.document_path, "rb") as fh, httpx.Client(timeout=15.0) as client:
                up = client.post(
                    media_url,
                    headers={"Authorization": f"Bearer {token}"},
                    data={"messaging_product": "whatsapp"},
                    files={"file": (req.filename, fh, "application/pdf")},
                )
                up.raise_for_status()
                media_id = up.json()["id"]
            return self._post_graph_api(
                {
                    "messaging_product": "whatsapp",
                    "to": self.normalize_wa_number(req.to_phone),
                    "type": "document",
                    "document": {
                        "id": media_id,
                        "caption": req.caption,
                        "filename": req.filename,
                    },
                }
            )
        except httpx.HTTPStatusError as exc:
            logger.warning(
                "WhatsApp media upload HTTP %s: %s",
                exc.response.status_code,
                exc.response.text[:400],
            )
            return None
        except Exception as exc:  # noqa: BLE001
            logger.warning("WhatsApp media upload failed (%s); using local outbox.", exc)
            return None

    def list_outbox(self, thread_id: str | None = None) -> list[dict[str, Any]]:
        """Inspect outbound WhatsApp messages recorded in local outbox."""
        with contextlib.closing(self._connect()) as conn:
            if thread_id:
                rows = conn.execute(
                    "SELECT * FROM whatsapp_outbox WHERE thread_id = ? ORDER BY dispatched_at ASC",
                    (thread_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM whatsapp_outbox ORDER BY dispatched_at DESC LIMIT 100"
                ).fetchall()
        return [
            {
                "message_id": r["message_id"],
                "thread_id": r["thread_id"],
                "to_phone": r["to_phone"],
                "message_type": r["message_type"],
                "payload": json.loads(r["payload_json"]),
                "backend": r["backend"],
                "status": r["status"],
                "dispatched_at": r["dispatched_at"],
            }
            for r in rows
        ]


whatsapp_mcp = FastMCP("microcraft-whatsapp-mcp")

_BACKEND_CACHE: dict[tuple[Any, ...], WhatsAppBackend] = {}
_CACHE_LOCK = threading.Lock()


def _backend() -> WhatsAppBackend:
    s = get_active_settings()
    key = (
        str(s.sqlite_db_path),
        s.whatsapp_phone_number_id,
        s.whatsapp_access_token,
        s.whatsapp_api_version,
    )
    backend = _BACKEND_CACHE.get(key)
    if backend is None:
        with _CACHE_LOCK:
            backend = _BACKEND_CACHE.get(key)
            if backend is None:
                if len(_BACKEND_CACHE) > 32:
                    _BACKEND_CACHE.clear()
                backend = WhatsAppBackend(s)
                _BACKEND_CACHE[key] = backend
    return backend


@whatsapp_mcp.tool
def send_text_message(request: SendWhatsAppTextRequest) -> SendWhatsAppMessageResponse:
    """Send a WhatsApp text message to a customer or owner."""
    return _backend().send_text_message(request)


@whatsapp_mcp.tool
def send_interactive_approval_card(
    request: SendWhatsAppCardRequest,
) -> SendWhatsAppMessageResponse:
    """Send an interactive Approve/Edit/Reject HITL card to the bakery owner."""
    return _backend().send_interactive_approval_card(request)


@whatsapp_mcp.tool
def send_document_media(request: SendWhatsAppDocumentRequest) -> SendWhatsAppMessageResponse:
    """Send a generated Arabic PDF invoice via WhatsApp."""
    return _backend().send_document_media(request)


if __name__ == "__main__":
    whatsapp_mcp.run()
