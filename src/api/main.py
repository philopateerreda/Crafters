"""FastAPI backend: Dual-Ingress WhatsApp Webhook + Arabic RTL Judge Console API."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from contracts.mcp_contracts import SendWhatsAppTextRequest
from contracts.schemas import OwnerDecision
from src.config import PROJECT_ROOT, Settings, get_active_settings, set_active_settings
from src.graph.workflow import MicroCraftWorkflowEngine
from src.observability.tracing import configure_observability, get_tracer

logger = logging.getLogger(__name__)
STATIC_CONSOLE_DIR = Path(__file__).resolve().parent / "static" / "console"


class ConsoleMessageRequest(BaseModel):
    """Customer or Owner message submitted via the Dual-Ingress Judge Console."""

    thread_id: str | None = None
    customer_phone: str = Field(default="0790000010")
    customer_name: str = Field(default="أم لين")
    text: str = Field(default="")
    sample_audio_name: str | None = None


class HitlResumeRequest(BaseModel):
    """Owner decision submitted via Judge Console or WhatsApp interactive reply."""

    thread_id: str
    decision: OwnerDecision


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Application factory enabling clean isolated test instances."""
    settings = settings_override or get_active_settings()
    set_active_settings(settings)
    configure_observability(settings)
    tracer = get_tracer("microcraft.api")

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        engine = MicroCraftWorkflowEngine(settings)
        await engine.startup()
        application.state.settings = settings
        application.state.engine = engine
        try:
            yield
        finally:
            await engine.shutdown()

    application = FastAPI(
        title="MicroCraft (من الفويس إلى الطلبية)",
        version="0.2.0",
        description="WhatsApp voice-to-order AI agent for Jordanian home bakeries and kitchens",
        lifespan=lifespan,
    )

    if STATIC_CONSOLE_DIR.exists():
        application.mount(
            "/static/console",
            StaticFiles(directory=str(STATIC_CONSOLE_DIR)),
            name="console-static",
        )

    def _engine(req: Request) -> MicroCraftWorkflowEngine:
        return req.app.state.engine

    @application.get("/", include_in_schema=False)
    async def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/console")

    @application.get("/console", response_class=HTMLResponse)
    async def serve_console() -> HTMLResponse:
        index_file = STATIC_CONSOLE_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Console UI not found")
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @application.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        eng = _engine(request)
        chain_ok, chain_count, chain_err = eng.nodes.ledger.verify_chain()
        pending = eng.nodes.ledger.list_pending_approvals()
        return {
            "status": "ok",
            "service": "microcraft",
            "local_fallback": settings.local_fallback,
            "strict_live_ai": settings.strict_live_ai,
            "system1_backend": settings.system1_backend,
            "whatsapp_configured": bool(
                settings.whatsapp_phone_number_id and settings.whatsapp_access_token
            ),
            "audit_chain_valid": chain_ok,
            "audit_records": chain_count,
            "audit_error": chain_err,
            "pending_hitl_count": len(pending),
        }

    @application.get("/api/presets")
    async def get_presets() -> dict[str, Any]:
        presets_path = PROJECT_ROOT / "samples" / "canonical_presets.json"
        presets = json.loads(presets_path.read_text(encoding="utf-8")) if presets_path.exists() else {}
        return {
            "presets": presets,
            "sample_audio": [
                "canonical_voice_order.wav",
                "self_correction_order.wav",
            ],
        }

    @application.post("/api/console/message")
    async def console_message(payload: ConsoleMessageRequest, request: Request) -> dict[str, Any]:
        eng = _engine(request)
        thread_id = payload.thread_id or f"console-{uuid.uuid4().hex[:10]}"

        with tracer.start_as_current_span("console_message") as span:
            span.set_attribute("thread_id", thread_id)
            if payload.sample_audio_name:
                safe_name = Path(payload.sample_audio_name).name
                audio_path = PROJECT_ROOT / "samples" / safe_name
                if not audio_path.exists():
                    raise HTTPException(status_code=404, detail=f"Sample audio not found: {safe_name}")
                txt_path = audio_path.with_suffix(".txt")
                hint = txt_path.read_text(encoding="utf-8").strip() if txt_path.exists() else None
                audio_b64 = base64.b64encode(audio_path.read_bytes()).decode("ascii")
                return await eng.process_message(
                    thread_id=thread_id,
                    customer_phone=payload.customer_phone,
                    customer_name=payload.customer_name,
                    channel="console",
                    message_kind="audio",
                    audio_filename=safe_name,
                    audio_bytes_b64=audio_b64,
                    transcript_hint=hint,
                )

            if not payload.text.strip():
                raise HTTPException(status_code=422, detail="Message text cannot be empty")
            return await eng.process_message(
                thread_id=thread_id,
                customer_phone=payload.customer_phone,
                customer_name=payload.customer_name,
                text=payload.text,
                channel="console",
                message_kind="text",
            )

    @application.post("/api/console/audio")
    async def console_audio_upload(
        request: Request,
        audio_file: Annotated[UploadFile, File()],
        thread_id: Annotated[str | None, Form()] = None,
        customer_phone: Annotated[str, Form()] = "0790000010",
        customer_name: Annotated[str, Form()] = "أم لين",
        transcript_hint: Annotated[str | None, Form()] = None,
        stt_provider: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        eng = _engine(request)
        tid = thread_id or f"console-{uuid.uuid4().hex[:10]}"
        raw_bytes = await audio_file.read()
        audio_b64 = base64.b64encode(raw_bytes).decode("ascii")
        return await eng.process_message(
            thread_id=tid,
            customer_phone=customer_phone,
            customer_name=customer_name,
            channel="console",
            message_kind="audio",
            audio_filename=audio_file.filename or "voice.wav",
            audio_bytes_b64=audio_b64,
            transcript_hint=transcript_hint,
            stt_provider_override=stt_provider,
        )

    @application.post("/api/hitl/resume")
    async def hitl_resume(payload: HitlResumeRequest, request: Request) -> dict[str, Any]:
        eng = _engine(request)
        with tracer.start_as_current_span("hitl_resume") as span:
            span.set_attribute("thread_id", payload.thread_id)
            span.set_attribute("action", payload.decision.action)
            state_before = await eng.get_thread_state(payload.thread_id)
            if not state_before["interrupted"]:
                raise HTTPException(
                    status_code=409,
                    detail=f"Thread {payload.thread_id} is not awaiting HITL approval",
                )
            return await eng.resume_hitl(
                thread_id=payload.thread_id,
                decision=payload.decision,
            )

    @application.get("/api/hitl/pending")
    async def hitl_pending(request: Request) -> list[dict[str, Any]]:
        return _engine(request).nodes.ledger.list_pending_approvals()

    @application.get("/api/threads/{thread_id}")
    async def get_thread(thread_id: str, request: Request) -> dict[str, Any]:
        eng = _engine(request)
        state = await eng.get_thread_state(thread_id)
        audit = [r.model_dump() for r in eng.nodes.ledger.get_thread_records(thread_id)]
        return {"state": state, "audit_records": audit}

    @application.get("/api/catalog")
    async def get_catalog(request: Request) -> list[dict[str, Any]]:
        return await _engine(request).nodes.gateway.read_menu_catalog()

    @application.get("/api/orders")
    async def get_orders(request: Request) -> list[dict[str, Any]]:
        return await _engine(request).nodes.gateway.list_orders()

    @application.get("/api/calendar")
    async def get_calendar(request: Request) -> list[dict[str, Any]]:
        return await _engine(request).nodes.gateway.list_oven_bookings()

    @application.get("/api/inventory")
    async def get_inventory(request: Request) -> dict[str, float]:
        return await _engine(request).nodes.gateway.read_inventory()

    @application.get("/api/outbox")
    async def get_outbox(request: Request, thread_id: str | None = None) -> list[dict[str, Any]]:
        from src.mcp_servers.whatsapp_server import WhatsAppBackend

        return WhatsAppBackend(settings).list_outbox(thread_id=thread_id)

    @application.get("/api/audit-verify")
    async def verify_audit(request: Request) -> dict[str, Any]:
        ok, count, err = _engine(request).nodes.ledger.verify_chain()
        return {"valid": ok, "record_count": count, "error": err}

    @application.get("/api/invoices/{filename}")
    async def download_invoice(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        if not safe_name.endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Invalid invoice filename")
        pdf_path = settings.invoice_dir_path / safe_name
        if not pdf_path.exists():
            raise HTTPException(status_code=404, detail="Invoice PDF not found")
        return FileResponse(path=str(pdf_path), media_type="application/pdf", filename=safe_name)

    @application.get("/webhook/whatsapp")
    async def whatsapp_verify(
        hub_mode: str = Query(default="", alias="hub.mode"),
        hub_verify_token: str = Query(default="", alias="hub.verify_token"),
        hub_challenge: str = Query(default="", alias="hub.challenge"),
    ) -> PlainTextResponse:
        if hub_mode == "subscribe" and hub_verify_token == settings.whatsapp_verify_token:
            return PlainTextResponse(hub_challenge)
        raise HTTPException(status_code=403, detail="WhatsApp verification token mismatch")

    @application.post("/webhook/whatsapp")
    async def whatsapp_webhook(request: Request) -> dict[str, Any]:
        raw_body = await request.body()
        if settings.whatsapp_app_secret:
            sig = request.headers.get("X-Hub-Signature-256", "")
            expected = "sha256=" + hmac.new(
                settings.whatsapp_app_secret.encode("utf-8"),
                raw_body,
                hashlib.sha256,
            ).hexdigest()
            if not hmac.compare_digest(sig, expected):
                raise HTTPException(status_code=403, detail="Invalid WhatsApp webhook signature")

        payload = json.loads(raw_body.decode("utf-8"))
        eng = _engine(request)
        processed: list[dict[str, Any]] = []

        for entry in payload.get("entry", []):
            for change in entry.get("changes", []):
                value = change.get("value", {})
                contacts = {
                    c.get("wa_id"): c.get("profile", {}).get("name", "عميل واتساب")
                    for c in value.get("contacts", [])
                }
                for msg in value.get("messages", []):
                    msg_id = str(msg.get("id", "")).strip()
                    sender = str(msg.get("from", "0790000010"))
                    local_phone = (
                        "0" + sender[3:]
                        if sender.startswith("962") and len(sender) == 12
                        else sender
                    )
                    sender_name = contacts.get(sender, "عميل واتساب")
                    msg_type = msg.get("type", "text")

                    if msg_id and not eng.nodes.ledger.claim_whatsapp_message(msg_id, local_phone):
                        logger.info("Skipping duplicate WhatsApp message %s from %s", msg_id, local_phone)
                        continue

                    # Handle Owner interactive button/list click (approve:run_id / edit:run_id / reject:run_id)
                    if msg_type == "interactive":
                        interactive = msg.get("interactive", {})
                        btn_reply = (
                            interactive.get("button_reply")
                            or interactive.get("list_reply")
                            or {}
                        )
                        btn_id = str(btn_reply.get("id", ""))
                        if ":" in btn_id:
                            action_str, run_id = btn_id.split(":", 1)
                            rec = eng.nodes.ledger.get_dispatch_record(run_id)
                            if rec and action_str in {"approve", "reject"}:
                                if rec.get("decision_status") != "pending":
                                    await eng.nodes.gateway.send_text_message(
                                        SendWhatsAppTextRequest(
                                            to_phone=local_phone,
                                            body=f"تمت معالجة البطاقة ({rec['approval_id']}) مسبقاً: {rec['decision_status']}.",
                                            thread_id=rec["thread_id"],
                                        )
                                    )
                                    continue
                                res = await eng.resume_hitl(
                                    thread_id=rec["thread_id"],
                                    decision=OwnerDecision(
                                        action=action_str,  # type: ignore[arg-type]
                                        decided_by=f"owner_whatsapp:{local_phone}",
                                    ),
                                )
                                processed.append(res)
                                continue
                            if rec and action_str == "edit":
                                await eng.nodes.gateway.send_text_message(
                                    SendWhatsAppTextRequest(
                                        to_phone=local_phone,
                                        body=(
                                            f"لتعديل البطاقة {rec['approval_id']} (Run: {run_id}) "
                                            "افتح لوحة التحكم /console لتطبيق التعديل أو الاعتماد."
                                        ),
                                        thread_id=rec["thread_id"],
                                    )
                                )
                                continue

                    thread_id = f"wa-{local_phone}"
                    if msg_type == "text":
                        text_body = str(msg.get("text", {}).get("body", ""))
                        res = await eng.process_message(
                            thread_id=thread_id,
                            customer_phone=local_phone,
                            customer_name=sender_name,
                            text=text_body,
                            channel="whatsapp",
                            message_kind="text",
                        )
                        processed.append(res)
                    elif msg_type == "audio":
                        audio_meta = msg.get("audio", {})
                        hint = str(audio_meta.get("transcript_hint", ""))
                        b64_audio = audio_meta.get("bytes_b64")
                        media_id = audio_meta.get("id")
                        if not b64_audio and media_id and settings.whatsapp_access_token:
                            b64_audio = await _download_whatsapp_media_b64(
                                str(media_id),
                                settings.whatsapp_api_version,
                                settings.whatsapp_access_token,
                            )
                        if not b64_audio:
                            if media_id:
                                await eng.nodes.gateway.send_text_message(
                                    SendWhatsAppTextRequest(
                                        to_phone=local_phone,
                                        body="عذراً، تعذّر تحميل الرسالة الصوتية حالياً. ممكن تعيد إرسالها أو تكتب طلبك نصاً؟",
                                        thread_id=thread_id,
                                    )
                                )
                                continue
                            sample_wav = PROJECT_ROOT / "samples" / "canonical_voice_order.wav"
                            b64_audio = base64.b64encode(sample_wav.read_bytes()).decode("ascii")
                        res = await eng.process_message(
                            thread_id=thread_id,
                            customer_phone=local_phone,
                            customer_name=sender_name,
                            channel="whatsapp",
                            message_kind="audio",
                            audio_filename=_wa_audio_filename(audio_meta),
                            audio_bytes_b64=b64_audio,
                            transcript_hint=hint or None,
                        )
                        processed.append(res)
                    else:
                        await eng.nodes.gateway.send_text_message(
                            SendWhatsAppTextRequest(
                                to_phone=local_phone,
                                body="أهلاً بك! نرجو إرسال رسالة نصية أو رسالة صوتية لطلبك أو استفسارك.",
                                thread_id=thread_id,
                            )
                        )

        return {"status": "ok", "processed_count": len(processed), "results": processed}

    return application


def _wa_audio_filename(audio_meta: dict[str, Any]) -> str:
    """Resolve an accurate audio filename extension from WhatsApp media metadata."""
    explicit = str(audio_meta.get("filename") or "").strip()
    if explicit:
        return explicit
    mime = str(audio_meta.get("mime_type") or "").lower()
    if "ogg" in mime or "opus" in mime:
        return "whatsapp_voice.ogg"
    if "mpeg" in mime or "mp3" in mime:
        return "whatsapp_voice.mp3"
    if "mp4" in mime or "aac" in mime or "m4a" in mime:
        return "whatsapp_voice.m4a"
    if "webm" in mime:
        return "whatsapp_voice.webm"
    if "amr" in mime:
        return "whatsapp_voice.amr"
    return "whatsapp_voice.wav"


async def _download_whatsapp_media_b64(
    media_id: str,
    api_version: str,
    access_token: str,
) -> str | None:
    """Download incoming WhatsApp voice note bytes via Meta Graph API media endpoint."""
    import httpx

    headers = {"Authorization": f"Bearer {access_token}"}
    meta_url = f"https://graph.facebook.com/{api_version}/{media_id}"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            meta_resp = await client.get(meta_url, headers=headers)
            meta_resp.raise_for_status()
            download_url = meta_resp.json().get("url")
            if not download_url:
                return None
            media_resp = await client.get(download_url, headers=headers)
            media_resp.raise_for_status()
            return base64.b64encode(media_resp.content).decode("ascii")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed downloading WhatsApp audio media %s: %s", media_id, exc)
        return None


app = create_app()
