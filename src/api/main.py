"""FastAPI backend: Dual-Ingress Telegram + WhatsApp Webhooks + Arabic RTL Judge Console API."""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from contracts.schemas import InboundMessage, OwnerDecision
from src.channels.base import handle_inbound, resume_hitl_decision
from src.channels.registry import ChannelRegistry
from src.channels.telegram import TelegramAdapter, TelegramPoller
from src.channels.whatsapp import WhatsAppAdapter, wa_audio_filename
from src.config import PROJECT_ROOT, Settings, get_active_settings, set_active_settings
from src.graph.workflow import MicroCraftWorkflowEngine
from src.mcp_servers.telegram_server import TelegramBackend, set_telegram_transport
from src.observability.tracing import configure_observability, get_tracer, redact_secrets
from src.scheduler import ProactiveScheduler

logger = logging.getLogger(__name__)
STATIC_CONSOLE_DIR = Path(__file__).resolve().parent / "static" / "console"

# Re-export for backward compatibility with existing tests
_wa_audio_filename = wa_audio_filename


class ConsoleMessageRequest(BaseModel):
    """Customer or Owner message submitted via the Dual-Ingress Judge Console."""

    thread_id: str | None = None
    customer_phone: str = Field(default="0790000010")
    customer_name: str = Field(default="أم لين")
    text: str = Field(default="")
    sample_audio_name: str | None = None


class HitlResumeRequest(BaseModel):
    """Owner decision submitted via Judge Console or channel interactive reply."""

    thread_id: str
    decision: OwnerDecision


def create_app(
    settings_override: Settings | None = None,
    telegram_transport: httpx.AsyncBaseTransport | httpx.BaseTransport | None = None,
) -> FastAPI:
    """Application factory enabling clean isolated test instances."""
    settings = settings_override or get_active_settings()
    set_active_settings(settings)
    set_telegram_transport(telegram_transport)
    configure_observability(settings)
    tracer = get_tracer("microcraft.api")

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        engine = MicroCraftWorkflowEngine(settings)
        await engine.startup()
        registry = ChannelRegistry()
        wa_adapter = WhatsAppAdapter(engine, settings)
        tg_adapter = TelegramAdapter(engine, settings, transport=telegram_transport)
        registry.register(wa_adapter)
        registry.register(tg_adapter)
        poller = TelegramPoller(tg_adapter, settings, registry=registry)
        scheduler = ProactiveScheduler(engine, settings)
        registry.scheduler_trigger = scheduler.handle_command
        engine.nodes.executor.on_bom_deducted = (
            lambda ded: scheduler.low_stock_trigger(deduct_response=ded)
        )
        await scheduler.start()

        if (settings.telegram_bot_token or "").strip():
            if settings.telegram_mode.lower() == "webhook":
                if settings.telegram_webhook_url.strip() and settings.telegram_webhook_secret.strip():
                    try:
                        await tg_adapter.backend.set_webhook(
                            url=settings.telegram_webhook_url.strip(),
                            secret_token=settings.telegram_webhook_secret.strip(),
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Telegram setWebhook failed: %s", redact_secrets(str(exc)))
            elif settings.telegram_mode.lower() == "polling":
                await poller.start()

        application.state.settings = settings
        application.state.engine = engine
        application.state.registry = registry
        application.state.whatsapp_adapter = wa_adapter
        application.state.telegram_adapter = tg_adapter
        application.state.telegram_poller = poller
        application.state.scheduler = scheduler
        try:
            yield
        finally:
            await scheduler.stop()
            await poller.stop()
            await engine.shutdown()

    application = FastAPI(
        title="MicroCraft (من الفويس إلى الطلبية)",
        version="0.3.0",
        description="Voice-to-order AI agent for Jordanian home bakeries (Telegram primary + WhatsApp)",
        lifespan=lifespan,
    )

    @application.exception_handler(Exception)
    async def global_exception_boundary(request: Request, exc: Exception) -> JSONResponse:
        trace_id = uuid.uuid4().hex[:8]
        logger.exception(
            "Unhandled API error [path=%s trace=%s]: %s",
            request.url.path,
            trace_id,
            redact_secrets(str(exc)),
        )
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "trace_id": trace_id,
                "message_ar": f"عذراً، حدث خطأ غير متوقع. رمز المتابعة: {trace_id}",
            },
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
        tg_configured = bool((settings.telegram_bot_token or "").strip())
        wa_configured = bool(settings.whatsapp_phone_number_id and settings.whatsapp_access_token)
        google_sa = bool(
            settings.google_service_account_json
            and Path(settings.google_service_account_json).exists()
        )
        sheets_live = bool(google_sa and settings.google_sheets_spreadsheet_id)
        return {
            "status": "ok",
            "service": "microcraft",
            "local_fallback": settings.local_fallback,
            "strict_live_ai": settings.strict_live_ai,
            "system1_backend": settings.system1_backend,
            "llm_primary_provider": settings.llm_primary_provider,
            "sandbase_configured": bool((settings.sandbase_api_key or "").strip().strip("<>")),
            "sandbase_model": settings.sandbase_model,
            "coarena_configured": bool((settings.coarena_api_key or "").strip().strip("<>")),
            "coarena_model": settings.coarena_model,
            "planner_mode": eng.nodes.last_planner_mode,
            "tool_count": len(eng.nodes.tool_registry.list_specs()),
            "telegram_configured": tg_configured,
            "telegram_mode": settings.telegram_mode,
            "telegram_backend": "live" if tg_configured else "mirror",
            "whatsapp_configured": wa_configured,
            "whatsapp_backend": "live" if wa_configured else "mirror",
            "sheets_backend": "live" if sheets_live else "mirror",
            "calendar_backend": "live" if google_sa else "mirror",
            "system_paused": eng.nodes.ledger.get_runtime_kv("system_paused") == "true",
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
        is_owner = payload.customer_phone == settings.owner_whatsapp_number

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
                inbound = InboundMessage(
                    channel="console",
                    user_ref=payload.customer_phone,
                    chat_id=payload.customer_phone,
                    message_id=f"console-{uuid.uuid4().hex[:8]}",
                    kind="audio",
                    timestamp=datetime.now(UTC).isoformat(),
                    display_name=payload.customer_name,
                    audio_filename=safe_name,
                    audio_bytes_b64=audio_b64,
                    transcript_hint=hint,
                    is_owner=is_owner,
                    thread_id=thread_id,
                )
                return await handle_inbound(inbound, eng, registry=request.app.state.registry)

            if not payload.text.strip():
                raise HTTPException(status_code=422, detail="Message text cannot be empty")
            inbound = InboundMessage(
                channel="console",
                user_ref=payload.customer_phone,
                chat_id=payload.customer_phone,
                message_id=f"console-{uuid.uuid4().hex[:8]}",
                kind="command" if payload.text.strip().startswith("/") else "text",
                text=payload.text,
                timestamp=datetime.now(UTC).isoformat(),
                display_name=payload.customer_name,
                is_owner=is_owner,
                thread_id=thread_id,
            )
            return await handle_inbound(inbound, eng, registry=request.app.state.registry)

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
        inbound = InboundMessage(
            channel="console",
            user_ref=customer_phone,
            chat_id=customer_phone,
            message_id=f"console-aud-{uuid.uuid4().hex[:8]}",
            kind="audio",
            timestamp=datetime.now(UTC).isoformat(),
            display_name=customer_name,
            audio_filename=audio_file.filename or "voice.wav",
            audio_bytes_b64=audio_b64,
            transcript_hint=transcript_hint,
            stt_provider_override=stt_provider,
            is_owner=(customer_phone == settings.owner_whatsapp_number),
            thread_id=tid,
        )
        return await handle_inbound(inbound, eng, registry=request.app.state.registry)

    @application.post("/api/hitl/resume")
    async def hitl_resume(payload: HitlResumeRequest, request: Request) -> dict[str, Any]:
        eng = _engine(request)
        with tracer.start_as_current_span("hitl_resume") as span:
            span.set_attribute("thread_id", payload.thread_id)
            span.set_attribute("action", payload.decision.action)
            claimed, result = await resume_hitl_decision(
                eng, payload.thread_id, payload.decision, is_approval_id=False
            )
            if not claimed:
                raise HTTPException(
                    status_code=409,
                    detail=result.get("detail")
                    or f"Thread {payload.thread_id} is not awaiting HITL approval ({result.get('status')})",
                )
            return result

    @application.get("/api/hitl/pending")
    async def hitl_pending(request: Request) -> list[dict[str, Any]]:
        return _engine(request).nodes.ledger.list_pending_approvals()

    @application.get("/api/threads/{thread_id}")
    async def get_thread(thread_id: str, request: Request) -> dict[str, Any]:
        eng = _engine(request)
        state = await eng.get_thread_state(thread_id)
        audit = [r.model_dump() for r in eng.nodes.ledger.get_thread_records(thread_id)]
        trace_events = eng.nodes.broadcaster.get_history(thread_id)
        return {"state": state, "audit_records": audit, "trace_events": trace_events}

    @application.get("/api/trace/{thread_id}")
    async def stream_trace(
        thread_id: str,
        request: Request,
        once: bool = Query(default=False),
    ) -> StreamingResponse:
        eng = _engine(request)
        broadcaster = eng.nodes.broadcaster
        queue = broadcaster.subscribe(thread_id)

        async def _event_stream():
            try:
                yield "retry: 2000\n\n"
                history = broadcaster.get_history(thread_id)
                last_seq = 0
                for idx, evt in enumerate(history):
                    last_seq = max(last_seq, int(evt.get("seq") or 0))
                    payload = json.dumps(evt, ensure_ascii=False, default=str)
                    yield f"id: {idx}\nevent: {evt.get('event_type', 'message')}\ndata: {payload}\n\n"
                if once:
                    return
                seq = len(history)
                while not await request.is_disconnected():
                    try:
                        evt = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    # Events emitted between subscribe() and history snapshot are in both;
                    # skip them to avoid duplicated SSE frames.
                    if int(evt.get("seq") or 0) <= last_seq:
                        continue
                    last_seq = int(evt.get("seq") or last_seq)
                    payload = json.dumps(evt, ensure_ascii=False, default=str)
                    yield f"id: {seq}\nevent: {evt.get('event_type', 'message')}\ndata: {payload}\n\n"
                    seq += 1
            finally:
                broadcaster.unsubscribe(thread_id, queue)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.get("/api/effects")
    async def get_effects(
        request: Request,
        approval_id: str | None = None,
    ) -> list[dict[str, Any]]:
        return _engine(request).nodes.ledger.list_effects(approval_id=approval_id)

    @application.post("/api/system/pause")
    async def pause_system(request: Request) -> dict[str, Any]:
        _engine(request).nodes.ledger.set_runtime_kv("system_paused", "true")
        return {"status": "ok", "system_paused": True}

    @application.post("/api/system/resume")
    async def resume_system(request: Request) -> dict[str, Any]:
        _engine(request).nodes.ledger.set_runtime_kv("system_paused", "false")
        return {"status": "ok", "system_paused": False}

    @application.post("/api/scheduler/tick")
    async def scheduler_tick(request: Request) -> dict[str, Any]:
        return await request.app.state.scheduler.run_tick()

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

    @application.get("/api/telegram/outbox")
    async def get_telegram_outbox(
        request: Request, thread_id: str | None = None
    ) -> list[dict[str, Any]]:
        return TelegramBackend(settings, transport=telegram_transport).list_outbox(
            thread_id=thread_id
        )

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

    @application.post("/webhook/telegram")
    async def telegram_webhook(request: Request) -> dict[str, Any]:
        expected_secret = (settings.telegram_webhook_secret or "").strip()
        provided_secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
        if not expected_secret or not hmac.compare_digest(provided_secret, expected_secret):
            raise HTTPException(status_code=403, detail="Invalid Telegram webhook secret token")

        raw_body = await request.body()
        try:
            update = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON update payload") from exc

        tg_adapter: TelegramAdapter = request.app.state.telegram_adapter
        res = await tg_adapter.process_update(update, registry=request.app.state.registry)
        return {"status": "ok", "result": res}

    @application.get("/webhook/whatsapp")
    async def whatsapp_verify(
        hub_mode: str = Query(default="", alias="hub.mode"),
        hub_verify_token: str = Query(default="", alias="hub.verify_token"),
        hub_challenge: str = Query(default="", alias="hub.challenge"),
    ) -> PlainTextResponse:
        if hub_mode == "subscribe" and hmac.compare_digest(
            hub_verify_token, settings.whatsapp_verify_token
        ):
            return PlainTextResponse(hub_challenge)
        raise HTTPException(status_code=403, detail="WhatsApp verification token mismatch")

    @application.post("/webhook/whatsapp")
    async def whatsapp_webhook(request: Request) -> dict[str, Any]:
        raw_body = await request.body()
        if settings.whatsapp_app_secret:
            import hashlib

            sig = request.headers.get("X-Hub-Signature-256", "")
            expected = "sha256=" + hmac.new(
                settings.whatsapp_app_secret.encode("utf-8"),
                raw_body,
                hashlib.sha256,
            ).hexdigest()
            if not hmac.compare_digest(sig, expected):
                raise HTTPException(status_code=403, detail="Invalid WhatsApp webhook signature")

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid WhatsApp JSON payload") from exc

        wa_adapter: WhatsAppAdapter = request.app.state.whatsapp_adapter
        return await wa_adapter.process_webhook_payload(
            payload, registry=request.app.state.registry
        )

    return application


app = create_app()
