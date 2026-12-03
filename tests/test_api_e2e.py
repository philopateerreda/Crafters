"""FastAPI E2E tests covering Console, Audio Upload, HITL Resume, PDF download, and WhatsApp Webhook."""

from __future__ import annotations

import io
import struct
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.config import Settings


def _isolated_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        sqlite_db_path=str(tmp_path / "api_mc.db"),
        checkpoint_db_path=str(tmp_path / "api_cp.db"),
        invoice_output_dir=str(tmp_path / "invoices"),
        local_fallback=True,
        system1_backend="rule",
        whatsapp_verify_token="microcraft-verify-token-example",
    )


def _make_silent_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<16000h", *([0] * 16000)))
    return buf.getvalue()


def test_fastapi_e2e_console_audio_hitl_and_pdf_download(tmp_path: Path) -> None:
    app = create_app(_isolated_settings(tmp_path))
    with TestClient(app) as client:
        # Health & Console UI
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["audit_chain_valid"] is True

        ui = client.get("/console")
        assert ui.status_code == 200
        assert "MicroCraft" in ui.text

        # Path 1: Fast Inquiry
        inq = client.post(
            "/api/console/message",
            json={
                "thread_id": "e2e-inq-1",
                "customer_phone": "0790000030",
                "customer_name": "أحمد",
                "text": "قديش كيلو المعمول؟ وبتوصلوا على طبربور؟",
            },
        )
        assert inq.status_code == 200
        assert inq.json()["execution_path"] == "FAST_INQUIRY"
        assert inq.json()["interrupted"] is False

        # Path 2: Sample Audio -> Clarification -> Follow-up -> HITL Approve -> PDF Download
        t1 = client.post(
            "/api/console/message",
            json={
                "thread_id": "e2e-ord-1",
                "customer_phone": "0790000031",
                "customer_name": "أم لين",
                "sample_audio_name": "canonical_voice_order.wav",
            },
        )
        assert t1.status_code == 200
        assert t1.json()["clarification_needed"] is True

        t2 = client.post(
            "/api/console/message",
            json={
                "thread_id": "e2e-ord-1",
                "customer_phone": "0790000031",
                "customer_name": "أم لين",
                "text": "توصيل على عبدون",
            },
        )
        assert t2.status_code == 200
        assert t2.json()["interrupted"] is True
        assert t2.json()["pricing"]["total_jod"] == 35.5

        pending = client.get("/api/hitl/pending").json()
        assert any(p["thread_id"] == "e2e-ord-1" for p in pending)

        resumed = client.post(
            "/api/hitl/resume",
            json={"thread_id": "e2e-ord-1", "decision": {"action": "approve"}},
        )
        assert resumed.status_code == 200
        body = resumed.json()
        assert body["interrupted"] is False
        assert body["order_record"]["status"] == "confirmed"
        pdf_url = body["invoice_result"]["pdf_url"]

        pdf_resp = client.get(pdf_url)
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"] == "application/pdf"
        assert pdf_resp.content[:4] == b"%PDF"

        # Silent audio upload triggers low-confidence gate
        silent = client.post(
            "/api/console/audio",
            files={"audio_file": ("silent.wav", _make_silent_wav_bytes(), "audio/wav")},
            data={"thread_id": "e2e-silent-1", "customer_phone": "0790000032"},
        )
        assert silent.status_code == 200
        assert silent.json()["execution_path"] == "LOW_CONFIDENCE_STT"
        assert silent.json()["clarification_needed"] is True

        # Verify audit chain
        audit = client.get("/api/audit-verify").json()
        assert audit["valid"] is True and audit["record_count"] >= 4


def test_whatsapp_webhook_verification_and_interactive_resume(tmp_path: Path) -> None:
    app = create_app(_isolated_settings(tmp_path))
    with TestClient(app) as client:
        ok = client.get(
            "/webhook/whatsapp",
            params={
                "hub.mode": "subscribe",
                "hub.verify_token": "microcraft-verify-token-example",
                "hub.challenge": "98765",
            },
        )
        assert ok.status_code == 200 and ok.text == "98765"

        bad = client.get(
            "/webhook/whatsapp",
            params={
                "hub.mode": "subscribe",
                "hub.verify_token": "wrong-token",
                "hub.challenge": "98765",
            },
        )
        assert bad.status_code == 403

        # Incoming WhatsApp customer text order
        wa_order = client.post(
            "/webhook/whatsapp",
            json={
                "entry": [
                    {
                        "changes": [
                            {
                                "value": {
                                    "contacts": [{"wa_id": "962790000040", "profile": {"name": "يزن"}}],
                                    "messages": [
                                        {
                                            "from": "962790000040",
                                            "type": "text",
                                            "text": {"body": "بدي صينية كنافة لبكرا العصر توصيل على طبربور"},
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                ]
            },
        )
        assert wa_order.status_code == 200
        first_res = wa_order.json()["results"][0]
        assert first_res["interrupted"] is True
        run_id = first_res["run_id"]

        # Owner clicks WhatsApp interactive Approve button
        wa_approve = client.post(
            "/webhook/whatsapp",
            json={
                "entry": [
                    {
                        "changes": [
                            {
                                "value": {
                                    "messages": [
                                        {
                                            "from": "962790000999",
                                            "type": "interactive",
                                            "interactive": {
                                                "button_reply": {"id": f"approve:{run_id}", "title": "اعتماد"}
                                            },
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                ]
            },
        )
        assert wa_approve.status_code == 200
        done_res = wa_approve.json()["results"][0]
        assert done_res["interrupted"] is False
        assert done_res["order_record"]["status"] == "confirmed"
