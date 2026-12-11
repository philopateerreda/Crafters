"""FastAPI E2E tests covering Console, Audio Upload, HITL Resume, PDF download, and WhatsApp Webhook."""

from __future__ import annotations

import io
import struct
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import _wa_audio_filename, create_app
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
                "text": "توصيل على عبدون شارع 10 عمارة 5",
            },
        )
        assert t2.status_code == 200
        assert t2.json()["interrupted"] is False
        assert t2.json()["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert t2.json()["pricing"]["total_jod"] == 35.5

        t3 = client.post(
            "/api/console/message",
            json={
                "thread_id": "e2e-ord-1",
                "customer_phone": "0790000031",
                "customer_name": "أم لين",
                "text": "تأكيد",
            },
        )
        assert t3.status_code == 200
        assert t3.json()["interrupted"] is True
        assert t3.json()["pricing"]["total_jod"] == 35.5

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
                                            "text": {"body": "بدي صينية كنافة لبكرا العصر توصيل على طبربور شارع 10 عمارة 5"},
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
        echo_res = wa_order.json()["results"][0]
        assert echo_res["interrupted"] is False
        assert echo_res["execution_path"] == "ORDER_CUSTOMER_CONFIRM"

        wa_confirm = client.post(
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
                                            "text": {"body": "تأكيد"},
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                ]
            },
        )
        assert wa_confirm.status_code == 200
        first_res = wa_confirm.json()["results"][0]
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

        # Duplicate click on already-decided approve button is safely reported, not crashed
        wa_dup_approve = client.post(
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
        assert wa_dup_approve.status_code == 200
        assert wa_dup_approve.json()["processed_count"] == 0


def test_whatsapp_webhook_dedup_ogg_audio_and_clarification_dispatch(tmp_path: Path) -> None:
    assert _wa_audio_filename({"mime_type": "audio/ogg; codecs=opus"}) == "whatsapp_voice.ogg"
    assert _wa_audio_filename({"mime_type": "audio/mpeg"}) == "whatsapp_voice.mp3"

    app = create_app(_isolated_settings(tmp_path))
    with TestClient(app) as client:
        assert client.get("/health").json()["whatsapp_configured"] is False

        # 1. Duplicate Meta webhook delivery with same wamid is only processed once
        payload_with_id = {
            "entry": [
                {
                    "changes": [
                        {
                            "value": {
                                "contacts": [{"wa_id": "962790000041", "profile": {"name": "سارة"}}],
                                "messages": [
                                    {
                                        "id": "wamid.HBgNOTYyNzkwMDAwMDQx",
                                        "from": "962790000041",
                                        "type": "text",
                                        "text": {"body": "قديش كيلو المعمول؟"},
                                    }
                                ],
                            }
                        }
                    ]
                }
            ]
        }
        first = client.post("/webhook/whatsapp", json=payload_with_id)
        second = client.post("/webhook/whatsapp", json=payload_with_id)
        assert first.status_code == 200 and first.json()["processed_count"] == 1
        assert second.status_code == 200 and second.json()["processed_count"] == 0

        # 2. Deterministic missing zone clarification must dispatch a WhatsApp reply
        clarify_req = client.post(
            "/webhook/whatsapp",
            json={
                "entry": [
                    {
                        "changes": [
                            {
                                "value": {
                                    "messages": [
                                        {
                                            "id": "wamid.CLARIFY001",
                                            "from": "962790000042",
                                            "type": "text",
                                            "text": {"body": "بدي صينية كنافة لبكرا العصر توصيل"},
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                ]
            },
        )
        assert clarify_req.status_code == 200
        res = clarify_req.json()["results"][0]
        assert res["clarification_needed"] is True
        outbox = client.get("/api/outbox", params={"thread_id": "wa-0790000042"}).json()
        assert len(outbox) >= 1

        # 3. Interactive edit button notifies owner cleanly
        wa_ord_echo = client.post(
            "/webhook/whatsapp",
            json={
                "entry": [
                    {
                        "changes": [
                            {
                                "value": {
                                    "contacts": [{"wa_id": "962790000043", "profile": {"name": "فارس"}}],
                                    "messages": [
                                        {
                                            "id": "wamid.EDITORD001",
                                            "from": "962790000043",
                                            "type": "text",
                                            "text": {"body": "بدي صينية كنافة لبكرا العصر توصيل على طبربور شارع 10 عمارة 5"},
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                ]
            },
        ).json()["results"][0]
        assert wa_ord_echo["interrupted"] is False
        wa_ord = client.post(
            "/webhook/whatsapp",
            json={
                "entry": [
                    {
                        "changes": [
                            {
                                "value": {
                                    "contacts": [{"wa_id": "962790000043", "profile": {"name": "فارس"}}],
                                    "messages": [
                                        {
                                            "id": "wamid.EDITORD002",
                                            "from": "962790000043",
                                            "type": "text",
                                            "text": {"body": "تأكيد"},
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                ]
            },
        ).json()["results"][0]
        assert wa_ord["interrupted"] is True
        edit_click = client.post(
            "/webhook/whatsapp",
            json={
                "entry": [
                    {
                        "changes": [
                            {
                                "value": {
                                    "messages": [
                                        {
                                            "id": "wamid.EDITBTN001",
                                            "from": "962790000999",
                                            "type": "interactive",
                                            "interactive": {
                                                "button_reply": {"id": f"edit:{wa_ord['run_id']}", "title": "تعديل"}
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
        assert edit_click.status_code == 200
        edit_outbox = client.get("/api/outbox", params={"thread_id": "wa-0790000043"}).json()
        assert any("لوحة التحكم" in m["payload"]["text"]["body"] for m in edit_outbox if m["message_type"] == "text")

        # 4. Audio with undownloadable media_id sends safe retry prompt (does NOT hallucinate sample order)
        bad_media = client.post(
            "/webhook/whatsapp",
            json={
                "entry": [
                    {
                        "changes": [
                            {
                                "value": {
                                    "messages": [
                                        {
                                            "id": "wamid.BADMEDIA001",
                                            "from": "962790000044",
                                            "type": "audio",
                                            "audio": {"id": "media-unreachable-123", "mime_type": "audio/ogg; codecs=opus"},
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                ]
            },
        )
        assert bad_media.status_code == 200 and bad_media.json()["processed_count"] == 0
        retry_outbox = client.get("/api/outbox", params={"thread_id": "wa-0790000044"}).json()
        assert len(retry_outbox) == 1
        assert "تعذّر تحميل الرسالة الصوتية" in retry_outbox[0]["payload"]["text"]["body"]

        # 5. Unsupported message type gets a polite text-or-voice guidance message
        unsupported = client.post(
            "/webhook/whatsapp",
            json={
                "entry": [
                    {
                        "changes": [
                            {
                                "value": {
                                    "messages": [
                                        {
                                            "id": "wamid.IMG001",
                                            "from": "962790000045",
                                            "type": "image",
                                            "image": {"id": "img-1"},
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                ]
            },
        )
        assert unsupported.status_code == 200 and unsupported.json()["processed_count"] == 0
        img_outbox = client.get("/api/outbox", params={"thread_id": "wa-0790000045"}).json()
        assert len(img_outbox) == 1
