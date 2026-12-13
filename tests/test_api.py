"""FastAPI endpoints, cleaned-up Console UI, and strict HTTP error propagation tests."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.config import Settings


def _api_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        sqlite_db_path=str(tmp_path / "api.db"),
        invoice_output_dir=str(tmp_path / "invoices"),
        llm_api_key="test-key",
        llm_base_url="https://llm.example/v1",
        llm_model="deepseek-test",
        elevenlabs_api_key="test-stt-key",
        telegram_bot_token="",
        telegram_webhook_secret="secret-xyz",
    )


def test_console_ui_cleaned_and_health_ok(tmp_path: Path) -> None:
    app = create_app(_api_settings(tmp_path), enable_telegram_poller=False)
    with TestClient(app) as client:
        page = client.get("/console")
        assert page.status_code == 200
        html = page.text
        # Core controls preserved
        assert 'id="messageInput"' in html
        assert 'id="recordMicBtn"' in html
        assert 'id="sendMsgBtn"' in html
        assert 'id="hitlCardContainer"' in html
        # Extra sliders/toggles/presets/buttons removed
        assert "presets-section" not in html
        assert "pauseToggleBtn" not in html
        assert "verifyAuditBtn" not in html
        assert "sttProviderSelect" not in html
        assert "quickFollowupBar" not in html
        assert 'data-tab="outbox"' not in html
        assert 'data-tab="effects"' not in html

        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["llm_configured"] is True
        assert body["llm_model"] == "deepseek-test"


def test_api_order_chat_approval_invoice_and_strict_502(tmp_path: Path) -> None:
    llm_queue = [
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "submit_order_for_approval",
                                    "arguments": json.dumps(
                                        {
                                            "customer_name": "أحمد",
                                            "items": [{"item_id": "MAMOOL-DATE-KG", "quantity": 2}],
                                            "delivery_mode": "pickup",
                                            "date": "2026-12-15",
                                            "time": "12:00",
                                        }
                                    ),
                                },
                            }
                        ],
                    }
                }
            ]
        },
        {"choices": [{"message": {"content": "تم رفع طلبك للمالك للموافقة."}}]},
    ]
    llm_transport = httpx.MockTransport(lambda req: httpx.Response(200, json=llm_queue.pop(0)))
    app = create_app(
        _api_settings(tmp_path),
        llm_transport=llm_transport,
        enable_telegram_poller=False,
    )

    with TestClient(app) as client:
        r_chat = client.post("/api/chat", json={"thread_id": "web-1", "text": "أكد طلبي"})
        assert r_chat.status_code == 200
        data = r_chat.json()
        assert data["approval_card"] is not None
        approval_id = data["approval_card"]["approval_id"]

        r_pending = client.get("/api/approvals")
        assert len(r_pending.json()) == 1

        r_approve = client.post(
            f"/api/approvals/{approval_id}/decision",
            json={"action": "approve"},
        )
        assert r_approve.status_code == 200
        dec = r_approve.json()
        assert dec["status"] == "approved"
        assert dec["invoice_url"] == f"/api/invoices/{approval_id}.pdf"

        # Double approve -> 409 Conflict
        r_dup = client.post(
            f"/api/approvals/{approval_id}/decision",
            json={"action": "approve"},
        )
        assert r_dup.status_code == 409

        # Orders, Oven, Invoice PDF all live
        assert len(client.get("/api/orders").json()) == 1
        assert len(client.get("/api/oven").json()) == 1
        r_pdf = client.get(dec["invoice_url"])
        assert r_pdf.status_code == 200
        assert r_pdf.content.startswith(b"%PDF")

        # Webhook secret check
        r_bad_wh = client.post("/webhook/telegram", json={})
        assert r_bad_wh.status_code == 403

    # Strict error propagation: LLM HTTP 402 -> HTTP 502 (no silent fallback)
    fail_app = create_app(
        _api_settings(tmp_path),
        llm_transport=httpx.MockTransport(
            lambda req: httpx.Response(402, json={"error": {"message": "insufficient credit"}})
        ),
        stt_transport=httpx.MockTransport(lambda req: httpx.Response(401, text="bad key")),
        enable_telegram_poller=False,
    )
    with TestClient(fail_app) as client:
        r_fail = client.post("/api/chat", json={"text": "مرحبا"})
        assert r_fail.status_code == 502
        assert "HTTP 402" in r_fail.json()["detail"]

        r_voice_fail = client.post(
            "/api/voice",
            files={"audio_file": ("v.wav", b"RIFF1234", "audio/wav")},
        )
        assert r_voice_fail.status_code == 502
        assert "HTTP 401" in r_voice_fail.json()["detail"]
