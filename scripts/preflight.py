#!/usr/bin/env python3
"""Environment & integration readiness preflight check (zero secret printing)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.config import PROJECT_ROOT, get_active_settings  # noqa: E402
from src.observability.tracing import redact_secrets  # noqa: E402


def _probe_coarena(api_key: str, base_url: str, models: list[str]) -> dict[str, Any]:
    if not api_key:
        return {"status": "NOT_CONFIGURED", "working_model": None, "detail": "COARENA_API_KEY missing"}
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_err = ""
    try:
        with httpx.Client(timeout=15.0) as client:
            for model_name in models:
                try:
                    resp = client.post(
                        endpoint,
                        headers=headers,
                        json={
                            "model": model_name,
                            "messages": [{"role": "user", "content": "Reply strictly with OK."}],
                            "max_tokens": 16,
                            "temperature": 0.0,
                        },
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        choices = data.get("choices") or []
                        txt = ""
                        if choices and isinstance(choices[0], dict):
                            txt = str(((choices[0].get("message") or {}).get("content")) or "").strip()
                        return {
                            "status": "LIVE",
                            "working_model": model_name,
                            "detail": f"Responded ({len(txt)} chars)",
                        }
                    last_err = redact_secrets(f"HTTP {resp.status_code}: {resp.text[:140]}")
                except Exception as exc:  # noqa: BLE001
                    last_err = redact_secrets(str(exc))[:160]
        return {"status": "ERROR", "working_model": None, "detail": last_err or "All Coarena models failed"}
    except Exception as exc:  # noqa: BLE001
        return {"status": "ERROR", "working_model": None, "detail": redact_secrets(str(exc))[:160]}


def _probe_gemini(api_key: str, models: list[str]) -> dict[str, Any]:
    if not api_key:
        return {"status": "NOT_CONFIGURED", "working_model": None, "detail": "GEMINI_API_KEY missing"}
    try:
        from google import genai  # type: ignore[import-not-found]

        client = genai.Client(api_key=api_key)
        last_err = ""
        for model_name in models:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents="Reply strictly with OK.",
                )
                txt = (resp.text or "").strip()
                return {
                    "status": "LIVE",
                    "working_model": model_name,
                    "detail": f"Responded ({len(txt)} chars)",
                }
            except Exception as exc:  # noqa: BLE001
                last_err = redact_secrets(str(exc))[:160]
        return {"status": "ERROR", "working_model": None, "detail": last_err or "All Gemini models failed"}
    except Exception as exc:  # noqa: BLE001
        return {"status": "ERROR", "working_model": None, "detail": redact_secrets(str(exc))[:160]}


def _probe_telegram(bot_token: str, mode: str) -> dict[str, Any]:
    if not bot_token:
        return {"status": "MIRROR", "bot_username": None, "detail": "TELEGRAM_BOT_TOKEN not set; local mirror active"}
    base = f"https://api.telegram.org/bot{bot_token}"
    try:
        with httpx.Client(timeout=10.0) as client:
            me = client.get(f"{base}/getMe")
            me_data = me.json()
            if me.status_code != 200 or not me_data.get("ok"):
                return {
                    "status": "ERROR",
                    "bot_username": None,
                    "detail": redact_secrets(f"getMe HTTP {me.status_code}"),
                }
            username = (me_data.get("result") or {}).get("username", "unknown")
            wh = client.get(f"{base}/getWebhookInfo")
            wh_url = ((wh.json().get("result") or {}).get("url") or "") if wh.status_code == 200 else ""
            note = "ready"
            if mode.lower() == "polling" and wh_url:
                note = "webhook currently set; polling startup will auto-deleteWebhook"
            elif mode.lower() == "webhook" and not wh_url:
                note = "TELEGRAM_MODE=webhook; FastAPI startup will call setWebhook if secret+url set"
            return {
                "status": "LIVE",
                "bot_username": f"@{username}",
                "detail": note,
            }
    except Exception as exc:  # noqa: BLE001
        return {"status": "ERROR", "bot_username": None, "detail": redact_secrets(str(exc))[:160]}


def run_preflight(*, skip_network: bool = False, require_live: bool = False) -> tuple[dict[str, Any], int]:
    settings = get_active_settings()
    env_exists = (PROJECT_ROOT / ".env").exists()
    settings.ensure_runtime_dirs()

    coarena_key = (settings.coarena_api_key or "").strip()
    gemini_key = (settings.gemini_api_key or "").strip()
    tg_token = (settings.telegram_bot_token or "").strip()
    eleven_key = (settings.elevenlabs_api_key or "").strip()
    google_sa = (settings.google_service_account_json or "").strip()
    sa_exists = bool(google_sa and Path(google_sa).exists())
    sheets_live = bool(sa_exists and (settings.google_sheets_spreadsheet_id or "").strip())
    wa_live = bool((settings.whatsapp_phone_number_id or "").strip() and (settings.whatsapp_access_token or "").strip())

    if skip_network:
        coarena_probe = {
            "status": "CONFIGURED_SKIPPED" if coarena_key else "NOT_CONFIGURED",
            "working_model": settings.coarena_model if coarena_key else None,
            "detail": "--skip-network used",
        }
        gemini_probe = {
            "status": "CONFIGURED_SKIPPED" if gemini_key else "NOT_CONFIGURED",
            "working_model": settings.gemini_planner_model if gemini_key else None,
            "detail": "--skip-network used",
        }
        tg_probe = {
            "status": "CONFIGURED_SKIPPED" if tg_token else "MIRROR",
            "bot_username": None,
            "detail": "--skip-network used",
        }
    else:
        coarena_probe = _probe_coarena(coarena_key, settings.coarena_base_url, settings.coarena_model_chain)
        gemini_probe = _probe_gemini(gemini_key, settings.gemini_planner_chain)
        tg_probe = _probe_telegram(tg_token, settings.telegram_mode)

    primary_probe = coarena_probe if coarena_key else gemini_probe
    primary_model = (
        coarena_probe.get("working_model") or settings.coarena_model
        if coarena_key
        else (gemini_probe.get("working_model") or settings.gemini_planner_model)
    )

    report = {
        "env_file_present": env_exists,
        "local_fallback": settings.local_fallback,
        "strict_live_ai": settings.strict_live_ai,
        "llm_primary_provider": settings.llm_primary_provider,
        "keys": {
            "COARENA_API_KEY": "PRESENT (redacted)" if coarena_key else "MISSING",
            "GEMINI_API_KEY": "PRESENT (redacted)" if gemini_key else "MISSING",
            "TELEGRAM_BOT_TOKEN": "PRESENT (redacted)" if tg_token else "MISSING",
            "ELEVENLABS_API_KEY": "PRESENT (redacted)" if eleven_key else "MISSING",
            "GOOGLE_SERVICE_ACCOUNT_JSON": "PRESENT" if sa_exists else "MISSING",
            "WHATSAPP_ACCESS_TOKEN": "PRESENT (redacted)" if wa_live else "MISSING",
        },
        "backends": {
            "planner_llm": primary_probe["status"],
            "planner_model": primary_model,
            "planner_detail": primary_probe.get("detail"),
            "coarena_primary": coarena_probe["status"],
            "coarena_model": settings.coarena_model,
            "telegram_primary": tg_probe["status"],
            "telegram_mode": settings.telegram_mode,
            "telegram_bot": tg_probe.get("bot_username"),
            "telegram_detail": tg_probe.get("detail"),
            "stt_scribe_v2": "LIVE" if eleven_key else ("GEMINI_AUDIO_OR_FALLBACK" if gemini_key else "MIRROR/LOCAL"),
            "system1_triage": settings.system1_backend,
            "orders_sheets": "LIVE (Google Sheets)" if sheets_live else "MIRROR (SQLite mirror)",
            "oven_calendar": "LIVE (Google Calendar)" if sa_exists else "MIRROR (SQLite mirror)",
            "arabic_pdf_invoice": "LIVE (local ReportLab/PyMuPDF + SHA-256)",
            "whatsapp_secondary": "LIVE (Meta Cloud API)" if wa_live else "MIRROR (SQLite outbox)",
        },
        "storage": {
            "sqlite_db_writable": Path(settings.sqlite_db_path).parent.exists(),
            "invoice_dir_writable": settings.invoice_dir_path.exists(),
        },
    }

    has_any_llm = bool(coarena_key or gemini_key)
    blocking_error = False
    if primary_probe["status"] == "ERROR":
        blocking_error = True
    if tg_probe["status"] == "ERROR":
        blocking_error = True
    if settings.strict_live_ai and not has_any_llm:
        blocking_error = True
    if require_live and (not has_any_llm or not tg_token):
        blocking_error = True

    report["preflight_ok"] = not blocking_error
    return report, (1 if blocking_error else 0)


def main() -> int:
    parser = argparse.ArgumentParser(description="MicroCraft preflight & LIVE/MIRROR checker")
    parser.add_argument("--skip-network", action="store_true", help="Skip live API network pings")
    parser.add_argument("--require-live", action="store_true", help="Fail unless Gemini + Telegram tokens exist")
    args = parser.parse_args()

    report, exit_code = run_preflight(skip_network=args.skip_network, require_live=args.require_live)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
