"""Structured JSON logging, token redaction, and OpenTelemetry tracing setup."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider

from src.config import Settings

_TOKEN_REGEXES: tuple[re.Pattern[str], ...] = (
    re.compile(r"bot\d{8,10}:[A-Za-z0-9_-]{35}"),
    re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{35}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b"),
    re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9\-_]{24,}\b"),
    re.compile(r"\bsk_[0-9a-fA-F]{32,}\b"),
    re.compile(r"\bEAA[A-Za-z0-9]{30,}\b"),
)

_ACTIVE_REDACTION_SECRETS: set[str] = set()


def register_redacted_secrets(settings: Settings) -> None:
    """Register non-empty configured tokens for log and error redaction."""
    candidates = [
        settings.telegram_bot_token,
        settings.telegram_webhook_secret,
        settings.coarena_api_key,
        settings.cloudflare_api_token,
        settings.gemini_api_key,
        settings.elevenlabs_api_key,
        settings.openai_api_key,
        settings.openjev_api_key,
        settings.whatsapp_access_token,
        settings.whatsapp_app_secret,
        settings.langfuse_secret_key,
    ]
    for item in candidates:
        cleaned = (item or "").strip()
        if len(cleaned) >= 8:
            _ACTIVE_REDACTION_SECRETS.add(cleaned)


def redact_secrets(text: str) -> str:
    """Redact any configured secret literal or token-shaped pattern from text."""
    if not text:
        return text
    out = text
    for secret in sorted(_ACTIVE_REDACTION_SECRETS, key=len, reverse=True):
        if secret in out:
            out = out.replace(secret, "[REDACTED]")
    for pat in _TOKEN_REGEXES:
        out = pat.sub("[REDACTED_TOKEN]", out)
    return out


class TokenRedactionFilter(logging.Filter):
    """Logging filter that strips Telegram bot tokens and API keys from log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(a) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


class JsonFormatter(logging.Formatter):
    """Formats log records as clean single-line JSON for container observability."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


_TRACER_CONFIGURED = False


def configure_observability(settings: Settings) -> None:
    """Configure root JSON logging, token redaction, noisy logger silencing, and OTel."""
    global _TRACER_CONFIGURED
    register_redacted_secrets(settings)

    root = logging.getLogger()
    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    redaction_filter = TokenRedactionFilter()

    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)

    for handler in root.handlers:
        if not any(isinstance(f, TokenRedactionFilter) for f in handler.filters):
            handler.addFilter(redaction_filter)

    if not any(isinstance(f, TokenRedactionFilter) for f in root.filters):
        root.addFilter(redaction_filter)

    # Telegram bot file URLs include the bot token; keep httpx/httpcore at WARNING.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    if not _TRACER_CONFIGURED:
        resource = Resource.create({"service.name": settings.otel_service_name})
        provider = TracerProvider(resource=resource)
        trace.set_tracer_provider(provider)
        _TRACER_CONFIGURED = True


def get_tracer(name: str = "microcraft") -> trace.Tracer:
    """Return configured OpenTelemetry tracer."""
    return trace.get_tracer(name)
