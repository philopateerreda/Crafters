"""Channel abstraction layer unifying Telegram, WhatsApp, Console, and CLI ingress."""

from src.channels.base import ChannelAdapter, handle_inbound, resume_hitl_decision
from src.channels.registry import ChannelRegistry
from src.channels.telegram import TelegramAdapter, TelegramPoller, run_approval_reminder_sweep
from src.channels.whatsapp import WhatsAppAdapter

__all__ = [
    "ChannelAdapter",
    "ChannelRegistry",
    "TelegramAdapter",
    "TelegramPoller",
    "WhatsAppAdapter",
    "handle_inbound",
    "resume_hitl_decision",
    "run_approval_reminder_sweep",
]
