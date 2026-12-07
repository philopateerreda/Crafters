"""Channel registry routing outbound sends and optional proactive scheduler hooks."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from src.channels.base import ChannelAdapter


class ChannelRegistry:
    """In-memory registry of active ChannelAdapters."""

    def __init__(self) -> None:
        self._adapters: dict[str, ChannelAdapter] = {}
        self.scheduler_trigger: Callable[[str], Awaitable[dict[str, Any]]] | None = None

    def register(self, adapter: ChannelAdapter) -> None:
        self._adapters[adapter.channel_name] = adapter

    def get(self, channel_name: str) -> ChannelAdapter | None:
        return self._adapters.get(channel_name)

    def list_channels(self) -> list[str]:
        return sorted(self._adapters.keys())
