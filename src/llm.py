"""OpenAI-compatible Chat Completions client with live multi-model failover (zero offline fallbacks)."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from src.config import Settings

logger = logging.getLogger(__name__)
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


class LLMError(RuntimeError):
    """Raised when no live LLM target succeeds (never falls back to offline/mock output)."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    extra_content: dict[str, Any] | None = None


@dataclass(frozen=True)
class ChatResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    provider: str = ""


def _strip_think(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def _prepare_messages(messages: list[dict[str, Any]], *, is_gemini: bool) -> list[dict[str, Any]]:
    """Keep Gemini 3.x thought_signature extra_content for Gemini and strip it for other providers."""
    prepared: list[dict[str, Any]] = []
    for msg in messages:
        tcs = msg.get("tool_calls")
        if msg.get("role") != "assistant" or not isinstance(tcs, list):
            prepared.append(msg)
            continue
        cleaned_tcs: list[dict[str, Any]] = []
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            item = dict(tc)
            if is_gemini:
                if not isinstance(item.get("extra_content"), dict):
                    item["extra_content"] = {
                        "google": {"thought_signature": "context_engineering_is_the_way_to_go"}
                    }
            else:
                item.pop("extra_content", None)
            cleaned_tcs.append(item)
        prepared.append({**msg, "tool_calls": cleaned_tcs})
    return prepared


class LLMClient:
    """Ordered live OpenAI-compatible client (Gemini -> Groq -> Codiv failover; zero offline fallbacks)."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self._transport = transport

    async def _call_target(
        self,
        *,
        provider: str,
        base_url: str,
        api_key: str,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any],
        temperature: float,
    ) -> ChatResponse:
        endpoint = f"{base_url}/chat/completions"
        is_gemini = provider == "gemini" or "generativelanguage.googleapis.com" in base_url
        payload: dict[str, Any] = {
            "model": model,
            "messages": _prepare_messages(messages, is_gemini=is_gemini),
            "temperature": temperature,
        }
        if is_gemini and self.settings.gemini_reasoning_effort.strip():
            payload["reasoning_effort"] = self.settings.gemini_reasoning_effort.strip()
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice

        client_kwargs: dict[str, Any] = {"timeout": httpx.Timeout(self.settings.llm_timeout_sec)}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                resp = await client.post(
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
        except httpx.HTTPError as exc:
            detail = str(exc).strip() or f"timed out after {self.settings.llm_timeout_sec:g}s"
            raise LLMError(f"{provider}:{model} transport error ({type(exc).__name__}): {detail}") from exc

        if resp.status_code >= 400:
            detail = resp.text.replace(api_key, "[REDACTED]")[:260]
            raise LLMError(f"{provider}:{model} HTTP {resp.status_code}: {detail}")

        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMError(f"{provider}:{model} returned non-JSON: {resp.text[:180]}") from exc

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError(f"{provider}:{model} missing choices: {str(data)[:180]}")

        msg = choices[0].get("message")
        if not isinstance(msg, dict):
            raise LLMError(f"{provider}:{model} missing message object")

        raw_content = msg.get("content")
        if isinstance(raw_content, list):
            content = _strip_think(
                "".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in raw_content)
            )
        else:
            content = _strip_think(str(raw_content or ""))

        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "").strip()
            if not name:
                raise LLMError(f"{provider}:{model} returned tool call without function name")
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, dict):
                args = raw_args
            else:
                try:
                    loaded = json.loads(str(raw_args or "{}"))
                except json.JSONDecodeError as exc:
                    raise LLMError(f"{provider}:{model} invalid JSON args for {name}: {exc}") from exc
                if not isinstance(loaded, dict):
                    raise LLMError(f"{provider}:{model} tool args for {name} must be a JSON object")
                args = loaded
            raw_extra = tc.get("extra_content")
            parsed_calls.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{idx}"),
                    name=name,
                    arguments=args,
                    extra_content=raw_extra if isinstance(raw_extra, dict) else None,
                )
            )

        if not content and not parsed_calls:
            raise LLMError(f"{provider}:{model} returned empty message with no tool calls")

        return ChatResponse(
            content=content,
            tool_calls=parsed_calls,
            model=str(data.get("model") or model),
            provider=provider,
        )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        tool_choice: str | dict[str, Any] = "auto",
        temperature: float = 0.2,
    ) -> ChatResponse:
        targets = self.settings.resolved_llm_targets
        if not targets:
            raise LLMError(
                "No LLM provider configured. Set GEMINI_API_KEY / GROQ_API_KEY or "
                "LLM_BASE_URL/LLM_API_KEY/LLM_MODEL in .env."
            )

        errors: list[str] = []
        for provider, base_url, api_key, model in targets:
            try:
                return await self._call_target(
                    provider=provider,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    messages=messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    temperature=temperature,
                )
            except LLMError as exc:
                errors.append(str(exc))
                if len(targets) > 1:
                    logger.warning("LLM failover: %s", exc)

        if len(errors) == 1:
            raise LLMError(f"LLM API error: {errors[0]}")
        raise LLMError("All live LLM models failed: " + " | ".join(errors))
