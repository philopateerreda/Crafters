"""Cloudflare Workers AI primary-provider tests (offline MockTransport)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.config import Settings
from src.graph.workflow import MicroCraftWorkflowEngine
from src.llm.providers import CloudflareWorkersAI, set_cloudflare_transport


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "sqlite_db_path": str(tmp_path / "microcraft.db"),
        "checkpoint_db_path": str(tmp_path / "checkpoints.db"),
        "invoice_output_dir": str(tmp_path / "invoices"),
        "local_fallback": True,
        "system1_backend": "rule",
        "gemini_api_key": "",
        "telegram_bot_token": "",
        "whatsapp_access_token": "",
        "proactive_scheduler_enabled": False,
        "cloudflare_account_id": "bench-account",
        "cloudflare_api_token": "bench-token",
        "cloudflare_model": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        "llm_primary_provider": "cloudflare",
    }
    values.update(overrides)
    return Settings(**values)


def _chat_response(text: str, model: str = "@cf/meta/llama-3.3-70b-instruct-fp8-fast") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": model,
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        },
    )


@pytest.fixture(autouse=True)
def _reset_transport() -> Any:
    set_cloudflare_transport(None)
    yield
    set_cloudflare_transport(None)


def test_cloudflare_generate_parses_openai_shape(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return _chat_response("مرحبا")

    provider = CloudflareWorkersAI(_settings(tmp_path), transport=httpx.MockTransport(handler))
    assert provider.available is True
    res = provider.generate(
        prompt="قل مرحبا", json_mode=True, schema_hint='{"type":"object"}', max_tokens=99
    )
    assert res is not None
    assert res.text == "مرحبا"
    assert res.provider == "cloudflare_workers_ai"
    assert (res.prompt_tokens, res.completion_tokens) == (11, 7)
    assert seen["url"].endswith("/accounts/bench-account/ai/v1/chat/completions")
    assert seen["body"]["model"].startswith("@cf/")
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert "JSON schema" in seen["body"]["messages"][0]["content"]


def test_cloudflare_failure_returns_none(tmp_path: Path) -> None:
    provider = CloudflareWorkersAI(
        _settings(tmp_path),
        transport=httpx.MockTransport(lambda _req: httpx.Response(500, text="boom")),
    )
    assert provider.generate(prompt="x") is None


def test_extractor_uses_cloudflare_as_primary(tmp_path: Path) -> None:
    from src.engine.menu_matcher import MenuMatcher
    from src.system2.extractor import System2Extractor

    payload = json.dumps(
        {
            "items": [{"raw_name": "مسخن", "quantity": 2, "unit": "tray"}],
            "delivery_mode": "pickup",
        }
    )
    set_cloudflare_transport(
        httpx.MockTransport(lambda _req: _chat_response(payload))
    )
    settings = _settings(tmp_path, gemini_api_key="")
    matcher = MenuMatcher.from_files(
        settings.resolve_path(settings.menu_catalog_path),
        settings.resolve_path(settings.delivery_zones_path),
    )
    res = System2Extractor(settings, matcher).extract("بدي ٢ مسخن استلام")
    assert res.model_used.startswith("cloudflare:")
    assert res.items[0].raw_name == "مسخن"
    assert res.items[0].quantity == 2.0


def test_responder_uses_cloudflare_as_primary(tmp_path: Path) -> None:
    from src.system2.responder import System2Responder

    set_cloudflare_transport(
        httpx.MockTransport(lambda _req: _chat_response("أهلاً من كلاودفلير"))
    )
    responder = System2Responder(_settings(tmp_path, gemini_api_key="dummy-not-used"))
    reply = responder.format_fast_inquiry_reply(
        raw_question="قديش المعمول؟", matched_items=[], matched_zones=[]
    )
    assert reply == "أهلاً من كلاودفلير"


@pytest.mark.asyncio
async def test_planner_uses_cloudflare_as_primary(tmp_path: Path) -> None:
    from src.agent.trace import TraceBroadcaster, WatchdogTracker

    plan_json = json.dumps(
        {
            "goal": "delivery fee",
            "sub_goals": [{"id": "sg-1", "kind": "inquiry", "description": "fee"}],
            "steps": [
                {
                    "id": "s1",
                    "tool": "lookup_zone_fee",
                    "args_json": json.dumps({"zone_query": "عبدون"}),
                    "why": "zone fee",
                    "depends_on": [],
                }
            ],
            "clarifying_question": None,
            "risk_flags": [],
            "proposed_actions": [],
        }
    )
    set_cloudflare_transport(httpx.MockTransport(lambda _req: _chat_response(plan_json)))
    engine = MicroCraftWorkflowEngine(_settings(tmp_path, gemini_api_key="dummy-not-used"))
    await engine.startup()
    try:
        plan = await engine.nodes.planner.create_plan(
            plan_id="plan-cf-1",
            raw_text="كم التوصيل لعبدون؟",
            customer_phone="0790000010",
            triage=None,
            extraction=None,
            compacted_memory={},
            customer_profile=None,
            registry=engine.nodes.tool_registry,
            phases=["INQUIRY"],
            watchdog=WatchdogTracker(engine.settings),
            broadcaster=TraceBroadcaster(),
            thread_id="cf-plan-thread",
            run_id="cf-plan-run",
        )
        assert plan.model_used.startswith("cloudflare:")
        assert [s.tool for s in plan.steps] == ["lookup_zone_fee"]
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_responder_runs_off_event_loop(tmp_path: Path) -> None:
    engine = MicroCraftWorkflowEngine(_settings(tmp_path, gemini_api_key=""))
    await engine.startup()
    seen: list[str] = []

    def fake_chitchat(**_kwargs: Any) -> str:
        seen.append(threading.current_thread().name)
        return "مرحبا"

    engine.nodes.s2_responder.format_chitchat_reply = fake_chitchat  # type: ignore[method-assign]
    try:
        await engine.process_message(
            thread_id="cf-thread-offload",
            customer_phone="0790000010",
            customer_name="عميل",
            text="hello",
        )
    finally:
        await engine.shutdown()
    assert seen and seen[0] != threading.main_thread().name
