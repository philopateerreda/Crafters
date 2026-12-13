"""Linear tool-calling agent, atomic Owner HITL, and strict no-fallback tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.agent import MicroCraftAgent
from src.config import Settings
from src.llm import LLMClient, LLMError
from src.stt import STTClient, STTError


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "sqlite_db_path": str(tmp_path / "test.db"),
        "invoice_output_dir": str(tmp_path / "invoices"),
        "llm_api_key": "test-key",
        "llm_base_url": "https://llm.example/v1",
        "llm_model": "test-model",
        "elevenlabs_api_key": "test-stt-key",
        "telegram_bot_token": "",
        "owner_telegram_chat_id": "",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _scripted_llm(responses: list[dict[str, Any]]) -> httpx.MockTransport:
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        body = queue.pop(0)
        status = int(body.pop("_status", 200))
        return httpx.Response(status, json=body)

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_menu_tool_call_and_grounded_reply(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    transport = _scripted_llm(
        [
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "tc_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_menu",
                                        "arguments": json.dumps({"query": "معمول بالتمر"}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "content": "كيلو المعمول بالتمر الفاخر سعره 10.00 دينار.",
                        }
                    }
                ]
            },
        ]
    )
    agent = MicroCraftAgent(settings, llm=LLMClient(settings, transport=transport))
    turn = await agent.handle_message(
        thread_id="t1", customer_ref="c1", text="بكم كيلو المعمول بالتمر؟"
    )
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].name == "get_menu"
    assert turn.tool_calls[0].result["found"] is True
    assert "10.00" in turn.reply
    assert agent.store.list_orders() == []


@pytest.mark.asyncio
async def test_order_hitl_atomic_approve_and_replay_protection(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    transport = _scripted_llm(
        [
            # Round 1: quote_order
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "tc_quote",
                                    "type": "function",
                                    "function": {
                                        "name": "quote_order",
                                        "arguments": json.dumps(
                                            {
                                                "items": [{"item_id": "CAKE-CHOC-20", "quantity": 1}],
                                                "delivery_mode": "delivery",
                                                "zone": "عبدون",
                                                "date": "2026-12-15",
                                                "time": "16:00",
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            # Round 2: submit_order_for_approval
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "tc_submit",
                                    "type": "function",
                                    "function": {
                                        "name": "submit_order_for_approval",
                                        "arguments": json.dumps(
                                            {
                                                "customer_name": "أم لين",
                                                "items": [
                                                    {
                                                        "item_id": "CAKE-CHOC-20",
                                                        "quantity": 1,
                                                        "inscription": "عيد ميلاد سعيد",
                                                    }
                                                ],
                                                "delivery_mode": "delivery",
                                                "zone": "عبدون",
                                                "address": "شارع عبدون عمارة 12",
                                                "date": "2026-12-15",
                                                "time": "16:00",
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            # Round 3: final customer message
            {
                "choices": [
                    {
                        "message": {
                            "content": "تم إرسال طلبك للمالك للموافقة وسنؤكد لك فور الاعتماد.",
                        }
                    }
                ]
            },
        ]
    )
    agent = MicroCraftAgent(settings, llm=LLMClient(settings, transport=transport))
    stock_before = agent.store.get_inventory()["ING-14"]

    turn = await agent.handle_message(
        thread_id="t-order", customer_ref="cust-1", text="نعم أكد الطلب"
    )
    assert turn.approval_card is not None
    assert turn.approval_card.pricing is not None
    assert turn.approval_card.pricing.total_jod == 35.5
    assert turn.approval_card.pricing.deposit_required_jod == 10.5

    # ZERO write authority before owner approval
    assert agent.store.list_orders() == []
    assert agent.store.list_oven_bookings() == []
    assert agent.store.get_inventory()["ING-14"] == stock_before

    # Owner approves -> commits order, oven slot, BOM deduction, Arabic PDF invoice
    decision = await agent.decide_approval(
        approval_id=turn.approval_card.approval_id,
        action="approve",
        decided_by="owner",
    )
    assert decision["status"] == "approved"
    assert decision["order"]["order_id"] == turn.approval_card.approval_id
    assert len(agent.store.list_orders()) == 1
    assert len(agent.store.list_oven_bookings()) == 1
    assert agent.store.get_inventory()["ING-14"] < stock_before
    pdf = settings.invoice_dir_path / f"{turn.approval_card.approval_id}.pdf"
    assert pdf.exists() and pdf.read_bytes().startswith(b"%PDF")

    # Replay-safe atomic CAS: deciding again raises ValueError
    with pytest.raises(ValueError, match="already approved"):
        await agent.decide_approval(
            approval_id=turn.approval_card.approval_id,
            action="approve",
            decided_by="owner",
        )


@pytest.mark.asyncio
async def test_reject_commits_nothing_and_escalation_works(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    transport = _scripted_llm(
        [
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "tc_esc",
                                    "type": "function",
                                    "function": {
                                        "name": "escalate_to_owner",
                                        "arguments": json.dumps(
                                            {
                                                "reason": "allergy",
                                                "summary": "العميل يسأل عن ضمان خلو الكيكة من آثار الفستق",
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {"message": {"content": "تم تحويل استفسار الحساسية للمالك للمراجعة."}}
                ]
            },
        ]
    )
    agent = MicroCraftAgent(settings, llm=LLMClient(settings, transport=transport))
    turn = await agent.handle_message(
        thread_id="t-esc", customer_ref="cust-2", text="هل الكيكة خالية تماما من الفستق؟"
    )
    assert turn.approval_card is not None
    assert turn.approval_card.card_type == "escalation"
    assert turn.approval_card.allergy_warning is not None

    res = await agent.decide_approval(
        approval_id=turn.approval_card.approval_id,
        action="reject",
        reason="يوجد آثار مكسرات في المطبخ",
    )
    assert res["status"] == "rejected"
    assert agent.store.list_orders() == []
    assert agent.store.list_oven_bookings() == []


@pytest.mark.asyncio
async def test_strict_errors_no_fallbacks(tmp_path: Path) -> None:
    # Missing LLM credentials -> raises LLMError immediately
    empty_settings = _make_settings(tmp_path, llm_api_key="", llm_base_url="", llm_model="")
    agent_no_key = MicroCraftAgent(empty_settings)
    with pytest.raises(LLMError, match="No LLM provider configured"):
        await agent_no_key.handle_message(thread_id="t", customer_ref="c", text="مرحبا")

    # HTTP 402 from LLM -> raises LLMError immediately (no fallback, no retry)
    settings = _make_settings(tmp_path)
    err_transport = _scripted_llm(
        [{"_status": 402, "error": {"message": "insufficient credit"}}]
    )
    agent_402 = MicroCraftAgent(settings, llm=LLMClient(settings, transport=err_transport))
    with pytest.raises(LLMError, match="HTTP 402"):
        await agent_402.handle_message(thread_id="t", customer_ref="c", text="مرحبا")

    # STT missing key -> raises STTError immediately
    stt_no_key = STTClient(_make_settings(tmp_path, elevenlabs_api_key=""))
    with pytest.raises(STTError, match="ELEVENLABS_API_KEY"):
        await stt_no_key.transcribe(b"RIFF....", "voice.wav")

    # STT HTTP 401 -> raises STTError immediately
    stt_err = STTClient(
        settings,
        transport=httpx.MockTransport(lambda req: httpx.Response(401, text="Unauthorized")),
    )
    with pytest.raises(STTError, match="HTTP 401"):
        await stt_err.transcribe(b"RIFF....", "voice.wav")


@pytest.mark.asyncio
async def test_hallucinated_submission_enforces_real_tool_call(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    seen_tool_choices: list[Any] = []
    queue = [
        # Round 1: LLM hallucinates an approval ID in text without calling any tool
        {
            "choices": [
                {
                    "message": {
                        "content": "تم إرسال طلبك بنجاح للمالك للموافقة عليه. رقم الموافقة الخاص بك هو: approval_78291",
                    }
                }
            ]
        },
        # Round 2 (forced with tool_choice="required"): LLM actually invokes submit_order_for_approval
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "tc_forced",
                                "type": "function",
                                "function": {
                                    "name": "submit_order_for_approval",
                                    "arguments": json.dumps(
                                        {
                                            "customer_name": "فيلو",
                                            "items": [{"item_id": "CAKE-CHOC-20", "quantity": 1}],
                                            "delivery_mode": "pickup",
                                            "date": "يوم الاحد",
                                            "time": "الساعة ستة",
                                        }
                                    ),
                                },
                            }
                        ],
                    }
                }
            ]
        },
        # Round 3: final reply with real approval_id
        {
            "choices": [
                {"message": {"content": "تم إرسال طلبك بنجاح للمالك للموافقة."}}
            ]
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_tool_choices.append(payload.get("tool_choice"))
        return httpx.Response(200, json=queue.pop(0))

    agent = MicroCraftAgent(settings, llm=LLMClient(settings, transport=httpx.MockTransport(handler)))
    turn = await agent.handle_message(thread_id="tg:5209895742", customer_ref="tg:5209895742", text="تأكيد")
    assert seen_tool_choices == ["auto", "required", "auto"]
    assert turn.approval_card is not None
    assert turn.approval_card.approval_id.startswith("ORD-")
    assert len(agent.store.list_pending_approvals()) == 1


@pytest.mark.asyncio
async def test_live_model_failover_chain_and_exhaustion(tmp_path: Path) -> None:
    chain_settings = Settings(
        _env_file=None,
        sqlite_db_path=str(tmp_path / "failover.db"),
        invoice_output_dir=str(tmp_path / "inv"),
        llm_primary_provider="groq",
        groq_api_key="gsk-test",
        groq_models="qwen/qwen3.8-27b,openai/gpt-oss-120b,openai/gpt-oss-20b",
        codiv_api_key="codiv-test",
        codiv_model="diffusiongemma-26b",
    )
    assert [(p, m) for p, _, _, m in chain_settings.resolved_llm_targets] == [
        ("groq", "qwen/qwen3.8-27b"),
        ("groq", "openai/gpt-oss-120b"),
        ("groq", "openai/gpt-oss-20b"),
        ("codiv", "diffusiongemma-26b"),
    ]

    attempted: list[str] = []

    def failover_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        attempted.append(model)
        if model == "qwen/qwen3.8-27b":
            return httpx.Response(429, json={"error": {"message": "rate limit"}})
        if model == "openai/gpt-oss-120b":
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        if model == "openai/gpt-oss-20b":
            return httpx.Response(500, json={"error": {"message": "server error"}})
        # 4th model (Codiv cross-provider) succeeds
        return httpx.Response(200, json={"model": model, "choices": [{"message": {"content": "أهلاً بك!"}}]})

    agent = MicroCraftAgent(
        chain_settings,
        llm=LLMClient(chain_settings, transport=httpx.MockTransport(failover_handler)),
    )
    turn = await agent.handle_message(thread_id="t-fo", customer_ref="c-fo", text="مرحبا")
    assert attempted == [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "diffusiongemma-26b",
    ]
    assert turn.model_used == "codiv:diffusiongemma-26b"
    assert turn.reply == "أهلاً بك!"

    # When ALL models fail -> explicit LLMError listing every failure (zero offline fallback)
    all_fail = MicroCraftAgent(
        chain_settings,
        llm=LLMClient(
            chain_settings,
            transport=httpx.MockTransport(lambda req: httpx.Response(503, text="down")),
        ),
    )
    with pytest.raises(LLMError, match="All live LLM models failed") as exc_info:
        await all_fail.handle_message(thread_id="t-allfail", customer_ref="c", text="مرحبا")
    err_txt = str(exc_info.value)
    assert "qwen/qwen3.8-27b" in err_txt
    assert "openai/gpt-oss-120b" in err_txt
    assert "openai/gpt-oss-20b" in err_txt
    assert "diffusiongemma-26b" in err_txt


@pytest.mark.asyncio
async def test_gemini_thought_signature_roundtrip_and_cross_provider_strip(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        sqlite_db_path=str(tmp_path / "gem.db"),
        invoice_output_dir=str(tmp_path / "inv"),
        llm_primary_provider="gemini",
        gemini_api_key="gem-test",
        gemini_models="gemini-3.5-flash-lite",
        gemini_reasoning_effort="low",
        groq_api_key="gsk-test",
        groq_models="qwen/qwen3.8-27b",
    )
    assert [(p, m) for p, _, _, m in settings.resolved_llm_targets] == [
        ("gemini", "gemini-3.5-flash-lite"),
        ("groq", "qwen/qwen3.8-27b"),
    ]

    captured: list[tuple[str, dict[str, Any]]] = []
    call_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        body = json.loads(request.content.decode("utf-8"))
        captured.append((str(request.url), body))
        if call_idx == 1:
            # Round 1 on Gemini returns tool_call with Google thought_signature extra_content
            return httpx.Response(
                200,
                json={
                    "model": "gemini-3.5-flash-lite",
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_gem_1",
                                        "type": "function",
                                        "extra_content": {"google": {"thought_signature": "sig-abc-123"}},
                                        "function": {
                                            "name": "check_delivery_zone",
                                            "arguments": json.dumps({"area": "عبدون"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                },
            )
        if call_idx == 2:
            # Round 2 hits Gemini first (must carry thought_signature), simulate 429 rate limit
            return httpx.Response(429, json={"error": {"message": "quota exceeded"}})
        # Round 2 fails over to Groq (must strip Gemini-specific extra_content!)
        return httpx.Response(
            200,
            json={
                "model": "qwen/qwen3.8-27b",
                "choices": [{"message": {"content": "التوصيل لعبدون 3.50 دينار أردني."}}],
            },
        )

    agent = MicroCraftAgent(settings, llm=LLMClient(settings, transport=httpx.MockTransport(handler)))
    turn = await agent.handle_message(thread_id="t-gem", customer_ref="c-gem", text="كم التوصيل لعبدون؟")
    assert turn.model_used == "groq:qwen/qwen3.8-27b"
    assert "3.50" in turn.reply
    assert len(captured) == 3

    # Verify Gemini Round 1 included reasoning_effort
    assert captured[0][1]["reasoning_effort"] == "low"

    # Verify Gemini Round 2 preserved exact extra_content thought_signature
    gem_r2_assistant = [m for m in captured[1][1]["messages"] if m.get("role") == "assistant"][0]
    assert gem_r2_assistant["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "sig-abc-123"}
    }

    # Verify Groq Round 2 failover stripped extra_content and omitted reasoning_effort
    groq_r2_body = captured[2][1]
    assert "reasoning_effort" not in groq_r2_body
    groq_r2_assistant = [m for m in groq_r2_body["messages"] if m.get("role") == "assistant"][0]
    assert "extra_content" not in groq_r2_assistant["tool_calls"][0]


@pytest.mark.asyncio
async def test_owner_tool_isolation(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    agent = MicroCraftAgent(settings)
    assert "get_owner_summary" not in [t["function"]["name"] for t in agent.tools.schemas(is_owner=False)]
    assert "get_owner_summary" in [t["function"]["name"] for t in agent.tools.schemas(is_owner=True)]
