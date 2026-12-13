# MicroCraft — Engineering Invariants

## Core Rules
1. **Minimal Linear Agent**: Single native OpenAI-compatible tool-calling loop (`src/agent.py`) with small flat tool schemas (`src/tools.py`) and a concise system prompt. No multi-tier routing, custom DAG planners, or over-engineered wrappers.
2. **Zero LLM Write Authority**: All JOD pricing, delivery fees, 30% deposits, BOM inventory math, and oven slot capacity run strictly in deterministic Python (`src/engine.py`). Orders, oven bookings, inventory deductions, Arabic PDF invoices, and customer confirmations execute ONLY after atomic Owner HITL approval (`src/store.py` CAS).
3. **Strict Error Handling (Live Failover Only, Zero Offline Fallbacks)**: Ordered live API failover across real configured OpenAI-compatible LLM models (`src/llm.py`: Groq `qwen/qwen3.8-27b` → `openai/gpt-oss-120b` → `openai/gpt-oss-20b` → Codiv `diffusiongemma-26b`). No offline fallbacks, mock mirrors, regex/template fallbacks, or silent retries in `src/llm.py`, `src/stt.py`, or `src/telegram.py` — if live APIs fail, surface errors explicitly.
4. **Telegram Primary Channel**: Maintain real Telegram Bot API integration (`src/telegram.py`) for customer text/voice orders, inline Owner Approve/Reject HITL cards, and Arabic PDF invoice delivery, synced with the minimal FastAPI Web Console (`src/api/main.py`).
