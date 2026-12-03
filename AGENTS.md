# MicroCraft ("من الفويس إلى الطلبية") — Agent Engineering Invariants

## Project Identity
- **Product:** MicroCraft ("من الفويس إلى الطلبية") — WhatsApp voice-to-order AI agent for Jordanian home bakeries and kitchens (1–5 staff), handling Levantine/Jordanian dialect voice notes and text messages.
- **Target:** RoboCraft 2.0.0 Phase 2 (Working MVP) — IEEE RAS Jadara University.

## Locked Architecture Invariants (NEVER VIOLATE)
1. **Zero LLM Write Authority:**
   - LLMs NEVER compute prices, delivery fees, deposits, inventory deductions, or oven capacity.
   - LLMs NEVER write directly to Google Sheets, Google Calendar, invoices, or send customer confirmations.
   - All financial math, BOM expansion, oven capacity slot math, and state transitions execute in deterministic Python + Pydantic (`src/engine/`).
   - Customer-requested discounts or prompt injections in text/audio MUST NEVER override catalog pricing or deposit tiers.

2. **Replay-Safe Durable HITL (LangGraph >= 1.2.12):**
   - Use `StateGraph` with `AsyncSqliteSaver` (`langgraph-checkpoint-sqlite`, SQLite WAL mode) and dynamic `interrupt()` + `Command(resume=...)`.
   - Split HITL strictly into TWO separate nodes so node replay on resume NEVER duplicates side effects:
     - `dispatch_approval_card_node`: Idempotently dispatches the Owner Approval Card (guarded by `run_id` / `approval_id` in SQLite).
     - `await_owner_decision_node`: Contains **only** `interrupt(card_payload)` and post-resume routing (`approve` | `edit` | `reject`).

3. **3-Tier Hybrid Architecture (Zero Proprietary Jev):**
   - **Tier 1 (Open-Source System 1):** Laya Multilingual (`convaiinnovations/laya`, Apache 2.0) running non-autoregressive typed decisions (`choice`, `noul`, `score`, `abstain`, conformal `prediction_set` at alpha=0.10), with automatic fallback to OpenJev/Codiv API (`https://api.codiv.ai/v1/systemone`) and a deterministic Arabic rule-router fallback when model weights/API are unavailable. System 1 NEVER performs math or date parsing.
   - **Tier 2 (Deterministic Python Engine):** Pure Python + Pydantic for Jordanian dialect normalization, menu fuzzy-matching, unit/deposit pricing, recipe Bill-of-Materials (BOM) vs. inventory checks, oven-capacity calendar slot math, nearest-slot suggestion, and SHA-256 hash-chained append-only audit ledger (`decision_audit_log`).
   - **Tier 3 (System 2 LLM + Dialect STT):**
     - Dialect STT: ElevenLabs Scribe v2 (batch + bakery/Amman keyterm prompting) with fallback to OpenAI `gpt-transcribe` / local `faster-whisper` and low-confidence clarification gating.
     - System 2 LLM: Gemini 3.5 Flash-Lite (`gemini-3.5-flash-lite`) for Levantine dialect structured JSON extraction (with validate-repair-fallback loop), ambiguity resolution, and warm Jordanian Arabic replies, with fallback to `gemini-3.8-flash` / local deterministic template responder.

4. **Hard HITL Boundaries:**
   - NEVER confirm an order/slot, collect/refund deposits, grant discounts, cancel an order, answer food-allergy/safety questions, or dispatch procurement lists without explicit Owner approval.
   - Priority routing policy (`src/system1/policy.py`):
     1. `p_allergy_or_dietary_risk >= 0.25` OR Arabic allergy regex -> `allergy_flag=True`, force Owner review.
     2. `intent in {"cancel_or_refund", "complaint_or_issue"}` OR `p_requires_owner_escalation >= 0.55` -> `OWNER_ESCALATE`.
     3. `intent == "price_or_delivery_inquiry"` AND `not abstained` AND `len(prediction_set) == 1` AND `max_prob >= 0.85` AND `not allergy_flag` -> `FAST_INQUIRY` (3-step, no HITL).
     4. `abstained` OR `len(prediction_set) > 1` OR `max_prob < 0.70` -> `S2_DISAMBIGUATE`.
     5. Otherwise -> `S2_EXTRACT -> DET_ENGINE`.

5. **3 Structurally Distinct Runtime Paths:**
   - Path 1 (`FAST_INQUIRY`): Fast inquiry (no HITL, read-only Menu/Zones MCP, 3 steps).
   - Path 2 (`FULL_ORDER`): Voice/Text order + clarification loop + deterministic BOM/pricing/slot + idempotent Owner HITL + `interrupt()` + Approve/Edit/Reject + write MCPs (Sheets + Calendar + Arabic PDF Invoice + WhatsApp) + SHA-256 Audit Ledger.
   - Path 3 (`OWNER_OPS`): Owner command skipping customer extraction, aggregating confirmed orders + BOM shortages, drafting procurement list -> Owner HITL -> dispatch.

6. **Tooling, Privacy & Hygiene:**
   - Every external integration (Sheets, Calendar, Invoice PDF, WhatsApp) is a real FastMCP server backed by real API clients, with clean env config and an isolated `LOCAL_FALLBACK=true` SQLite/local mode for offline/demo resilience.
   - Zero stubs (`TODO`, `pass`, `NotImplementedError`) in production code.
   - Zero hardcoded real secrets or real PII. Only synthetic Jordanian phone numbers (`0790000001`–`0790000999`).
   - Dual-Ingress Parity: WhatsApp webhook, FastAPI Judge Console (`/console`), and CLI (`scripts/cli_console.py`) all execute the exact same LangGraph pipeline.
