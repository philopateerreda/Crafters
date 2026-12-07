# MicroCraft Phase 2 Pre-Upgrade Audit (`docs/AUDIT.md`)

**Branch:** `phase2-upgrade` (forked from `main` at `6a25f81`, `"pre-phase2 snapshot"`)  
**Audit Date:** 2026-12-07  
**Scope:** Read-only whole-repo inspection (Step 0) across `contracts/`, `src/`, `data/`, `samples/`, `scripts/`, `evals/`, `docs/`, `tests/`, and root config files before Phase 2 source edits.

---

## (a) Fixed Workflow vs. Truly Agentic Behavior

**Finding:** Today, the system is a **fixed deterministic `StateGraph` workflow** (`src/graph/workflow.py:57-116`) with bounded classification/extraction/phrasing calls at fixed points—**not** a runtime-planning agent.

- **Fixed control flow:**
  - `START -> ingest_stt -> system1_triage -> {fast_inquiry | chitchat | owner_ops_aggregate | prepare_escalation | system2_extract}` (`src/graph/workflow.py:19-35, 73-93`).
  - `system2_extract` flows only to `END` (clarification) or `deterministic_engine` (`L38-47, 95-104`).
  - `deterministic_engine`, `owner_ops_aggregate`, and `prepare_escalation` flow only to `dispatch_approval_card -> await_owner_decision -> {execute_approved_writes | handle_rejected} -> END` (`L50-54, 92-93, 100-115`).
  - There is no `src/agent/` planner, no dynamic `Plan`, no tool registry exposed to an LLM, no `ToolNode`, no autonomous replanning loop (e.g., on slot conflict or BOM shortage), and no multi-intent decomposition.
  - Even `"S2_DISAMBIGUATE"` from `src/system1/policy.py:172-183` is a dead route in `_route_after_s1` (`src/graph/workflow.py:25-35`): it falls into the `else:` branch and runs the exact same `system2_extract` node as `"S2_EXTRACT_TO_ENGINE"`.
- **Where models/AI currently act (data-only, bounded):**
  1. `System1Router.classify()` (`src/system1/router.py:493-507`): produces intent probabilities, conformal `prediction_set`, and risk scores; deterministic `evaluate_routing_policy()` (`src/system1/policy.py:59-193`) computes the route.
  2. `System2Extractor.extract()` (`src/system2/extractor.py:189-233`): fills `System2ExtractionResult` via Gemini JSON schema (with 1 repair retry) or `_deterministic_extract`; deterministic `_finalize_missing_fields()` (`L637-687`) overwrites `missing_fields`.
  3. `System2Responder` (`src/system2/responder.py:374-462`): phrases Arabic replies around deterministic `verified_facts` + `fallback_reply` templates.

---

## (b) Tool Calls, Live vs. Mirrored Status, and Canned / Hardcoded Runtime Paths

### 1. External AI & Media Calls
| Component | Call Site | Live Backend | Fallback / Mirror / Canned Behavior |
| :--- | :--- | :--- | :--- |
| **ElevenLabs STT** | `src/senses/stt.py:133-170` | `POST https://api.elevenlabs.io/v1/speech-to-text` | Skipped if `ELEVENLABS_API_KEY` empty. **Risk:** If `transcript_hint` is non-empty and ElevenLabs returns `""` or `[...]` event tag, `L77-86` discards it and returns `_local_fallback_transcribe` (`hint`, conf `0.92`). Keyterms are tagged in `STTResult` (`L165`) but never sent in `data` (`L142-146`). |
| **Gemini Audio STT** | `src/senses/stt.py:172-227` | `genai.Client.models.generate_content` | Cascades `[gemini_primary_model, gemini_fallback_model, "gemini-3.5-flash", "gemini-2.5-flash-lite"]`. Hardcodes confidence `0.88` (`L217`). |
| **OpenAI STT** | `src/senses/stt.py:229-264` | `POST https://api.openai.com/v1/audio/transcriptions` | Skipped if `OPENAI_API_KEY` empty; hardcodes confidence `0.88` (`L255`). |
| **faster-whisper STT** | `src/senses/stt.py:266-297` | Local `WhisperModel` (`device="cpu"`) | Skipped if optional `[ml]` package missing. |
| **Local STT Fallback** | `src/senses/stt.py:299-348` | None | **Canned risk:** Uses `transcript_hint` (`0.92`) or `samples/{stem}.txt` (`0.91`), else returns `""` with `0.20` (`LOW_CONFIDENCE_STT`). |
| **Laya System 1** | `src/system1/router.py:63-107` | HF `transformers.pipeline` (`local_files_only=True` in `auto`) | Skipped if `[ml]` missing or model not cached locally; falls back to OpenJev -> Arabic rule router (`L495-507`). |
| **OpenJev System 1** | `src/system1/router.py:109-185` | `POST https://api.codiv.ai/v1/systemone` | Skipped if `OPENJEV_API_KEY` empty; falls back to `_classify_with_arabic_rules` (`L187-427`). |
| **Gemini System 2 Extractor** | `src/system2/extractor.py:235-312` | `genai.Client.models.generate_content` (JSON schema + 1 repair) | Falls back to `_deterministic_extract` (`L341-635`) when `GEMINI_API_KEY` empty or models fail (unless `STRICT_LIVE_AI=true`). |
| **Gemini System 2 Responder** | `src/system2/responder.py:374-462` | `genai.Client.models.generate_content` | Falls back to deterministic Arabic `fallback_reply` templates (`L28-372`). |

### 2. FastMCP Servers & Direct Backend Calls (`src/graph/mcp_gateway.py`, `src/mcp_servers/`)
`MCPToolGateway` invokes 15 `@*.tool` functions via in-process `fastmcp.Client(server_mcp)` (`src/graph/mcp_gateway.py:52-154`):

- **`sheets_mcp` (`src/mcp_servers/sheets_server.py:516-555`):**
  - `read_menu_catalog`, `read_delivery_zones`: Local JSON (`data/menu_catalog.json`, `data/delivery_zones.json`) only.
  - `read_inventory`: Tries Google Sheets `"Inventory"` tab (`L281-301`); **silently falls back to SQLite `inventory_stock` even if `LOCAL_FALLBACK=false`**.
  - `read_customer_last_order`, `list_orders`: SQLite `orders_mirror` only (never reads Google Sheets).
  - `upsert_order`: Writes SQLite `orders_mirror` **first** (`L361-406`), then tries Google Sheets `ws.append_row` (`L427`). On API error, silently falls back to `sqlite_local_mirror` even if `LOCAL_FALLBACK=false` (`L430-431`). If creds absent and `LOCAL_FALLBACK=false`, raises `RuntimeError` **after** SQLite was already modified (`L432-433`).
  - `deduct_inventory_bom`: SQLite `inventory_stock` only (never updates Google Sheets; never checks `local_fallback`).
  - **Direct bypass:** `MCPToolGateway.record_procurement_list` (`src/graph/mcp_gateway.py:100-112`) calls `self._sheets_backend.record_procurement_list(...)` synchronously instead of an `@sheets_mcp.tool`, writing SQLite `procurement_lists` only.
- **`calendar_mcp` (`src/mcp_servers/calendar_server.py:200-221`):**
  - `list_oven_bookings`, `check_oven_availability` (unused by graph): SQLite `oven_bookings` only.
  - `book_oven_slot`: Checks creds (`LOCAL_FALLBACK=false` raises before write at `L148-149`); tries Google Calendar `events().insert()`, **silently falls back to `sqlite_local_mirror` on API exception even if `LOCAL_FALLBACK=false`** (`L146-147`).
  - `cancel_oven_slot`: SQLite `oven_bookings` only (never cancels Google Calendar events).
- **`invoice_mcp` (`src/mcp_servers/invoice_server.py:217-220`):**
  - `generate_arabic_pdf_invoice`: Real local ReportLab + `arabic-reshaper` + `python-bidi` PDF generator writing to `settings.invoice_dir_path`.
- **`whatsapp_mcp` (`src/mcp_servers/whatsapp_server.py:353-370`):**
  - `send_text_message`, `send_interactive_approval_card`, `send_document_media`: Call Meta Graph API `v21.0` if configured; if absent/error and `LOCAL_FALLBACK=true`, write to SQLite `whatsapp_outbox` (`backend="local_outbox"`, `status="queued_local"`); if `LOCAL_FALLBACK=false`, raise `RuntimeError`.
  - **Direct bypass:** `GET /api/outbox` (`src/api/main.py:233-236`) instantiates `WhatsAppBackend(settings)` directly.

### 3. Canned / Hardcoded Runtime Paths (Disqualification Risks to Eliminate)
1. **WhatsApp missing-audio fallback (`src/api/main.py:379-380`):** An inbound WhatsApp `audio` webhook missing both `bytes_b64` and `id` (`media_id`) silently reads `samples/canonical_voice_order.wav`!
2. **Pure-tone `samples/*.wav` + sidecar `.txt` override (`src/senses/stt.py:77-86, 305-337`, `src/api/main.py:137-149`):** `samples/*.wav` are 440Hz/520Hz sine tones; `/api/console/message` attaches `.txt` as `transcript_hint` and `stt.py` uses it even after a live ElevenLabs empty/`[...]` result. Must be restricted strictly to explicit fixture/test modes, never live audio paths.
3. **Auto-seeding inside `SheetsBackend.__init__` (`src/mcp_servers/sheets_server.py:35, 122-255`):** Automatically seeds `ORD-HIST-001` (`0790000001`) and `ORD-THURS-002` (`0790000002`) whenever `orders_mirror` is empty (and `ORD-THURS-002` has no matching `oven_bookings` row). Note also that `/health` and `/api/outbox` do not consistently label local mirrors as `"mirror"` for every backend.

---

## (c) README, Docs, and Checklist Claims Not True in Code

1. **`README.md` is currently empty (0 bytes):** Commit `6a25f81` cleared all 283 lines of `737d4f8:README.md`, contradicting `TASK_CHECKLIST.md:58`, `pyproject.toml:9`, and `Dockerfile:16`.
2. **Test count mismatch:** `docs/TECHNICAL_BRIEF.md:60` claims `27 / 27 Passed`; `737d4f8:README.md:16,241,247,277` claims `29 / 29 Passing`; actual `pytest -q` runs **30 tests** (`30 passed`).
3. **S1 P95 Latency mismatch:** `docs/TECHNICAL_BRIEF.md:57` claims `0.13 ms`, baseline `evals/eval_report.md:20` has `0.10 ms`, and re-running `evals/run_eval.py` yields `0.11 ms`.
4. **Eval metrics attributed near Laya / `gemini-3.5-flash-lite` run offline rule mode only:** `evals/run_eval.py:39-46` hardcodes `Settings(_env_file=None, local_fallback=True, system1_backend="rule")`, so `95.79%` extraction and `97.00%` intent accuracy measure only `arabic_rule_router` + `_deterministic_extract`, never live Laya/OpenJev/Gemini.
5. **"Pricing / Deposit / BOM Invariants" eval label (`docs/TECHNICAL_BRIEF.md:53`, `evals/report_template.md:11`):** `evals/run_eval.py:151-169` validates only `PricingEngine` invariants (84/84), **not** `InventoryEngine` BOM calculations.
6. **ElevenLabs keyterms claim (`737d4f8:README.md:52`, `docs/assets/architecture-3tier.svg:38`):** `_transcribe_elevenlabs()` (`src/senses/stt.py:142-147`) omits keyterms from the multipart `data` sent to ElevenLabs while populating `STTResult.keyterms_used` (`L165`).
7. **FastMCP boundary claim (`docs/TECHNICAL_BRIEF.md:36-41`, `AGENTS.md:42`):** `record_procurement_list` is not an `@sheets_mcp.tool` (`src/graph/mcp_gateway.py:107`), `deduct_inventory_bom` / `cancel_oven_slot` never call Google APIs, and `GET /api/outbox` bypasses `MCPToolGateway`.
8. **Docker Compose standalone MCP services (`docker-compose.yml:36-83`):** Standalone MCP containers run stdio `fastmcp.run()`, not HTTP, while `microcraft-api` runs FastMCP tools in-process; `docker-compose.yml` also omits `env_file:` and several `.env.example` vars (`STRICT_LIVE_AI`, `GEMINI_PRIMARY_MODEL`, etc.).
9. **OpenAI STT model mismatch:** `AGENTS.md:24` names `gpt-transcribe`, whereas `src/config.py:51` and `.env.example:31` configure `gpt-4o-transcribe`.
10. **Console UI hardcoded provider labels:** `src/api/static/console/index.html:76,97` and `app.js:380` display `"ElevenLabs + Gemini Audio"` / Laya regardless of selected/active backend.
11. **`LAYA_ALPHA = 0.10` unused (`src/config.py:42`):** `src/system1/router.py:32` hardcodes `CONFORMAL_THRESHOLD_PROB = 0.18` instead of deriving threshold from `settings.laya_alpha`.
12. **Allergy keyword vs. regex mismatch (`src/system1/policy.py:31, 39-45`):** `ALLERGY_KEYWORDS` includes `"peanut"` (and `egg`/`milk`/`dairy` concepts exist elsewhere), while `ALLERGY_REGEX` omits `"peanut"` and `ALLERGY_KEYWORDS` is unused at runtime.
13. **Phone range wording (`docs/DATA_SOURCE_DECLARATION.md:14 vs 19`, `scripts/pii_guard.py:6 vs 64`):** Docs say `0790000001`–`0790000999` in one place and `0790000000`–`0790000999` in another (`pii_guard.py:64` allows `000..999`).
14. **`mypy` in `pyproject.toml:73-78`:** Configured in `pyproject.toml` but omitted from `Makefile` and `.pre-commit-config.yaml`.

---

## (d) Per-Effect Idempotency of the Write Path

- **What IS guarded today:**
  - Approval-card dispatch (`dispatch_approval_card_node`, `src/graph/nodes.py:753-764`) via `hitl_dispatch_guard(run_id PRIMARY KEY)` in `src/audit/ledger.py:202-234`.
  - Inbound WhatsApp deduplication (`src/api/main.py:298`) via `whatsapp_inbound_dedup(wa_message_id PRIMARY KEY)` in `src/audit/ledger.py:294-316` (note: empty `wa_message_id` bypasses dedup at `L296-297`).
- **What is NOT per-effect idempotent (`execute_approved_writes_node`, `src/graph/nodes.py:842-1106`):**
  - **No `effects` table exists.** If `execute_approved_writes_node` crashes or replays between effects:
    - `deduct_inventory_bom` (`src/mcp_servers/sheets_server.py:443-472`): blindly subtracts stock on every call -> **double deduction**.
    - `upsert_order` to live Google Sheets (`L427`): calls `ws.append_row(...)` unconditionally -> **duplicate Sheet rows**.
    - `book_oven_slot` to live Google Calendar (`src/mcp_servers/calendar_server.py:124-145`): calls `events().insert(...)` without deterministic `eventId` -> **duplicate Calendar events and duplicate `oven_bookings` rows**.
    - `send_text_message` / `send_document_media` (`src/mcp_servers/whatsapp_server.py:133-280`): no `(run_id, effect_key)` guard -> **duplicate customer confirmations and outbox rows**.
    - `mark_hitl_decision` (`src/audit/ledger.py:236-249`): lacks `BEGIN IMMEDIATE` and `WHERE decision_status='pending'` compare-and-set.
  - **Only naturally idempotent writes:** SQLite `orders_mirror` (`ON CONFLICT DO UPDATE`), SQLite `procurement_lists` (`INSERT OR REPLACE`), local-only `oven_bookings` (`CAL-{order_id}`), and `invoice_server.py` (`{order_id}.pdf` overwrite).

---

## (e) Hardcoded Model IDs & Live API Verification

### Inventory of Configured & Hardcoded Model IDs
- **Configurable in `src/config.py`:** `laya_model_id` (`"convaiinnovations/laya"`), `elevenlabs_scribe_model` (`"scribe_v2"`), `openai_stt_model` (`"gpt-4o-transcribe"`), `whisper_model_size` (`"base"`), `gemini_primary_model` (`"gemini-3.5-flash-lite"`), `gemini_fallback_model` (`"gemini-3.8-flash"`).
- **Hardcoded inside Python source (must become env-configurable):**
  1. `src/system1/router.py:124`: `"openjev-latest"`
  2. `src/senses/stt.py:200-201`: `["gemini-3.5-flash", "gemini-2.5-flash-lite"]` appended to Gemini STT fallback list; `L164` hardcodes `"elevenlabs_scribe_v2"`; `L276` hardcodes `device="cpu"`.
  3. `src/system2/extractor.py:266-267`: `["gemini-3.5-flash", "gemini-2.5-flash-lite"]` appended to Gemini extractor fallback list.
  4. `src/system2/responder.py:443-444`: `["gemini-3.5-flash", "gemini-2.5-flash-lite"]` appended to Gemini responder fallback list.

### Live Gemini Verification Results (Executed 2026-12-07 via `.env` `GEMINI_API_KEY`)
Using `google-genai 3.6.1`:
- `models.list()` confirms `models/gemini-3.5-flash-lite`, `models/gemini-3.8-flash`, `models/gemini-3.5-flash`, `models/gemini-3.6-flash`, `models/gemini-3.7-flash`, `models/gemini-3.1-flash-lite`, `models/gemini-2.5-flash-lite`, `models/gemini-2.5-flash`, and `models/gemini-4-*` are enumerated.
- **Live `generate_content` checks:**
  - `gemini-3.5-flash-lite`: **OK** (`'OK'`). Also tested with `tools=[dummy_read]`, `automatic_function_calling=AutomaticFunctionCallingConfig(disable=True)`, `response_mime_type="application/json"`, `response_schema=PlanTest`: **OK** (returned `FunctionCall(name='dummy_read', args={'query': 'kunafa'})`, confirming the SDK/model accepts combined config without rejecting it).
  - `gemini-3.6-flash`: **OK** (returned `''` with `max_output_tokens=8` because thinking tokens consumed the small cap).
  - `gemini-3.8-flash`, `gemini-3.5-flash`, `gemini-3.7-flash`, `gemini-3.1-flash-lite`: Returned transient `503 UNAVAILABLE` (high demand), proving jittered retries + fallback chains + circuit breakers are critical.
  - **`gemini-2.5-flash-lite` and `gemini-2.5-flash`: `404 NOT_FOUND`!** (`"This model models/gemini-2.5-flash-lite is no longer available to new users. Please update your code to use models/gemini-3.5-flash-lite"`). Keeping `"gemini-2.5-flash-lite"` in hardcoded fallback lists guarantees dead 404 round-trips.

---

## (f) What a Judge With Only `GEMINI_API_KEY` and `TELEGRAM_BOT_TOKEN` Would Hit Today

1. **`TELEGRAM_BOT_TOKEN` is completely ignored:** Zero Telegram integration exists in the repo (`Settings` has `extra="ignore"` at `src/config.py:20`); there is no polling loop, webhook, approval card, or Telegram MCP server.
2. **Every Gemini fallback hits transient `503`s and a dead `404`:** Because `gemini-3.8-flash` and `gemini-3.5-flash` can 503 and `"gemini-2.5-flash-lite"` returns `404`, any single failure on `gemini-3.5-flash-lite` triggers up to 3 synchronous blocking retries on the FastAPI event loop before silently falling back to deterministic templates (`local_fallback=True`).
3. **WhatsApp/Google/ElevenLabs/Laya are inactive:** `GET /health` shows `"whatsapp_configured": false`; ElevenLabs and OpenAI are skipped (using Gemini Audio if `gemini_api_key` works, or `LOW_CONFIDENCE_STT` if offline/mic fails); System 1 runs `arabic_rule_router` unless `[ml]` or `OPENJEV_API_KEY` is provided; Google Sheets/Calendar run only in SQLite mirrors.
4. **Judge Console (`/console`) friction:**
   - Preset buttons ignore `sample_audio` and only send text; there is no `<input type="file">` audio upload (and browser `getUserMedia` fails on non-localhost HTTP).
   - Refreshing `/console` loses `thread_id`; `/console` has no pending-HITL list (`GET /api/hitl/pending` is unused by `app.js`).
   - Quick follow-up buttons (`#quickAbdounBtn`, `#quickPickupBtn`) are hardcoded regardless of the actual clarification question; `#sttBox`/`#s1Box`/`#detBox` show stale state across turns.
   - `README.md` is currently empty (0 bytes).

---

## (g) Untrusted Entry Points into Planner / LLM Context

1. **Raw customer text & `transcript_hint` (`src/api/main.py:125-186, 347-391`, `scripts/cli_console.py:28-34`):**
   - `transcript_hint` can become `stt_res.transcript` (`src/senses/stt.py:82-86, 306-315`) -> `raw_input_text`.
   - Enters `System1Router` raw (`src/graph/nodes.py:187-189`) without `guardrails.py`.
   - Enters `System2Extractor` wrapped in `<untrusted_customer_message>` via `wrap_untrusted_xml` (`src/system2/extractor.py:253`). On JSON repair, raw model output `raw_json` is re-injected (`L289-291`).
   - Enters `System2Responder` via `<untrusted_customer_message>` (`src/system2/responder.py:429`).
2. **Audio bytes (`audio_bytes`):** Passed directly via `types.Part.from_bytes` to Gemini in `System2Extractor` (`src/system2/extractor.py:256`) and `System2Responder` (`src/system2/responder.py:433`)—bypassing `inspect_untrusted_text()` entirely.
3. **Unescaped `chat_history` (HIGH RISK):** `ingest_stt_node` appends user text/transcripts (`src/graph/nodes.py:169-181`); `System2Responder._generate_with_gemini` interpolates `chat_history[-8:]` directly into `<conversation_history>` **without `wrap_untrusted_xml`, `<`/`>` escaping, or `inspect_untrusted_text()`** (`src/system2/responder.py:403-408, 428`).
4. **Customer profile names (`customer_name`):** From WhatsApp `contacts[].profile.name` (`src/api/main.py:283-295`) or console/CLI input. Embedded directly into `card.summary_ar` (`src/graph/nodes.py:676`), which enters `System2Responder` on pending/decision replies (`src/system2/responder.py:178, 200, 215, 263`).
5. **Tool results & tainted state strings inside `<verified_facts>`:**
   - `System2Responder._generate_with_gemini` serializes `verified_facts` with unescaped `json.dumps(...)` inside `<verified_facts>` (`src/system2/responder.py:402, 430`), allowing `<`/`>` tag-breakout from any tool string.
   - `deterministic_engine_node` (`src/graph/nodes.py:559`) injects `unmatched` user-extracted `raw_name` values into `verified_facts["extra_context"]` (`f"Unmatched queries: {unmatched}"`).
   - `read_customer_last_order` results (`existing_order_id`, past items/notes), `read_menu_catalog`, `read_delivery_zones`, and `decision.edited_notes` / `owner_reason` enter `<verified_facts>`.
   - Note: `src/api/static/console/app.js:111, 139, 145, 190-210, 84-89` also interpolates `stt.transcript`, `custom_inscription`, `card.summary_ar`, and DB fields directly into `.innerHTML` without HTML escaping (**stored/reflected XSS**).

---

## (h) Current Trust-Boundary Map (Components Able to Cause External Side Effects)

| Component / Path | External Side Effect Today | Current Gate / Vulnerability |
| :--- | :--- | :--- |
| **`execute_approved_writes_node` (`src/graph/nodes.py:842-1106`)** | Google Sheets `append_row`, SQLite `orders_mirror` & `inventory_stock` & `procurement_lists`, Google Calendar `events().insert()`, SQLite `oven_bookings`, ReportLab PDF, WhatsApp customer/owner confirmations & document sends | Behind `interrupt()`, **EXCEPT**: (1) no per-effect idempotency (`effects` table missing); (2) no commit-time oven/stock re-check; (3) `target_order_id` (`nodes.py:703, 991`) is LLM-supplied without checking `customer_phone` ownership (cross-customer overwrite risk); (4) `edit` skips oven/fee validation (`L953-989`). |
| **`POST /api/hitl/resume` (`src/api/main.py:188-203`)** | Resumes `interrupt()` -> triggers all writes above | **Unauthenticated:** zero owner token/auth check; any HTTP client knowing `thread_id` can approve or set `edited_total_jod=0.0`. |
| **`POST /webhook/whatsapp` (`src/api/main.py:263-401`)** | Resumes `interrupt()` on `interactive` `approve:`/`reject:`; triggers pre-HITL outbound replies & `OWNER_OPS` | **Critical authz gap:** (1) skips HMAC check when `WHATSAPP_APP_SECRET=""`; (2) **never verifies `local_phone == OWNER_WHATSAPP_NUMBER`** on `approve:`/`reject:` buttons; (3) allows multi-turn `wa-{phone}` thread collisions (`run_id` mismatch); (4) allows any customer to trigger `OWNER_OPS` (`L305-380` in `nodes.py`) and read/aggregate all confirmed orders into an owner card. |
| **`dispatch_approval_card_node` (`src/graph/nodes.py:750-824`)** | Sends interactive WhatsApp card to owner + pending text to customer | Idempotent by `run_id`, but runs `send_text_message` pre-HITL when `channel=="whatsapp"`. |
| **Pre-HITL nodes (`ingest_stt`, `fast_inquiry`, `chitchat`, `system2_extract`, `deterministic_engine`)** | Outbound `send_text_message` via `whatsapp_mcp` when `channel=="whatsapp"` | **Unchecked LLM text:** `System2Responder` raw LLM output is sent to customer with **zero post-generation numeric-grounding check**. |
| **`MCPToolGateway` / Direct Backends** | `record_procurement_list` bypasses FastMCP; `GET /api/outbox` instantiates `WhatsAppBackend` directly; `POST /api/console/*` accepts arbitrary `thread_id` (can hijack `wa-*` threads) | No phase-scoped tool gating, no per-tool `GuardChain`, no watchdog budgets, no kill switch (`/pause`). |

---

## (i) Secret, PII, Baseline Test, and Code-Hygiene Scan Results (Step 0)

Ran in `.venv` (`Python 3.11.9`, `PYTHONUTF8=1`) on `phase2-upgrade` (`6a25f81`):
- **Working-tree secret scan (`python scripts/secret_scan.py`):** **PASS** — `0 secrets found`.
- **Git-history secret scan (`git log -p --all` against `SECRET_PATTERNS` + Telegram bot token regex `\b\d{8,10}:[A-Za-z0-9_-]{35}\b`):** **PASS** — `0 hit(s)`.
- **`.env` git history check (`git log --all --name-only -- .env` & `git check-ignore -v .env`):** `.env` is properly gitignored and has **never** been committed in git history.
- **PII scan (`python scripts/pii_guard.py`):** **PASS** — `0 real PII found`.
- **Linter (`ruff check .`):** **PASS** — `All checks passed!`.
- **Docker Compose (`docker compose config -q`):** **PASS** — exit `0`.
- **Baseline Tests (`pytest -q --maxfail=5`):** **PASS** — `30 passed in 12.45s` (0 skipped; all offline deterministic/mocked mode).
- **Baseline Eval (`python evals/run_eval.py`):** **PASS** — `all_gates_passed: true` (Allergy FN `0`, Invariants `84/84`, Unauthorized Writes `0`, S2 Extraction `91/95 = 95.79%`, S1 Intent Acc `97.00%`, Audit chain valid `673` records; note `eval_report.*` restored cleanly via `git checkout -- evals/` after baseline verification).

---

## Additional Implementation Bugs Discovered During Audit (to Fix in Phases A–D)

1. **`OvenScheduler.parse_requested_window` (`src/engine/scheduler.py:67-73, 94-113`):** `normalize_arabic()` strips `"-"` and `":"` via `PUNCT_RE`, breaking ISO `YYYY-MM-DD` matching (silently falls back to tomorrow!) and discarding minutes (`HH:MM`). Also shifts `"7 am"`/`"7 morning"` to `19:00` (`L100`), misses bare `"مسا"` at `L112`, and truncates fractional oven units with `int(...)` (`L132`) instead of `math.ceil`.
2. **`normalize_arabic` (`src/engine/menu_matcher.py:23-24, 51-59`):** Turns `"شوكولاتة"` into `"شوكولاته"` (`L51`) then corrupts it into `"شوكولاتهلاته"` via unanchored `.replace("شوكو", "شوكولاته")` (`L23`). Also allows 1-char substring hits (`L116, L203`) and penalizes `CAKE-GF-CHOC` if `"gluten"` is in `allergy_exclusions` rather than `raw_name` (`L135-138`).
3. **Unclosed `sqlite3` handles (`src/audit/ledger.py`, `src/mcp_servers/*.py`):** `with self._connect() as conn:` commits/rolls back without closing connections (`conn.close()`), creating Windows `[WinError 32]` file-lock hazards during WAL checkpointing and temp cleanup.
4. **Partial-match item dropping (`src/graph/nodes.py:551`):** If 1 item matches and another fails to match, `deterministic_engine_node` silently drops the unmatched item and prices the partial order. Also `0 < qty < 0.005` causes `MatchedOrderLine.line_total_jod > 0` `ValidationError` (`L157, 163`).
5. **`InventoryEngine.aggregate_procurement_for_orders` (`src/engine/inventory.py:135-137`):** Reports `sufficient=True` alongside non-empty `augmented_shortages` when stock dips below `reorder_threshold`.
6. **4 `eval_dataset_200.jsonl` S1 misses (`EVAL-009, 029, 049, 069`):** `"معجنات مشكلة"` normalizes to `"معجنات مشكله"` and collides with `"مشكله"` (`complaint_markers` in `src/system1/router.py:243`).
7. **Synchronous I/O in `async def` nodes:** `google.genai.Client.models.generate_content`, `httpx.Client`, and `sqlite3` block the asyncio event loop.
8. **`secret_scan.py` `SAFE_PLACEHOLDERS` (`scripts/secret_scan.py:103`):** Skips an entire line if any substring like `"test"` or `"example"` appears anywhere on the line, even alongside a real key.
