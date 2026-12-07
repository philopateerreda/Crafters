# MicroCraft Phase 2 Architecture & Upgrade Plan — Design Review Brief for Gemini 4 Neon

**Purpose of this document:** You are reviewing the Phase 2 architecture and implementation plan for **MicroCraft**, a voice-to-order AI agent for Jordanian home bakeries (RoboCraft 2.0.0 Phase 2). Step 0 (whole-repo audit) is complete on branch `phase2-upgrade` (forked from `main` @ `6a25f81`), and source edits have not started yet.

**Your mandate:** Stress-test every architectural choice, state transition, security boundary, race condition, cryptographic design, and edge case below. Challenge weak assumptions, catch subtle bugs before a single line of code is written, and return concrete improvements (schemas, state transitions, invariants, algorithms, or simplifications).

---

## 1. Mission Constraints, Scoring & Non-Negotiable Invariants

### Priority Outcomes
1. **Genuinely autonomous agent** under strict containment: LLM proposes `Plan`s at runtime; deterministic Python (`src/engine/`) computes every number; a human owner approves every consequential action; only validated executor code runs writes.
2. **Telegram as primary channel** (long-polling default for zero-friction judge setup + optional webhook); WhatsApp stays as a secondary adapter.
3. **Provably trustworthy** under adversarial, ambiguous, multi-intent, and unseen inputs (eval gates + cold-start reproducibility from `README.md` with only `GEMINI_API_KEY` + `TELEGRAM_BOT_TOKEN`).

### Scoring Alignment (100 pts)
- Prototype functionality & stability (**30**): cold-start from README (10), E2E path (10), consistency across repeated runs & input variations (6), no crash on bad input (4).
- Agent depth (**25**): runtime goal decomposition (8), real calls to 2+ external tools (7), real verifiable external effect (6), real HITL (4).
- Live quick check (**25**): judge's unseen live input (10), team explains code (9), rubric remainder (6).
- Code/docs/data safety (**10**) + Impact (**10**).
- **Instant disqualification triggers:** fake/hardcoded runtime tool outputs, real PII, any real secret in tree or git history, unrunnable prototype, missing named deliverables.

### Locked Hard Constraints & Trust Boundary
1. **Zero LLM Write Authority:** LLMs never compute prices, fees, deposits, BOM deductions, or oven slots, and hold zero write credentials/tool access (`upsert_order`, `book_oven_slot`, `deduct_inventory_bom`, `generate_invoice`, or commitment `send_*`). Write tools exist only inside typed `ProposedAction` data records executed post-approval.
2. **Two-Node Replay-Safe HITL:** Strictly split `dispatch_approval_card_node` (idempotent guard in SQLite) and `await_owner_decision_node` (`interrupt(card_payload)` + resume routing) on LangGraph `AsyncSqliteSaver` (WAL).
3. **Effect vs. Conversational Reply:**
   - **Effect:** any write to a system of record or customer-facing *commitment* (order upsert, oven booking, inventory deduction, invoice/PDF, Calendar/Sheet write, order confirmation, deposit reminder, procurement entry, cancellation/refund). Strictly behind owner-approved `ProposedAction` and logged in `effects` table.
   - **Conversational reply:** in-chat non-committal answer (menu/fee lookup, clarification, out-of-scope redirect, non-committal "request received" ack). Sent by channel adapter (never by a planner tool), must pass deterministic numeric-grounding check (`B6`), never promises acceptance/price validity/availability/food safety.
4. **Plan-then-execute with bounded replanning (NOT free-running ReAct):** Executor owns the fixed mandatory skeleton (`price -> deposit -> slot check -> BOM check`), phase-scoped tool exposure (`INQUIRY`, `ORDER_BUILD`, `SLOT_SELECT`, `CONFIRM`), deterministic `GuardChain` per tool, labeled context blocks (`system_policy | user_input | tool_result | memory`), and external watchdog/kill switch (`/pause`).

---

## 2. Verified Current Baseline & Audit Findings (`docs/AUDIT.md`)

### Baseline Verification (2026-12-07)
- `pytest -q`: **30 / 30 passed** (all offline rule/mock mode; 0 skipped).
- `evals/run_eval.py`: **all gates passed** (`200` synthetic cases, offline `arabic_rule_router` + deterministic extractor, `673` SHA-256 audit records verified).
- `secret_scan.py` (tree + full git history) & `pii_guard.py`: **0 hits** (`.env` never in git).
- `ruff check .`: **0 errors**; `docker compose config -q`: exit `0`.
- **Installed SDKs (Python 3.11.9, Windows):** `google-genai 3.6.1`, `langgraph 1.2.25`, `langgraph-checkpoint-sqlite 3.1.3`, `fastmcp 4.2.6`, `pydantic 2.14.4`, `httpx 0.29.0`, `fastapi 0.165.0`.
- **Live Gemini API Probe (2026-12-07 with `.env` `GEMINI_API_KEY`):**
  - `gemini-3.5-flash-lite`: **LIVE (`OK`)**; accepts `tools` + `automatic_function_calling=disable` + `response_mime_type="application/json"` + `response_schema` in `GenerateContentConfig` (returns `FunctionCall` parts when invoking tools).
  - `gemini-3.6-flash`: **LIVE** (note: thinking tokens consume tiny `max_output_tokens=8` caps).
  - `gemini-3.8-flash`, `gemini-3.5-flash`, `gemini-3.7-flash`, `gemini-3.1-flash-lite`: listed in `models.list()`, intermittently return `503 UNAVAILABLE` under load.
  - **`gemini-2.5-flash-lite` & `gemini-2.5-flash`: `404 NOT_FOUND`** (retired for new users).

### Critical Bugs & Vulnerabilities Uncovered in Step 0 (`docs/AUDIT.md`)
1. **No runtime planner:** `src/graph/workflow.py` is 100% hardcoded (`S2_DISAMBIGUATE` is a dead route falling into `system2_extract`).
2. **Missing per-effect write idempotency:** Only `hitl_dispatch_guard` (`run_id`) and `whatsapp_inbound_dedup` (`wa_message_id`) exist. Replaying `execute_approved_writes_node` double-deducts stock (`deduct_inventory_bom`), appends duplicate Sheet rows, creates duplicate Calendar events, and sends duplicate WhatsApp messages.
3. **AuthZ & multi-tenant flaws:**
   - `/api/hitl/resume` has zero auth; WhatsApp `approve:` buttons never verify `owner_whatsapp_number`; any customer can trigger `OWNER_OPS` and aggregate all confirmed orders; `target_order_id` from LLM is never verified against `customer_phone` (cross-customer overwrite risk); WhatsApp `wa-{phone}` threads collide if a user sends a second message while interrupted.
4. **Prompt injection & XSS gaps:** `System2Responder` injects unescaped `chat_history` into `<conversation_history>`, unescaped JSON into `<verified_facts>`, and user-derived `unmatched` strings into `extra_context`; `console/app.js` interpolates transcripts/summaries into `.innerHTML` without HTML escaping.
5. **Canned / misleading fallback paths:** `src/api/main.py:379-380` falls back to `samples/canonical_voice_order.wav` on WhatsApp audio lacking `media_id`/`bytes_b64`; `src/senses/stt.py:77-86` overrides empty/`[...]` ElevenLabs results with `transcript_hint`; `deduct_inventory_bom` / `cancel_oven_slot` never hit Google APIs; `read_inventory` / `book_oven_slot` ignore `LOCAL_FALLBACK=false` on exception; `record_procurement_list` bypasses `@sheets_mcp.tool`; `upsert_order` commits SQLite before raising on missing Google creds.
6. **Engine & persistence bugs:**
   - `OvenScheduler.parse_requested_window` calls `normalize_arabic()`, which strips `"-"` and `":"`, breaking ISO `YYYY-MM-DD` matching and HH:MM minutes; also shifts `"7 am"` to `19:00`, misses bare `"مسا"`, and truncates oven units with `int()` instead of `math.ceil`.
   - `normalize_arabic` turns `"شوكولاتة"` -> `"شوكولاته"` -> `"شوكولاتهلاته"` via unanchored `.replace("شوكو", "شوكولاته")`.
   - Partial-match item dropping in `deterministic_engine_node:551` (drops unmatched items if >=1 item matches).
   - `InventoryEngine.aggregate_procurement_for_orders` returns `sufficient=True` alongside non-empty `augmented_shortages`.
   - `AuditLedger` & MCP backends use `with self._connect() as conn:` without `.close()` -> Windows `[WinError 32]` file-lock risk.
   - `LAYA_ALPHA=0.10` unused (`CONFORMAL_THRESHOLD_PROB=0.18` hardcoded); `ALLERGY_REGEX` misses `"peanut"` from `ALLERGY_KEYWORDS`.
   - Sync `genai.Client` / `httpx.Client` / `sqlite3` calls block FastAPI's event loop.
   - `scripts/secret_scan.py:103` skips an entire line if any substring like `"test"` or `"example"` appears anywhere on it.
   - Hardcoded `"gemini-2.5-flash-lite"` in 3 modules causes guaranteed `404` hops.

---

## 3. Proposed Phase 2 Architecture & Design Choices to Critique

Below are the exact designs we plan to build in Phases A–F, highlighting the subtle interactions where your review is most valuable.

### Design 1 — Channel Abstraction, `thread_id`, and Cryptographic `/forget` Unlinkability (Phase A)
- **Normalized Ingress (`A1`):** Add `InboundMessage` to `contracts/schemas.py` (`channel: Literal["telegram", "whatsapp", "console", "cli"]`, `user_ref`, `chat_id`, `message_id`, `kind: Literal["text", "audio", "callback", "command", "unsupported"]`, `text`, `media_ref`, `timestamp`, `reply_to`, `callback_data`, `is_edited`). All channels converge on `handle_inbound(InboundMessage)` -> `MicroCraftWorkflowEngine`.
- **`thread_id` & Unlinkable `/forget` (`A1`, `A6`):**
  - **The Dilemma:** `decision_audit_log` is an immutable SHA-256 hash chain whose `entry_hash` hashes `thread_id`. Mutating or deleting `thread_id` in `decision_audit_log` on `/forget` breaks `verify_chain()`. Yet `A6` requires that after `/forget`, audit and fact ledger hashes become **unlinkable** to the forgotten user!
  - **Proposed Solution:** Introduce a `user_identity_vault` table in SQLite:
    - Keyed by `lookup_key = HMAC_SHA256(PSEUDONYM_SALT, f"{channel}:{raw_chat_id}")` (only during active session resolution).
    - Stores `per_user_salt` (random 32-byte hex), `active_thread_suffix` (to allow `/reset` without breaking audit history), and `created_at` (never raw profile names in prompts, never raw chat IDs in logs).
    - `pseudonymous_user_ref = HMAC_SHA256(PSEUDONYM_SALT, f"{per_user_salt}:{channel}:{raw_chat_id}")[:24]`.
    - `thread_id = f"{channel}:{pseudonymous_user_ref}"`.
    - On `/forget` (or `purge_runtime_data.py`): delete the user's `user_identity_vault` row (destroying `per_user_salt`), delete their customer profile, memory/drafts, and LangGraph checkpoint rows for `thread_id`. **Result:** `decision_audit_log` and `fact_ledger` retain their immutable `thread_id` and 100% valid SHA-256 chain, while it becomes computationally infeasible—even with `PSEUDONYM_SALT` and `raw_chat_id`—to re-link historical audit rows to that user!
  - **Question for Gemini 4 Neon:** Is there any subtle edge case in `user_identity_vault` (e.g., if `lookup_key` itself could be brute-forced on a compromised DB before `/forget`, or if `PSEUDONYM_SALT` defaults to empty in local dev, or if an active pending HITL card exists when the user runs `/forget`)? How should `/forget` handle an *in-flight* pending `OwnerApprovalCard`?

### Design 2 — Telegram Transport, Polling Lock & Windows Reload Guard (Phase A)
- **Thin async `httpx` client (`A2`):**
  - `TELEGRAM_MODE=polling` (default) calls `deleteWebhook(drop_pending_updates=False)` at lifespan startup before `getUpdates(timeout=25, allowed_updates=["message", "edited_message", "callback_query"])`.
  - **Duplicate poller guard (`uvicorn --reload` on Windows/Linux):** Acquire an OS-level non-blocking advisory lock (or SQLite lease row `poller_leases(instance_id, pid, heartbeat_at)` with TTL + startup `409 Conflict` exponential backoff + clean task cancellation on shutdown) so reload workers don't collide on `getUpdates`.
  - Per-chat `asyncio.Lock` (weak/bounded LRU lock dict per `chat_id`) + SQLite `telegram_update_dedup(update_id PRIMARY KEY)` claimed atomically *inside* processing or marked `failed` on crash?
    - **Wait — subtle question:** Today WhatsApp `claim_whatsapp_message` claims *before* processing, so if processing crashes mid-turn, a webhook retry is dropped! Should `telegram_update_dedup` use a 2-phase status (`in_progress` -> `done`, allowing safe retry or returning friendly error on crash) while keeping `429 retry_after` + 20 msgs/min sliding-window rate limit?
  - Global `logging.Filter` redacting `TELEGRAM_BOT_TOKEN` (and `bot<token>` URL segments) on root logger + `httpx`/`httpcore` set to `WARNING`.
  - Voice (`A3`): `getFile` -> stream bytes -> size/duration guard -> write/pass via `tempfile` only if needed and unlink in `finally` (close handle first for Windows), or keep strictly in-memory `bytes`! No audio retention on disk.
  - Commands: `/start` (with synthetic-data notice), `/help`, `/status`, `/reset` (rotates active draft/checkpoint without wiping audit), `/forget`, `/cancel` (-> `OWNER_ESCALATE`), plus owner-only `/pending`, `/today`, `/procurement`, `/digest_now`, `/followups_now`, `/pause`, `/resume`, and gated `/become_owner <DEMO_OWNER_CODE>` (only when `DEMO_MODE=true`).

### Design 3 — Dual Taxonomy, System 1 + Multi-Intent Routing Tension (Phase B)
- **Existing Runtime Paths vs. New Planner Phases:**
  - `FAST_INQUIRY` -> Planner Phase `INQUIRY`
  - `FULL_ORDER` -> Planner Phases `ORDER_BUILD` -> `SLOT_SELECT` -> `CONFIRM`
  - `OWNER_OPS` -> Bypasses customer planner (except `PlanPatch` on owner edit)
- **CRITICAL DESIGN TENSION WE SPOTTED (needs your sharpest critique):**
  - Today, `evaluate_routing_policy()` (`src/system1/policy.py`) runs *before* System 2 and short-circuits `OWNER_ESCALATE` if `intent in {"cancel_or_refund", "complaint_or_issue"}` or `p_requires_owner_escalation >= 0.55`.
  - **What happens on a compound multi-intent message (`B7`)?** Example: `"بدي صينيتين كنافة للجمعة، وقديش توصيل عبدون، والغي طلبية مبارح"` ("Order 2 kunafa trays for Friday, what's Abdoun delivery fee, and cancel yesterday's order").
  - If System 1 routes the *whole* message to `OWNER_ESCALATE`, the inquiry (`Abdoun fee`) and new order (`2 kunafa trays`) are never decomposed or handled! Conversely, if System 1 routes to the planner blindly, a *pure* complaint/cancel/allergy-safety question might lose deterministic fast safety gating!
  - **Proposed Resolution:**
    1. Keep System 1 as the **non-bypassable safety/escalation signal producer** (`allergy_flag`, `p_requires_owner_escalation`, `prediction_set`, `abstained`, `owner_ops_command`).
    2. **Compound / Multi-Intent Detector + Policy Update:**
       - `OWNER_OPS` requires `verified_owner == True` (sender matches configured owner chat ID / phone / demo owner session). A customer saying `"طلبيات اليوم"` is NOT routed to `OWNER_OPS`.
       - Pure `allergy_safety_question` (no order intent) or pure single-intent `cancel_or_refund` / `complaint_or_issue` -> `OWNER_ESCALATE` immediately.
       - Pure high-confidence single-intent `price_or_delivery_inquiry` (`max_prob >= 0.85`, `len(prediction_set) == 1`, `not allergy_flag`, single clause) -> `FAST_INQUIRY` (Phase `INQUIRY`, 3-step no-HITL fast path).
       - Everything else (orders, `S2_DISAMBIGUATE`, OR **compound multi-intent messages containing order/inquiry + cancel/allergy**) -> enters the **Agent Subgraph** with `sticky_allergy_flag` / `sticky_escalation_signals` attached!
       - Inside the Agent Subgraph, a deterministic/structured **Sub-Goal Decomposer** splits compound messages into typed sub-goals (`inquiry`, `order`, `cancel_request`, `complaint`, `out_of_scope`):
         - Read-only `inquiry` sub-goals execute in `INQUIRY` scope and populate the immediate conversational reply (grounded via `fact_ledger` + `B6`).
         - `order` sub-goals execute `ORDER_BUILD -> SLOT_SELECT` (with mandatory `price -> deposit -> slot -> BOM` skeleton).
         - `cancel_request` / `complaint` sub-goals attach an escalation section (`existing_order` lookup) onto **one combined `OwnerApprovalCard`** (so the owner reviews the whole customer turn atomically with clear sections—order proposal + cancel escalation—rather than spamming disjoint cards).
         - `out_of_scope` sub-goals add a polite in-persona redirect line.
  - **Question for Gemini 4 Neon:** Attack this! Should a compound `"order + cancel"` turn produce **one combined sectioned `OwnerApprovalCard`** or **separate per-subgoal cards**? What happens if the owner clicks `Approve` vs `Edit` vs `Reject` on a combined card (e.g., wants to confirm the new order while rejecting the refund, or vice versa)? Should a combined card have clear semantics or should compound `order + cancel` split into independent cards / explicit per-section owner actions?

### Design 4 — Planner Execution Model & Phase-Scoped Tool Surface (Phase B: `B1`–`B5`, `B12`, `B13`)
- **Live SDK Check Result:** `gemini-3.5-flash-lite` accepts `tools=[...]` + `automatic_function_calling=disable` + `response_mime_type="application/json"` + `response_schema`, returning `FunctionCall` parts when invoking tools.
- **Architectural Choice: Two-Step Structured Plan vs. Native Function-Calling Loop (`Section 4`):**
  - If Gemini emits `FunctionCall` parts one turn at a time, that acts like ReAct unless batched—and makes `PlanValidator` (`depends_on` ordering, mandatory skeleton, `PhaseToolMap` shape checks) harder to enforce *before* execution starts.
  - **Proposed Choice:** Use **Structured Plan Generation** (`response_schema=PlannerOutput` with `temperature=0.0`, `seed=42`) where `system_policy` embeds the JSON schemas of **only the phase-scoped `PhaseToolMap` tools** for the active sub-goals' union phase!
    - The planner emits a complete `Plan(goal, sub_goals, steps[{id, tool, args, why, depends_on}], clarifying_question, risk_flags, proposed_actions)`.
    - `PlanValidator` validates: (a) all `tool` names exist in the current phase's `allowed_tools` (never write tools, never out-of-phase tools), (b) Pydantic args schemas match, (c) `depends_on` forms a DAG with no cycles, (d) phase-shape rules hold (e.g., `INQUIRY` forbids `price_order`; `ORDER_BUILD` enforces `price_order` before `check_bom`), (e) `proposed_actions` only reference valid write action types (`upsert_order`, `book_oven_slot`, `deduct_inventory_bom`, `generate_invoice`, `send_order_confirmation`, `cancel_order`, `record_procurement`).
    - On `PlanValidator` failure: **1 retry** feeding the deterministic validation error back to the planner; on second failure: escalate/deterministic fallback (`B10`).
    - **Executor runs the validated DAG:**
      - Independent steps (whose `depends_on` are satisfied) execute concurrently via `asyncio.gather` inside the single executor.
      - Every tool call passes its per-tool `GuardChain` (`B13`) and writes structured provenance into `fact_ledger` (`B14`).
      - **Autonomous Replanning (`<= AGENT_MAX_REPLANS = 2`):** If `check_oven_availability` fails -> phase deterministically transitions `ORDER_BUILD -> SLOT_SELECT`, and planner proposes nearest slots / split batch (`nearest_slots`); if `check_bom` reports shortage -> planner adds a `record_procurement` `ProposedAction` + flags shortage; if `match_menu` misses -> offers close catalog alternatives.
      - **Mandatory Completeness Gate (`B5`):** Before entering HITL, executor deterministically verifies `price_order`, deposit calculation, `check_oven_availability`, and `check_bom` rows all exist in `fact_ledger` for the current `plan_id`. If any mandatory step is missing, executor runs it deterministically under executor authority (passing `GuardChain` + logging).
- **Question for Gemini 4 Neon:** Could `gemini-3.5-flash-lite` struggle to emit complex multi-step `steps[].args` inside a single nested `response_schema` compared to Gemini native `FunctionDeclaration` calls? Should we also expose `tools` declarations with `tool_config=ANY/AUTO` in a bounded multi-turn plan-builder or keep pure `response_schema=PlannerOutput` (with strict Pydantic repair)? Verify the exact tradeoffs for Arabic/Levantine accuracy and F7 containment!

### Design 5 — Two-Node HITL + `PlanPatch` Edit Loop (`A4` + `B16` + `AGENTS.md`)
- **The Tension:** `AGENTS.md` mandates `dispatch_approval_card_node` -> `await_owner_decision_node` (`interrupt()`) -> `execute_approved_writes_node` / `handle_rejected_node`. Meanwhile, `A4`/`B16` require Telegram ForceReply edits to produce a `PlanPatch` (`set_quantity`, `remove_step`, `add_step`), recompute everything via the deterministic engine, mark the old card `superseded`, and dispatch a **new card version** for approval!
- **Proposed Resolution:**
  1. Key `hitl_dispatch_guard` by `approval_id` (unique per card version: `APR-{run_id[:8]}-v{card_version}`), while tracking `run_id` + `card_version` + `supersedes_approval_id`.
  2. When owner resumes with `action == "edit"`:
     - If `patch_text` / `PlanPatch` is supplied (Telegram ForceReply or Console patch): route `await_owner_decision_node` -> **`apply_plan_patch_node`**, which parses/validates `PlanPatch` (rejects removing mandatory steps or referencing write tools), runs `PlanValidator` + completeness gate + deterministic engine under a **new `plan_id` and `card_version += 1`**, marks the old `approval_id` as `superseded` in `hitl_dispatch_guard` (`fact_ledger` ties facts to the new `plan_id` so old facts cannot ground new replies!), and loops back to **`dispatch_approval_card_node` -> `await_owner_decision_node` (`interrupt()`)**!
     - What about direct numeric console edits (`edited_total_jod`, `edited_slot_start` without changing items)? Either convert them into explicit `PlanPatch` / owner-override card version requiring one confirmation OR explicitly record in `DECISIONS.md` why direct structured overrides validate slot availability first (`OvenScheduler`) before committing or re-carding.
- **Question for Gemini 4 Neon:** Should **all** edits (both Telegram ForceReply `PlanPatch` and Console inline edits) loop through `recompute + new card version + interrupt()` so zero unconfirmed recalculated numbers ever execute, OR would breaking existing `test_path2_hitl_edit_and_reject_branches` (which expects a single `resume_hitl(edit)` to finish immediately) break backward compatibility? How should we handle existing test compatibility vs `A4`/`B16`?

### Design 6 — Numeric Grounding (`B6`), Provenance (`B17`), Dry-Run + Effects Table + Replay (`B15`, `D3`, `D7`)
- **Content Provenance (`B17`):** Construct planner & responder prompts strictly as typed `ContextBlock(role: Literal["system_policy", "user_input", "tool_result", "memory"], source, content)` rendered with randomized/escaped boundary markers (escaping any matching closing tags in untrusted data) so neither tool results (e.g., poisoned menu row) nor STT transcripts nor profile names can forge `system_policy`.
- **Numeric Grounding Verifier (`B6`):**
  - Every generated customer reply is checked against `fact_ledger` rows for the **active `plan_id`** (facts from superseded plans are rejected!).
  - **Hard problem to solve cleanly:** An Arabic reply naturally contains non-ledger numbers or words (`"خلال ساعة"`, `"خيارين"`, `"15 دقيقة"`, `"مخبزنا مفتوح من 8 الصبح"` vs `"35.5 دينار"`, `"2 صواني"`, `"الساعة 18:00"`). Conversely, a hallucinated price `"مجموعك 10 دنانير"` or written-out `"عشرين دينار"` must be caught!
  - **Proposed approach:** Normalize Arabic-Indic digits (`٠-٩` -> `0-9`) + Arabic number words (`واحد`..`مية`/`نص`/`ربع`), classify numeric spans by semantic context (currency `دينار/جنيه/قرش/JOD`, quantity/unit `صينية/كيلو/حبة/نفر/شخص`, clock time `الساعة/HH:MM`, date `YYYY-MM-DD/يوم`), and require every currency amount, item quantity, slot time, and date in the reply to match a `fact_ledger` value for `plan_id` (plus catalog/schedule bounds). On mismatch: 1 regeneration with explicit discrepancy feedback -> deterministic template fallback.
- **Dry-Run (`B15`) + Crash-Safe Effects (`D3`, `D7`) Subtle Race Bug Prevented:**
  - Suppose `execute_approved_writes_node` starts:
    1. Runs `dry_run`: checks `/pause` kill switch, `approval_id` status in CAS, `GuardChain`, re-checks `check_oven_availability` + `read_inventory`, renders PDF in memory.
    2. Commits Effect 1 (`upsert_order`), Effect 2 (`book_oven_slot`), Effect 3 (`deduct_inventory_bom`), crashes before Effect 4 (`generate_invoice`) / Effect 5 (`send_telegram`).
    3. On restart (`D7`), `AsyncSqliteSaver` replays `execute_approved_writes_node`!
    4. **CRITICAL SUBTLETY:** If step 1 (`dry_run`) re-runs `check_oven_availability` blindly on replay *after* Effect 2 (`book_oven_slot`) already booked this very order's oven slot in the previous run, `dry_run` could misread the slot as now occupied by itself!
    5. **Fix:** `effects` table tracks `(approval_id, effect_key)` (`order_upsert`, `oven_booking`, `bom_deduction`, `invoice_pdf`, `customer_notify`, `customer_invoice_send`). On replay, `dry_run` only re-checks preconditions for effects whose status is NOT yet `committed` (and excludes `order_id == current_order_id` when checking oven overlap!). Also, if `oven_booking` or `bom_deduction` fails at commit time due to a concurrent customer race, execute bounded compensation for already-committed effects of *this* `approval_id` (e.g., mark order `needs_reschedule`, never silently leave half-committed state) and alert the owner!
- **Question for Gemini 4 Neon:** Are there any ordering bugs in the commit sequence (`upsert_order` -> `deduct_inventory_bom` -> `book_oven_slot` -> `generate_invoice` -> `send_customer_confirmation` -> `send_invoice_pdf` -> `read_back_verification`)? What is the optimal commit order from easiest-to-compensate to hardest-to-compensate (irreversible external Telegram message)?

### Design 7 — Proactive Scheduler (`C1`), Compaction (`D5`), Watchdog (`B18`), Evals (`F7`, `F9`)
- **Scheduler (`C1`):** `asyncio` background task inside FastAPI lifespan (respecting `/pause` and `Asia/Amman` clock, plus instant owner triggers `/digest_now`, `/followups_now`). Uses dedicated synthetic threads (`scheduler:daily_digest:YYYY-MM-DD`, `scheduler:deposit:{order_id}`, `scheduler:low_stock:{ing_id}:{date}`) and creates Owner HITL cards through the exact same `dispatch_approval_card` + `effects` pipeline.
- **Lossless Compaction (`D5`):** Keeps last `N=6` turns verbatim; compresses older raw tool JSONs into compact references `{fact_key, value, ledger_id}`; strips timestamps/debug payloads from LLM prompt; evicts oldest non-active turns to durable SQLite checkpoints with deterministic extractive summary (`active_items`, `active_zone`, `active_slot`, `constraints`, `last_decision`).
- **Watchdog (`B18`):** Deterministic tracker enforcing `AGENT_MAX_STEPS=10`, `AGENT_MAX_REPLANS=2`, `AGENT_MAX_WALL_SEC=25`, `AGENT_MAX_TOKENS=24000`, `AGENT_MAX_COST_USD=0.05`, plus per-thread `6 plans/min` rate limit (`D6`). Emits `watchdog_stop` / `planner_stuck` and escalates to owner. `/pause` gates `execute_approved_writes` and scheduler dispatches while keeping read inquiries & pending cards safe.

---

## 4. Specific Questions & Attack Vectors for Gemini 4 Neon

Please review the above and answer explicitly across these 8 points:

1. **Trust-Boundary Attack:** Can an attacker in customer text, voice transcript, Telegram profile name, or a poisoned catalog/DB row bypass `PlanValidator`, `PhaseToolMap`, `GuardChain`, or `fact_ledger` to cause (a) an unapproved external side effect, (b) a misleading numeric claim in a conversational reply, or (c) unauthorized internal data leakage (e.g., triggering `OWNER_OPS` or reading another customer's `target_order_id`)? Give concrete exploit scenarios if any hole remains.
2. **Compound / Multi-Intent & Card Semantics:** For multi-intent messages (`"order X + inquire Y + cancel Z"`), should we use **one combined sectioned HITL card** or **per-action sub-cards**? How should partial owner approval/rejection work cleanly without exploding complexity?
3. **Structured `Plan` JSON vs. Native Gemini Tool Calling:** Given `gemini-3.5-flash-lite` supports `tools + automatic_function_calling=disable + response_schema`, which exact planner loop (single-shot structured `Plan` JSON vs. turn-bounded `FunctionCall` proposal batches) is more reliable for Arabic/Levantine dialect orders and strict `PhaseToolMap`/`depends_on` containment?
4. **HITL Edit Loop & Backward Compatibility:** How should we reconcile `A4`/`B16` (`PlanPatch` -> recompute -> new card version -> re-interrupt) with existing console edit semantics and tests (`test_path2_hitl_edit_and_reject_branches`)?
5. **Commit Ordering & Compensation (`D3` / `B8` / `B15`):** Audit our commit order, replay-safe `dry_run` logic, and compensation strategy for partial failures across Google Sheets, Google Calendar, SQLite BOM, PDF generation, and Telegram delivery.
6. **Numeric Grounding Algorithm (`B6`):** Identify failure modes (false positives on normal Arabic prose numbers vs. false negatives on spelled-out prices/quantities/times) and provide a tightened deterministic verification algorithm.
7. **Cryptographic `/forget` (`A6`):** Audit the `user_identity_vault` + `per_user_salt` design for edge cases (active pending approvals, salt backup leaks, timing/correlation, `PSEUDONYM_SALT` empty fallback).
8. **Blind Spots & Simplifications:** What are the top 3 hidden failure modes (especially Windows asyncio/SQLite locks, `uvicorn --reload` double pollers, `gemini-3.5-flash-lite` `503` storms, or judge cold-start traps) we haven't thought of yet, and where can we simplify without cutting required scope?
