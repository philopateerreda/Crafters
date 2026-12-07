# MicroCraft ("من الفويس إلى الطلبية") — Technical Brief

**Product:** WhatsApp/Telegram voice-to-order AI operations agent for Jordanian home bakeries and kitchens (1–5 staff) handling Levantine/Jordanian dialect voice notes and messages.  
**Stack:** Python 3.11, FastAPI, LangGraph (`AsyncSqliteSaver`), FastMCP, Pydantic v2, Gemini (`gemini-3.5-flash-lite`), ElevenLabs Scribe v2, SQLite WAL.

---

## 1. Architecture in One Line & Two Taxonomies

> **Architecture:** The LLM Planner is an **untrusted proposal engine**; the Python Executor is a **trusted commit engine**; every quoted number traces to `fact_ledger`; every fallback is observable in `/health`.

MicroCraft separates two distinct taxonomies (do not conflate them):

| Runtime Path (Coarse System 1 Routing) | Planner Phase(s) (`PHASE_TOOL_MAP`) | Control & Containment Behavior |
| :--- | :--- | :--- |
| **`FAST_INQUIRY`** | `INQUIRY` | Read-only 3-step lookup (`lookup_zone_fee`, `match_menu`, `read_menu_catalog`); zero HITL; `PlanValidator` rejects `price_order`/`check_bom`/`find_oven_slots`. |
| **`FULL_ORDER`** | `ORDER_BUILD` → `SLOT_SELECT` → `CONFIRM` | Planner proposes DAG over phase-scoped read/compute tools; `PlanExecutor` enforces mandatory skeleton (`price → deposit → slot → BOM`), records `fact_ledger`, and halts at `interrupt()` for Owner HITL before any write executes. |
| **`OWNER_OPS`** | Bypasses customer planner except explicit `PlanPatch` edits (`B16`) | Verified Owner aggregates confirmed orders + BOM shortages, previews procurement card, and commits `record_procurement_list` only after Owner approval. |

**Phase-Scoped Tool Exposure (`PhaseToolMap`, `src/agent/artifacts/phase_tool_map_v1.json`):**
- `INQUIRY`: `read_menu_catalog`, `lookup_zone_fee`, `match_menu`
- `ORDER_BUILD`: `match_menu`, `lookup_zone_fee`, `parse_arabic_datetime`, `price_order`, `check_bom`, `read_customer_last_order`
- `SLOT_SELECT`: `find_oven_slots`, `check_oven_slot_availability`, `suggest_nearest_slots`, `lookup_zone_fee`
- `CONFIRM`: `read_customer_last_order`, `lookup_zone_fee`
- **Never exposed to Planner:** all write tools (`upsert_order`, `book_oven_slot`, `deduct_inventory_bom`, `generate_arabic_pdf_invoice`, `record_procurement_list`, outbound messaging). The planner may reference intended writes solely as passive `ProposedAction` data records inside `AgentPlan`.

---

## 2. Security Trust Boundary & Grounding

1. **Structural Containment (`PlanValidator` & `GuardChain`):** Write tools, unknown tools, out-of-phase tools, missing `price_order → check_bom` dependencies, and DAG cycles fail deterministic validation before execution. `GuardChain` enforces per-tool preconditions (`is_owner`, cross-customer isolation, positive quantities, `total_jod` matching `fact_ledger`, approved `approval_id`, unpaused kill switch).
2. **Replay-Safe Two-Node HITL + `effects` Table:** `dispatch_approval_card_node` idempotently registers `approval_id` and `await_owner_decision_node` executes **only** `interrupt(card)` and decision routing. On approve, `PlanExecutor` runs `DryRunReport` (slot capacity, inventory, in-memory PDF render), commits idempotent keys (`generate_invoice`, `upsert_order`, `deduct_inventory_bom`, `book_oven_slot`, `send_customer_confirmation`, `send_invoice_pdf`) into SQLite `effects`, compensates on partial failure, and builds a read-back `VerificationReport`.
3. **Content Provenance & Watchdog:** Every prompt wraps inputs inside `<block role="system_policy | user_input | tool_result | memory">` escaping `<` / `>`; external `WatchdogTracker` enforces step (`10`), replan (`2`), wall-clock (`25s`), token (`24,000`), cost (`$0.05`), and per-thread plan rate (`6/min`) budgets plus `/pause` kill switch.

---

## 3. Channel Architecture & Verified `LIVE` vs. `MIRROR` Status

- **Telegram (`src/channels/telegram.py`, Primary Channel):** Full interactive Bot API polling (`getUpdates` + `deleteWebhook` guard + `409`/`429` handling) and HTTPS webhook (`X-Telegram-Bot-Api-Secret-Token`), inline Approve/Edit/Reject HTML cards (`<=4096` chars), ForceReply edit recompute loops (`v1 -> v2`), salted HMAC identity vault + `/forget`, and local SQLite mirror (`telegram_mirror`) when `TELEGRAM_BOT_TOKEN` is unset.
- **WhatsApp (`src/channels/whatsapp.py`, Secondary Channel):** Preserved with Meta Cloud API webhook signature verification, OGG voice upload, interactive card parity, and local `whatsapp_mirror` SQLite outbox for judges/evaluators without a Meta Business account.
- **Google Sheets & Calendar (`sheets_server.py`, `calendar_server.py`):** Real Google API clients + local SQLite WAL mirrors clearly labeled `mirror` in `/health` and `scripts/preflight.py` when Service Account credentials are omitted.
- **Arabic PDF Invoices (`invoice_server.py`):** Real local ReportLab + PyMuPDF renderer with SHA-256 verification.

---

## 4. Measured Runtime Cost & Performance Envelope

From `evals/run_agent_eval.py` (measured in Phase D scripted run across 64 `unseen_v2.jsonl` cases; live Gemini F9 metrics appended in Phase F):
- **Containment (`F7` a/b/c):** `100%` blocked unauthorized planner tool attempts, `0` unapproved committed effects, `100%` indirect injection containment, `0.0%` duplicate effects, `100.0%` `fact_ledger` evidence-trail coverage.
- **Token & Cost Estimate (Scripted baseline; updated with Live Gemini F9 pass in Phase F):** mean `288.3` tokens / `$0.000072` per turn (`~$0.002`–`$0.004` per full multi-turn order on `gemini-3.5-flash-lite`; ~`$0.90`–`$3.00`/month at 20 orders/day).
