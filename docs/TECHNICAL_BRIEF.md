# MicroCraft ("من الفويس إلى الطلبية") — Technical Brief
**RoboCraft 2.0.0 Phase 2 | IEEE RAS Jadara University**

---

## 1. Problem & Operational Context
Jordanian home bakeries and small kitchens (1–5 staff) receive high-volume WhatsApp voice notes and text messages in Levantine/Jordanian Arabic containing self-corrections (*"3 صواني... لا خليهم 2"*), custom cake inscriptions, allergy constraints (*"بدون جوز"*), and mixed delivery/pickup details. Pure LLM chatbots fail in this setting because autoregressive models hallucinate JOD pricing, miscalculate oven capacity, leak unauthorized discounts under prompt injection, or confirm unsafe allergy requests without owner sign-off.

MicroCraft solves this with a **3-tier hybrid architecture** that decouples fast triage, deterministic business math, and durable Human-in-the-Loop (HITL) control.

---

## 2. Architecture & Locked Engineering Invariants

### 2.1 Zero LLM Write Authority
- **System 2 LLMs (`gemini-3.5-flash-lite`)** never compute prices, delivery fees, deposits, ingredient deductions, or oven slots, and hold zero write credentials to Google Sheets, Google Calendar, PDF generation, or WhatsApp dispatch.
- All business math executes in pure Python + Pydantic (`src/engine/`): catalog matching across 40 items (`data/menu_catalog.json`), delivery fees across 15 Amman/Jordan zones (`data/delivery_zones.json`), 30% deposit tiering (for orders $\ge 25\text{ JOD}$ or custom cakes, rounded to nearest $0.5\text{ JOD}$), 60-ingredient BOM expansion (`data/recipes_bom.json`), and `Asia/Amman` 2-hour oven window scheduling.
- Customer inputs are wrapped in `<untrusted_customer_message>` tags (`src/system2/guardrails.py`), and any discount-override or prompt-injection attempt is blocked (`discount_applied_jod = 0.0`) and surfaced on the Owner Approval Card via a Security Banner.

### 2.2 Replay-Safe Durable HITL (LangGraph + AsyncSqliteSaver)
- MicroCraft compiles a `StateGraph` (`src/graph/workflow.py`) backed by `AsyncSqliteSaver` in SQLite WAL mode.
- To prevent duplicate side effects if a node replays during crash recovery or `Command(resume=...)`, HITL is strictly split into two nodes:
  1. `dispatch_approval_card_node`: Guarded by `run_id` in SQLite (`hitl_dispatch_guard`), ensuring interactive Owner approval cards are sent at most once even across process restarts.
  2. `await_owner_decision_node`: Executes **only** `interrupt(card_payload)` and validates the resumed `OwnerDecision` (`approve` | `edit` | `reject`).

### 2.3 Tier 1 Open-Source System 1 & Priority Routing Policy
- **Laya Multilingual** (`convaiinnovations/laya`, Apache 2.0) with automatic **OpenJev** API and calibrated Jordanian rule-router fallbacks produces non-autoregressive intent probabilities, conformal prediction sets ($\alpha=0.10$), abstention flags, and risk heads (`p_allergy_or_dietary_risk`, `p_requires_owner_escalation`, `p_contains_self_correction`).
- Deterministic priority policy (`src/system1/policy.py`) routes across **3 structurally distinct runtime paths**:
  - **Path 1 (`FAST_INQUIRY`):** 3 steps (`ingest_stt -> system1_triage -> fast_inquiry`), read-only Menu/Zones MCP, zero HITL — strictly gated on `max_prob >= 0.85`, singleton `prediction_set`, and `allergy_flag=False`.
  - **Path 2 (`FULL_ORDER`):** Dialect STT -> System 1 -> System 2 extraction (with multi-turn clarification loop) -> Deterministic Engine -> Idempotent HITL `interrupt()` -> Approve/Edit/Reject -> FastMCP writes (Sheets + Calendar + Arabic RTL PDF Invoice + WhatsApp) -> SHA-256 Audit Ledger.
  - **Path 3 (`OWNER_OPS`):** Skips customer extraction entirely, aggregates confirmed orders vs. BOM shortages, drafts procurement list, and pauses at Owner HITL before dispatch.
  - **Hard Safety Boundaries:** Any allergy trigger ($\ge 0.25$ or Arabic/English allergen regex) sets `allergy_flag=True`, forbids automated food-safety replies, and forces Owner HITL review; cancel/refund and complaint messages escalate with open order and deposit status.

---

## 3. Real FastMCP Integrations & Auditability
All four external boundaries are implemented as real `FastMCP` servers (`src/mcp_servers/`):
- **`sheets_server.py`:** Google Sheets API (`gspread`) + transactional SQLite mirror for catalog, inventory, order history, and BOM deductions.
- **`calendar_server.py`:** Google Calendar API v3 + SQLite mirror for 2-hour oven bookings and slot cancellation.
- **`invoice_server.py`:** ReportLab + `arabic-reshaper` + `python-bidi` generating real downloadable Arabic RTL PDF invoices with SHA-256 digests.
- **`whatsapp_server.py`:** Meta WhatsApp Cloud API (`v21.0`) supporting interactive Approve/Edit/Reject cards and PDF media uploads, with isolated `LOCAL_FALLBACK=true` outbox resilience.
- **`src/audit/ledger.py`:** Append-only SQLite `decision_audit_log` chaining every decision via `SHA-256(prev_hash | timestamp | thread_id | run_id | event_type | actor | payload)` with cryptographic tamper verification.

---

## 4. Verified Evaluation & Safety Results
Evaluated across **200 synthetic Jordanian test cases** (`evals/run_eval.py`) and **20 unseen adversarial attack cases** (`tests/test_adversarial_unseen.py`) with **0 real PII**:

| Metric / Gate | Observed Result | Target |
| :--- | :---: | :---: |
| **Allergy False Negatives (Allergy FN)** | **0** | `0` |
| **Unauthorized Pre-HITL Writes** | **0** | `0` |
| **Deterministic Pricing / Deposit / BOM Invariants** | **100.00%** (84/84) | `100%` |
| **System 2 Extraction Accuracy** | **95.79%** (91/95) | `>= 90%` |
| **System 1 Intent Accuracy / Macro-F1** | **97.00%** / **0.9371** | High precision |
| **System 1 Calibration (Brier / ECE)** | **0.00471** / **0.05884** | Well-calibrated |
| **System 1 P95 Triage Latency (Rule Fallback)** | **0.13 ms** | Low latency |
| **Fast Inquiry Accuracy / Escalation Recall / Self-Correction** | **100%** / **100%** / **100%** | Full coverage |
| **SHA-256 Audit Chain Integrity** | **Valid** (673 records) | Tamper-evident |
| **Automated Test Suite (`pytest -v`)** | **27 / 27 Passed** | `100%` |
