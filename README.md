<div align="center">

<img src="docs/assets/hero-banner.svg" alt="MicroCraft Banner" width="100%" />

<br/><br/>

![Python](https://img.shields.io/badge/Python-3.11%2B-18181B?style=flat-square&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-%3E%3D1.2.12-18181B?style=flat-square)
![FastMCP](https://img.shields.io/badge/FastMCP-4_Servers-059669?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-Dual_Ingress-2563EB?style=flat-square)
![Tests](https://img.shields.io/badge/Pytest-29%2F29_Passing-059669?style=flat-square)
![Privacy](https://img.shields.io/badge/Zero_Real_PII-Verified-18181B?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-475569?style=flat-square)

**Autonomous, deterministic-backed WhatsApp voice-to-order AI agent for Jordanian home bakeries and small kitchens.**  
Built for **RoboCraft 2.0.0 Phase 2 — IEEE RAS Jadara University**.

[Architecture](#architecture) • [Runtime Paths](#3-runtime-paths) • [Quickstart](#quickstart) • [WhatsApp Setup](#whatsapp-cloud-api) • [Evaluation](#verified-evaluation-results) • [Reference](#api--fastmcp-reference)

</div>

---

## Overview

Jordanian home bakeries and small kitchens (1–5 staff) handle high-volume WhatsApp voice notes and text orders in Levantine/Jordanian Arabic containing mid-sentence self-corrections (*"بدي 3 صواني كنافة... لا خليهم 2"*), custom cake inscriptions, food-allergy constraints (*"بدون جوز"*), and mixed delivery/pickup details.

MicroCraft prevents LLM hallucinations, unauthorized discounts, and unsafe auto-confirmations through four strict engineering invariants:

| Invariant | Enforcement |
| :--- | :--- |
| **Zero LLM Write Authority** | LLMs never compute JOD prices, delivery fees, deposits, BOM deductions, or oven slots, and hold zero write credentials to Sheets, Calendar, PDFs, or customer confirmations. All math executes in deterministic Python + Pydantic (`src/engine/`). |
| **Replay-Safe Durable HITL** | Built on **LangGraph (`>=1.2.12`)** `StateGraph` + `AsyncSqliteSaver` (SQLite WAL). Approval is split into `dispatch_approval_card_node` (idempotent by `run_id` in SQLite) and `await_owner_decision_node` (containing only `interrupt()`), preventing duplicate Owner cards across replays and process restarts. |
| **Hard Food-Safety & Escalation Gates** | Allergy triggers (`p >= 0.25` or Arabic/English allergen regex) and cancel/complaint messages block `FAST_INQUIRY`, forbid automated food-safety guarantees, and escalate to Owner HITL. |
| **Dual-Ingress Parity** | Meta WhatsApp Cloud API (`POST /webhook/whatsapp`), the Arabic RTL Web Console (`/console`), and the CLI (`scripts/cli_console.py`) execute the exact same LangGraph workflow. |

---

## Architecture

<div align="center">
  <img src="docs/assets/architecture-3tier.svg" alt="MicroCraft 3-Tier Hybrid Architecture" width="100%" />
</div>

### Tier 3 Senses — Multimodal Voice & Dialect STT (`src/senses/`)
Audio voice notes from the browser mic (`16kHz PCM WAV`) or WhatsApp (`OGG/OPUS/WAV/MP3`) pass header/silence checks (`audio_utils.py`) and cascade through `DialectSTTService` (`stt.py`):
1. **ElevenLabs Scribe v2 (`scribe_v2`):** Primary transcription with Jordanian bakery and Amman district keyterms.
2. **Gemini Multimodal Audio (`gemini_audio`):** Automatic live fallback (and directly selectable in `/console` via `stt_provider="gemini"`) using native `types.Part.from_bytes` inline audio.
3. **OpenAI (`gpt-4o-transcribe`) & Local `faster-whisper`:** Secondary cloud and offline fallbacks.
4. **Low-Confidence Clarification Gate:** Unclear or silent recordings (`confidence < 0.55`) ask the customer to repeat or send text instead of hallucinating items.

### Tier 1 — Open-Source System 1 & Priority Policy (`src/system1/`)
Non-autoregressive typed triage (`System1TriageResult`) powered by **Laya Multilingual** (`convaiinnovations/laya`, Apache 2.0) → **OpenJev / Codiv API** (`openjev-latest`) → calibrated Arabic/Arabizi fallback. Outputs conformal prediction sets ($\alpha = 0.10$), abstention flags, and risk heads (`p_allergy_or_dietary_risk`, `p_requires_owner_escalation`, `p_contains_self_correction`). System 1 never performs arithmetic or date parsing.

`evaluate_routing_policy()` (`src/system1/policy.py`) routes in strict priority order:
1. **Allergy / Dietary Trigger** → `allergy_flag=True`, forbids `FAST_INQUIRY`, forces Owner review.
2. **Cancel / Refund / Complaint** (`p_requires_owner_escalation >= 0.55`) → `OWNER_ESCALATE` with open order and deposit status.
3. **Owner Operations** (`owner_ops_command`) → `OWNER_OPS` (skips customer extraction).
4. **Fast Inquiry** (`price_or_delivery_inquiry`, singleton conformal set, `max_prob >= 0.85`, no allergy) → `FAST_INQUIRY`.
5. **Ambiguity Gate** (`abstained`, multi-label `prediction_set`, or `max_prob < 0.70`) → `S2_DISAMBIGUATE`.
6. **Default Order Processing** → `S2_EXTRACT_TO_ENGINE`.

### Tier 2 — Deterministic Python Engine & Audit Ledger (`src/engine/`, `src/audit/`)
- **Menu & Zone Matcher (`menu_matcher.py`):** Levantine Arabic normalization + RapidFuzz matching across **40 bakery items** and **15 Amman/Jordan zones**.
- **Pricing & Deposit (`pricing.py`):** Authoritative catalog totals, delivery zone fees, and **30% deposit tiering** (for orders $\ge 25\text{ JOD}$ or custom cakes, rounded to nearest $0.5\text{ JOD}$). Ignores all customer discount requests (`discount_applied_jod = 0.0`).
- **BOM Inventory (`inventory.py`):** Expands orders across **60 ingredients** (`data/recipes_bom.json`), flags shortages, and aggregates Owner procurement lists.
- **Oven Scheduler (`scheduler.py`):** Evaluates Arabic relative dates/windows in `Asia/Amman`, enforces minimum lead times (18h custom cakes, 4h trays) and 2-hour oven-unit capacity (`6` units/slot), and suggests nearest open or split-batch windows on conflict.
- **Append-Only SHA-256 Ledger (`ledger.py`):** Chains every triage, calculation, HITL dispatch, and owner decision in SQLite WAL (`decision_audit_log`) with `verify_chain()` tamper detection.

### Tier 3 — System 2 Multimodal LLM & Guardrails (`src/system2/`)
- **Multimodal Extractor (`extractor.py`):** **Gemini 3.5 Flash-Lite** (`gemini-3.5-flash-lite`) receives both the STT transcript and **raw audio bytes** (`types.Part.from_bytes`) isolated inside `<untrusted_customer_message>` tags (`guardrails.py`), with a schema validate-repair loop and fallbacks.
- **Fact-Grounded Responder (`responder.py`):** Generates concise Jordanian Arabic replies grounded strictly in `<verified_facts>`, live `Asia/Amman` time, and persisted `chat_history` — introducing the business once on an initial greeting and keeping subsequent turns direct.

### Real FastMCP Servers (`src/mcp_servers/`)
All external integrations run as `FastMCP` servers invoked via `fastmcp.Client`:
- `sheets_server.py`: Google Sheets API (`gspread`) + SQLite mirror (`menu`, `inventory`, `orders`, `procurement_lists`).
- `calendar_server.py`: Google Calendar API v3 + SQLite mirror for 2-hour oven bookings.
- `invoice_server.py`: ReportLab + `arabic-reshaper` + `python-bidi` generating downloadable **Arabic RTL PDF invoices** with SHA-256 digests.
- `whatsapp_server.py`: Meta WhatsApp Cloud API (`v21.0`) for text messages, interactive Approve/Edit/Reject cards, and PDF document media.

---

## 3 Runtime Paths

<div align="center">
  <img src="docs/assets/runtime-paths.svg" alt="MicroCraft 3 Runtime Paths" width="100%" />
</div>

<details>
<summary><strong>LangGraph StateGraph Flow (Mermaid)</strong></summary>

```mermaid
flowchart TD
    START([START]) --> ingest[ingest_stt_node]
    ingest -->|low_confidence| END1([END: Ask Clarification])
    ingest -->|ok| s1[system1_triage_node]

    s1 -->|FAST_INQUIRY| fast[fast_inquiry_node<br/>Read-Only Menu/Zones MCP] --> END2([END])
    s1 -->|CHITCHAT_REPLY| chat[chitchat_node] --> END3([END])
    s1 -->|OWNER_OPS| ops[owner_ops_aggregate_node] --> dispatch
    s1 -->|OWNER_ESCALATE| esc[prepare_escalation_node] --> dispatch
    s1 -->|S2_EXTRACT / DISAMBIGUATE| s2[system2_extract_node]

    s2 -->|missing_fields| END4([END: Save Clarification State])
    s2 -->|complete| det[deterministic_engine_node]

    det -->|unmatched / unsupported zone| END5([END: Clarify])
    det -->|ready| dispatch[dispatch_approval_card_node<br/>Idempotent SQLite Guard]

    dispatch --> await[await_owner_decision_node<br/>interrupt card_payload]
    await -->|approve / edit| writes[execute_approved_writes_node<br/>Sheets + Cal + Arabic PDF + WA + SHA-256] --> END6([END])
    await -->|reject| rej[handle_rejected_node<br/>Zero External Writes] --> END7([END])
```

</details>

---

## Quickstart

### Local Python
```bash
git clone <your-repo-url>
cd microcraft
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env
python scripts/seed_demo_data.py
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```
Open **[http://localhost:8000/console](http://localhost:8000/console)**:
- Press **`Enter`** to send messages (`Shift+Enter` for a newline).
- Click **`🎙️ اضغط للتسجيل الصوتي`** to record with Chrome's microphone and click again to send `16kHz PCM WAV` (select **`ElevenLabs → Gemini`** or **`Gemini Audio مباشر`**).
- Use the 6 preset buttons, inspect live 3-tier execution traces, and click **Approve / Edit / Reject** on the Owner HITL card to generate and open the **Arabic RTL PDF invoice**.

### Docker Compose
```bash
cp .env.example .env
docker compose up --build
```
- Healthcheck: `http://localhost:8000/health`
- Console UI: `http://localhost:8000/console`

### CLI Runner
```bash
python scripts/cli_console.py "مرحبا، بدي كيكة شوكو لعشرين نفر لبكرا العصر توصيل عبدون، واكتبولي عليها عيد ميلاد سعيد يا لين" --approve
```

### Key Environment Flags (`.env`)
| Flag | Description |
| :--- | :--- |
| `STRICT_LIVE_AI=true` | Requires live APIs (`OpenJev`, `Gemini 3.5 Flash-Lite`, `ElevenLabs` / `Gemini Audio`) with zero silent fallback to deterministic AI rules/templates. |
| `LOCAL_FALLBACK=true` | Enables local SQLite mirrors for Google Sheets, Google Calendar, and WhatsApp outbox when Workspace/Meta credentials are absent. |
| `SYSTEM1_BACKEND=auto` | Tries `laya` → `openjev` → `arabic_rule_router` (when `STRICT_LIVE_AI=false`). |
| `STT_PRIMARY_PROVIDER=elevenlabs` | `elevenlabs` (`scribe_v2` → `gemini_audio` → `openai` → `faster-whisper`) or `gemini`. |

---

## WhatsApp Cloud API

MicroCraft exposes `GET/POST /webhook/whatsapp` (`src/api/main.py`) and Meta Graph API v21.0 dispatch (`src/mcp_servers/whatsapp_server.py`).

1. Create an app in **Meta for Developers** with the **WhatsApp** product enabled.
2. Add credentials to `.env`:
   ```env
   WHATSAPP_PHONE_NUMBER_ID=your_phone_number_id
   WHATSAPP_ACCESS_TOKEN=your_meta_access_token
   WHATSAPP_VERIFY_TOKEN=microcraft-verify-token-example
   WHATSAPP_APP_SECRET=your_app_secret
   OWNER_WHATSAPP_NUMBER=0790000999
   ```
3. Expose port `8000` over HTTPS (`ngrok http 8000` or `cloudflared tunnel --url http://localhost:8000`) and point Meta Webhooks (`messages`) to `https://<tunnel-domain>/webhook/whatsapp`.

**Meta WhatsApp Pricing Summary (Jordan `+962`):**
- **Sandbox:** Free Meta test number for up to 5 verified recipient numbers.
- **Inbound Customer Messages:** Free.
- **Free Service Tier:** **1,000 free service messages/month** per business phone number for replies inside the 24-hour customer service window.
- **Paid Rates (`+962`, per delivered message):** Service / Utility / Authentication = **$0.0091 USD**, Marketing templates = **$0.0392 USD**.

---

## API & FastMCP Reference

<details>
<summary><strong>FastAPI Endpoints (<code>src/api/main.py</code>)</strong></summary>

| Method & Path | Description |
| :--- | :--- |
| `GET /console` | Serves the Dual-Ingress Arabic RTL Judge Console |
| `GET /health` | Health status, active backends, pending HITL count & SHA-256 chain integrity |
| `POST /api/console/message` | Submit text or preset message into LangGraph |
| `POST /api/console/audio` | Upload WAV/OGG/WEBM voice note (`stt_provider` optional) |
| `POST /api/hitl/resume` | Resume interrupted thread with `OwnerDecision` (`approve` / `edit` / `reject`) |
| `GET /api/hitl/pending` | List pending Owner Approval Cards |
| `GET /api/invoices/{filename}` | Download generated Arabic RTL PDF invoice |
| `GET /api/orders`, `/api/calendar`, `/api/inventory`, `/api/outbox` | Inspect live SQLite/Workspace mirror tables |
| `GET /api/audit-verify` | Verify full SHA-256 hash chain from genesis to tip |
| `GET, POST /webhook/whatsapp` | Meta Cloud API verification + incoming text, audio & button callbacks |

</details>

<details>
<summary><strong>FastMCP Servers & Tools (<code>src/mcp_servers/</code>)</strong></summary>

| Server | Tools |
| :--- | :--- |
| `sheets_server.py` | `read_menu_catalog`, `read_delivery_zones`, `read_inventory`, `read_customer_last_order`, `list_orders`, `upsert_order`, `deduct_inventory_bom` |
| `calendar_server.py` | `list_oven_bookings`, `check_oven_availability`, `book_oven_slot`, `cancel_oven_slot` |
| `invoice_server.py` | `generate_arabic_pdf_invoice` (ReportLab + `arabic-reshaper` + `python-bidi` + SHA-256 digest) |
| `whatsapp_server.py` | `send_text_message`, `send_interactive_approval_card`, `send_document_media` |

</details>

---

## Verified Evaluation Results

Evaluated across **200 synthetic Jordanian cases** (`evals/run_eval.py`) and **20 unseen adversarial cases** (`tests/test_adversarial_unseen.py`) using synthetic phones (`0790000001`–`0790000999`):

| Gate / Metric | Measured Result | Target | Status |
| :--- | :---: | :---: | :---: |
| **Allergy False Negatives (Allergy FN)** | `0` | `0` | PASS |
| **Unauthorized Pre-HITL Writes** | `0` | `0` | PASS |
| **Deterministic Invariants (Pricing / Deposit / BOM)** | `100.00%` (84/84) | `100.00%` | PASS |
| **System 2 Extraction Accuracy** | `95.79%` (91/95) | `>= 90.00%` | PASS |
| **System 1 Intent Accuracy / Macro-F1** | `97.00%` / `0.9371` | High precision | PASS |
| **System 1 Calibration (Brier / ECE)** | `0.00471` / `0.05884` | Well-calibrated | PASS |
| **Fast Inquiry / Escalation Recall / Self-Correction** | `100%` / `100%` / `100%` | `100%` | PASS |
| **SHA-256 Audit Chain Integrity** | `Valid` (673 records) | Tamper-evident | PASS |
| **Automated Test Suite (`pytest -v`)** | **29 / 29 Passed** | `100%` | PASS |

```bash
python scripts/secret_scan.py   # 0 leaked API keys or tokens
python scripts/pii_guard.py     # 0 real Jordanian phone numbers or personal emails
ruff check .                    # 0 lint warnings
pytest -v                       # 29/29 unit, MCP, HITL restart/replay, adversarial & E2E tests
python evals/run_eval.py        # Reproduces evals/eval_report.md & evals/eval_report.json
docker compose config           # Validates container setup
```

---

## Repository Structure

```text
microcraft/
├── AGENTS.md                       # Locked architecture & engineering invariants
├── TASK_CHECKLIST.md               # Phase 1–9 completion checklist
├── Makefile                        # make dev, test, eval, scan, lint, demo, docker-up
├── Dockerfile & docker-compose.yml # Containerized FastAPI + runtime SQLite volume + MCP services
├── contracts/                      # Pydantic v2 & FastMCP typed schemas
├── src/
│   ├── config.py                   # Pydantic Settings (env-driven, zero hardcoded keys)
│   ├── senses/                     # ElevenLabs Scribe v2 + Gemini Audio + OpenAI + Whisper STT
│   ├── system1/                    # Laya / OpenJev / Arabic Rule Router + conformal policy & calibration
│   ├── system2/                    # Gemini 3.5 Flash-Lite multimodal extractor, responder & guardrails
│   ├── engine/                     # Deterministic MenuMatcher, PricingEngine, InventoryEngine, OvenScheduler
│   ├── audit/                      # Append-only SQLite WAL SHA-256 hash-chained ledger
│   ├── mcp_servers/                # 4 real FastMCP servers (Sheets, Calendar, Arabic PDF Invoice, WhatsApp)
│   ├── graph/                      # LangGraph StateGraph, split HITL nodes & AsyncSqliteSaver
│   ├── observability/              # Structured JSON logging & OpenTelemetry tracing
│   └── api/                        # FastAPI backend, WhatsApp webhook & Arabic RTL Web Console
├── data/                           # 40 menu items, 60 BOM ingredients, 15 zones, 200+20 synthetic cases
├── evals/                          # 200-case evaluation runner & generated Markdown/JSON reports
├── scripts/                        # secret_scan.py, pii_guard.py, seed_demo_data.py, cli_console.py
├── tests/                          # 29 unit, MCP, HITL replay/restart, adversarial & API E2E tests
└── docs/
    ├── assets/                     # Minimalist SVG architecture & runtime path diagrams
    ├── TECHNICAL_BRIEF.md          # Concise <=2-page competition technical brief
    └── DATA_SOURCE_DECLARATION.md  # Zero-PII & synthetic dataset provenance declaration
```

## Further Documentation
- [Technical Brief](docs/TECHNICAL_BRIEF.md)
- [Data Source & Zero-PII Declaration](docs/DATA_SOURCE_DECLARATION.md)
- [Agent Engineering Invariants](AGENTS.md)
- [Evaluation Report](evals/eval_report.md)
