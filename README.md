# MicroCraft (من الفويس إلى الطلبية)

**Autonomous Voice-to-Order Desserts Bakery AI Agent — Telegram + Web Console + Owner HITL**  
*RoboCraft 2.0.0 (Phase 2 Working MVP) — IEEE RAS Jadara University*

MicroCraft converts Jordanian/Levantine Arabic or English **voice notes and text messages** into verified bakery dessert orders, deterministic JOD quotes & 30% deposit tiers, recipe BOM stock checks, oven bookings, and real **Arabic RTL PDF invoices** — strictly gated behind an **atomic Human-in-the-Loop (Owner HITL)** approval boundary before any write executes.

- **Technical Brief (≤ 2 pages):** [docs/TECHNICAL_BRIEF.md](docs/TECHNICAL_BRIEF.md)
- **Data Source & Privacy Declaration:** [docs/DATA_SOURCE_DECLARATION.md](docs/DATA_SOURCE_DECLARATION.md)

---

## Core Architecture

- **Linear Tool-Calling Agent ([src/agent.py](src/agent.py), [src/tools.py](src/tools.py)):** Single native OpenAI-compatible tool-calling loop with 6 flat customer tools (`get_menu`, `check_delivery_zone`, `quote_order`, `submit_order_for_approval`, `escalate_to_owner`, `get_order_status`) plus 1 owner-only tool (`get_owner_summary`) and forced-tool guard against hallucinated order submissions.
- **Deterministic Python Engine ([src/engine.py](src/engine.py)):** Zero LLM arithmetic or write authority. All JOD pricing (`Decimal`), 30% deposit rounding (`0.5 JOD`), Arabic/English fuzzy dessert matching, recipe BOM checks, and `Asia/Amman` date/time parsing execute in pure Python.
- **Real External Integrations (Zero Mocks / Zero Fallbacks):**
  1. **Telegram Bot API ([src/telegram.py](src/telegram.py)):** Live long-polling / webhook bot for customer text & voice messages, Owner inline Approve/Reject HITL cards, and Arabic PDF invoice delivery.
  2. **ElevenLabs Scribe v2 ([src/stt.py](src/stt.py)):** Live Arabic/English speech-to-text transcription for Telegram voice notes and Web Console microphone recordings.
  3. **OpenAI-Compatible LLM Chain ([src/llm.py](src/llm.py)):** Native function calling across configured live providers (`Gemini 3.x Flash` → `Groq` → `Codiv`) with automatic `thought_signature` handling and zero offline/mock fallbacks.
- **Atomic Owner HITL & Verifiable Artifacts ([src/store.py](src/store.py), [src/invoice.py](src/invoice.py)):** Every order or allergy/refund escalation pauses as a pending approval card in SQLite (`approvals`), appearing simultaneously on the Owner's Telegram chat (`✅ اعتماد / ❌ رفض`) and the Web Console (`03 Owner Approval`). Only after explicit Owner approval does Python commit the order, deduct BOM inventory, book the oven slot, render a real Arabic RTL PDF invoice (`data/runtime/invoices/{ORDER_ID}.pdf`), and deliver confirmation + PDF on Telegram.

---

## Prerequisites

- **Python 3.11+**
- **Live LLM API key(s):** Google Gemini (`GEMINI_API_KEY`: `gemini-3.5-flash-lite`, `gemini-3-flash-preview`) and/or Groq (`GROQ_API_KEY`: `qwen/qwen3.8-27b`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b`) + optional Codiv backup
- **Telegram Bot Token** (from `@BotFather` → `/newbot`) and **Owner Telegram Chat ID** (from `@userinfobot`)
- **ElevenLabs API Key** (free tier works — required for voice note transcription via `scribe_v2`)

---

## Setup & Run Instructions

### 1. Clone & Install

**Windows PowerShell:**
```powershell
git clone https://github.com/philopateerreda/Crafters.git
cd Crafters
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
git clone https://github.com/philopateerreda/Crafters.git
cd Crafters
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

### 2. Configure `.env`

Open `.env` and fill in your credentials (never commit `.env`):

```ini
# Live LLM Chain (Gemini 3.x primary -> Groq -> Codiv failover; zero offline fallbacks)
LLM_PRIMARY_PROVIDER=gemini
GEMINI_API_KEY=<your-gemini-api-key>
GEMINI_MODELS=gemini-3.5-flash-lite,gemini-3-flash-preview
GEMINI_REASONING_EFFORT=low
GROQ_API_KEY=<your-groq-api-key>
GROQ_MODELS=qwen/qwen3.8-27b,openai/gpt-oss-120b,openai/gpt-oss-20b
CODIV_API_KEY=<optional-backup-provider-key>

# Voice Speech-to-Text (ElevenLabs Scribe v2)
ELEVENLABS_API_KEY=<your-elevenlabs-api-key>
ELEVENLABS_SCRIBE_MODEL=scribe_v2

# Telegram Bot API (Primary Channel + Owner HITL)
TELEGRAM_BOT_TOKEN=<your-telegram-bot-token>
TELEGRAM_MODE=polling
OWNER_TELEGRAM_CHAT_ID=<your-telegram-chat-id>
```

### 3. Start the Server

**Windows PowerShell:**
```powershell
$env:PYTHONUTF8 = "1"
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

**macOS / Linux:**
```bash
PYTHONUTF8=1 python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

**Or via Docker Compose:**
```bash
docker compose up --build
```

Once running:
- **Web Workbench Console:** http://127.0.0.1:8000/console
- **Health Check:** http://127.0.0.1:8000/health
- **Telegram Bot:** Open your bot in Telegram and send `/start`

---

## Canonical Test Case (Recommended First Test for Judges)

> All names, addresses, and catalog items below are **100% synthetic** (zero real personal data).

Run this complete flow either on **Telegram** (recommended to see voice STT + inline Owner buttons + PDF delivery live) or in the **Web Console** at http://127.0.0.1:8000/console:

| Step | Action / Input | Expected Behavior & Verification |
| :--- | :--- | :--- |
| **1. Inquiry** | Send text: `بكم كيلو المعمول بالتمر؟ وكم التوصيل لعبدون؟` | Calls `get_menu` + `check_delivery_zone`. Replies accurately: **10.00 JOD** for date maamoul, **3.50 JOD** delivery to Abdoun. |
| **2. Order (Voice or Text)** | Send **voice note** (via Telegram mic or Console `Record` button) or text:<br>`بدي كيكة شوكولاتة لعشرين شخص، اكتبولي عليها عيد ميلاد سعيد يا لين، التوصيل لعبدون شارع الأميرة بسمة عمارة 5، لبعد بكرا العصر، اسمي أم لين` | *(If voice)* Calls **ElevenLabs Scribe v2** to transcribe audio → calls `get_menu` + `quote_order`.<br>Displays exact deterministic quote: **32.00 JOD** cake + **3.50 JOD** delivery = **35.50 JOD** total, **10.50 JOD** (30%) deposit, stock & oven slot ready — asks customer to confirm. |
| **3. Confirm → HITL Pause** | Send: `نعم موافقة، أكد الطلب` | Calls `submit_order_for_approval` → returns real approval ID (`ORD-XXXXXXXX`).<br>**Execution stops for Human-in-the-Loop approval:** ZERO orders/bookings/invoices committed yet. Pending approval card appears simultaneously in **Owner Telegram** (`✅ اعتماد / ❌ رفض`) and Console **`03 Owner Approval`** (auto-refreshes every 2.5s). |
| **4. Owner Approves → Verifiable Effects** | Click **`✅ اعتماد`** in Telegram **or** **`Approve`** in Console `03 Owner Approval`. | Atomically commits:<br>1. Confirmed order in **`Orders`** tab (`35.50 JOD`)<br>2. Booked oven slot in **`Oven`** tab<br>3. Deducted recipe BOM stock in SQLite<br>4. Real **Arabic RTL PDF invoice** (`Open PDF` → `/api/invoices/ORD-XXXXXXXX.pdf`)<br>5. Customer confirmation + PDF file sent directly on Telegram, and Owner card updated to `✅ معتمد`. |

---

## Additional Ready-to-Use Test Inputs

- **Start / Order Schema on Telegram:** `/start` — shows desserts-only intro and the exact required order fields.
- **Off-Menu Refusal:** `عاوز سدر منسف أو كيس شيبسي` — politely declines (desserts only) and offers the sweets menu.
- **Allergy Safety Escalation (Mandatory HITL):** `ابني عنده حساسية شديدة من الفستق والمكسرات، هل الكيكة مضمونة 100% بدون أي آثار؟` — immediately invokes `escalate_to_owner` (`ESC-...`) instead of giving unsafe medical/allergen guarantees.
- **Unsupported Delivery Zone:** `بتوصلوا على إربد؟` — calls `check_delivery_zone`, reports Irbid delivery is unavailable, lists supported Amman/Zarqa/Salt zones + free Tabarbour pickup.
- **Mid-Order Self-Correction:** `بدي 3 كيكات شوكولاتة لعشرين شخص... لا خليهم اتنين بس` — updates quantity and re-quotes deterministically (`64.00 JOD`, `19.00 JOD` deposit).
- **Telegram Slash Commands:** `/status` (order status), `/reset` (start fresh thread), `/pending` & `/today` (owner-only summaries).

---

## Automated Tests & Lint

```powershell
python -m pytest -v
python -m ruff check .
```

Runs 15 tests covering deterministic JOD/BOM/oven math, Arabic RTL PDF rendering, native tool calling, hallucinated-submission enforcement, atomic HITL replay protection, strict no-fallback error handling, Telegram voice/callback flows, and FastAPI endpoints.
