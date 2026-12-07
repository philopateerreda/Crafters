# Human-Only Actions & Live Verification Checklist (`docs/HUMAN_TODO.md`)

Items below require a real human account/client or credentials and **cannot** be completed automatically in headless/offline tests. None of these are marked `live-verified` until you run them and confirm.

---

## 1. Create Telegram Bot via BotFather & Get Credentials (Phase A)
1. Open Telegram and message `@BotFather`.
2. Send `/newbot`, choose a display name (e.g. `MicroCraft Bakery Agent`) and a unique username ending in `bot` (e.g. `microcraft_jo_bot`).
3. Copy the HTTP API token into your local `.env` as `TELEGRAM_BOT_TOKEN=<token>`.
4. Get your numeric Telegram user/chat ID (e.g., message `@userinfobot` or send `/start` to your new bot and inspect `getUpdates`, or in `DEMO_MODE=true` use `/become_owner <DEMO_OWNER_CODE>`).
5. Set `OWNER_TELEGRAM_CHAT_ID=<your_numeric_chat_id>` in your local `.env`.
6. Keep `TELEGRAM_MODE=polling` for local/NAT-friendly runs (no public webhook tunnel needed), or set `TELEGRAM_WEBHOOK_SECRET=<random_secret>` if deploying behind HTTPS.

## 2. Live Telegram Smoke Test (Final Gate)
1. Start the server (`python -m uvicorn src.api.main:app --port 8000` with `PYTHONUTF8=1`).
2. From a Telegram client, send `/start` and verify the synthetic-data notice appears.
3. Send a text order (e.g., `بدي صينية كنافة لبكرا العصر توصيل عبدون`).
4. In the Owner chat, verify the Arabic RTL HTML approval card arrives with inline buttons (`اعتماد` / `تعديل` / `رفض`).
5. Test `تعديل` (ForceReply -> reply `الكمية 2 استلام`), verify the old card is marked superseded and a new `v2` card arrives.
6. Tap `اعتماد` (`Approve`) on `v2` and verify:
   - Customer receives Arabic confirmation text + downloadable Arabic PDF invoice (`sendDocument`).
   - Owner card updates in-place with final status and buttons removed.
   - `GET /api/orders`, `GET /api/calendar`, and generated PDF in `data/runtime/invoices/` reflect the exact confirmed order.
7. Record a real Levantine Arabic voice note in Telegram (e.g. `"بدي كيكة شوكو لعشرين نفر بكرا العصر توصيل عبدون"`) and verify ElevenLabs / Gemini Audio transcription, engine calculation, and approval flow.

## 3. Optional External Upgrades (Google Workspace / Meta WhatsApp)
1. **Google Sheets & Calendar (live):** Place a Google Service Account JSON file on disk (outside git), share a Google Sheet and Calendar with that service account email, and set `GOOGLE_SERVICE_ACCOUNT_JSON` + `GOOGLE_SHEETS_SPREADSHEET_ID` in `.env`.
2. **WhatsApp Cloud API (secondary adapter, live):** Configure `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_APP_SECRET`, and `WHATSAPP_VERIFY_TOKEN` in `.env`.
3. **Sealed Holdout Dataset (Phase D1):** Author ~20 independent unseen test cases in `data/synthetic/unseen_v2_holdout.jsonl` using only synthetic phones (`0790000001`–`0790000999`) to replace the agent placeholder holdout set.
