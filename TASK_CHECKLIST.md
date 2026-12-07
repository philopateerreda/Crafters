# MicroCraft ("من الفويس إلى الطلبية") — Task Checklist

## Phase 1 — Foundation & Hygiene
- [x] Create `AGENTS.md` encoding all project invariants
- [x] Create `TASK_CHECKLIST.md` tracking all phases and Definition of Done gates
- [x] Create `pyproject.toml`, `.env.example`, `.gitignore`, `.pre-commit-config.yaml`
- [x] Create `scripts/secret_scan.py` and `scripts/pii_guard.py`
- [x] Set up Python virtual environment and install all project dependencies
- [x] Verify `python scripts/secret_scan.py` passes (0 secrets)
- [x] Verify `python scripts/pii_guard.py` passes (0 real PII)

## Phase 2 — Contracts & Synthetic Data
- [x] Implement `contracts/__init__.py`, `contracts/schemas.py`, `contracts/mcp_contracts.py`
- [x] Create `data/menu_catalog.json` (40 realistic Jordanian bakery items with Arabic + dialect aliases + JOD prices)
- [x] Create `data/recipes_bom.json` (60 ingredients + recipe BOM mappings + initial stock + reorder thresholds)
- [x] Create `data/delivery_zones.json` (Amman/Jordan delivery zones)
- [x] Create `data/synthetic/eval_dataset_200.jsonl` (200 synthetic Jordanian test cases, 0 real PII)
- [x] Create `data/synthetic/adversarial_cases.jsonl` (20 unseen/adversarial attack cases)
- [x] Generate pre-bundled sample inputs & test audio clips in `samples/`

## Phase 3 — Core Brain (System 1, Deterministic Engine, Audit Ledger)
- [x] Implement `src/config.py`
- [x] Implement `src/system1/router.py`, `src/system1/policy.py`, `src/system1/calibration.py`
- [x] Implement `src/engine/menu_matcher.py`, `src/engine/pricing.py`, `src/engine/inventory.py`, `src/engine/scheduler.py`
- [x] Implement `src/audit/ledger.py` (append-only SQLite SHA-256 hash-chained ledger + chain verifier)
- [x] Write and pass `tests/test_contracts.py`, `tests/test_system1_policy.py`, `tests/test_deterministic_engine.py`

## Phase 4 — Senses, System 2 & Guardrails
- [x] Implement `src/senses/audio_utils.py` and `src/senses/stt.py` (ElevenLabs Scribe v2 + fallbacks + confidence gate)
- [x] Implement `src/system2/guardrails.py`, `src/system2/extractor.py`, `src/system2/responder.py`

## Phase 5 — Real FastMCP Servers
- [x] Implement `src/mcp_servers/sheets_server.py` (FastMCP + Google Sheets API + SQLite mirror)
- [x] Implement `src/mcp_servers/calendar_server.py` (FastMCP + Google Calendar API + SQLite mirror)
- [x] Implement `src/mcp_servers/invoice_server.py` (FastMCP + Arabic RTL PDF generator)
- [x] Implement `src/mcp_servers/whatsapp_server.py` (FastMCP + Meta WhatsApp Cloud API + local outbox mirror)
- [x] Write and pass `tests/test_mcp_servers.py` (including real non-empty Arabic RTL PDF verification)

## Phase 6 — LangGraph Durable HITL Workflow
- [x] Implement `src/graph/state.py`, `src/graph/nodes.py`, `src/graph/workflow.py`
- [x] Ensure strict two-node HITL split (`dispatch_approval_card_node` + `await_owner_decision_node`) with `AsyncSqliteSaver` WAL mode
- [x] Write and pass `tests/test_hitl_replay_idempotency.py` (proves restart survival & zero duplicate cards on resume)
- [x] Write and pass `tests/test_graph_all_paths.py` (all 3 paths + edit/reject/repeat/self-correction/cancel/allergy)

## Phase 7 — FastAPI Backend, WhatsApp Webhook & Judge Console
- [x] Implement `src/observability/tracing.py`
- [x] Implement `src/api/main.py` (FastAPI app, lifespan, WhatsApp webhook, HITL/Console API, `/health`)
- [x] Implement `src/api/static/console/` (Dual-Ingress Arabic RTL Judge Console HTML/CSS/JS)
- [x] Implement `scripts/seed_demo_data.py` and `scripts/cli_console.py`
- [x] Write and pass `tests/test_api_e2e.py` and `tests/test_adversarial_unseen.py`

## Phase 8 — Automated Eval Harness & Live Browser Verification
- [x] Implement `evals/run_eval.py` and `evals/report_template.md`
- [x] Run `python evals/run_eval.py` across 200 cases (Allergy FN = 0, Invariants = 100%, Unauthorized Writes = 0, Extraction Accuracy >= 90%)
- [x] Boot uvicorn and execute live browser smoke test on `http://localhost:8000/console` covering all 3 paths + HITL Approve + generated Arabic PDF file verification

## Phase 9 — Docker, Docs & Final Audit (Definition of Done)
- [x] Create `Dockerfile`, `docker-compose.yml`, `Makefile`, `README.md`, `docs/TECHNICAL_BRIEF.md`, `docs/DATA_SOURCE_DECLARATION.md`
- [x] Gate 1: `python scripts/secret_scan.py` (exit 0, 0 secrets)
- [x] Gate 2: `python scripts/pii_guard.py` (exit 0, 0 real PII)
- [x] Gate 3: `ruff check .` (exit 0, 0 lint errors)
- [x] Gate 4: `pytest -v` (exit 0, 100% pass)
- [x] Gate 5: `python evals/run_eval.py` (exit 0, Allergy FN = 0, Invariants = 100%, Unauthorized Writes = 0)
- [x] Gate 6: Live HTTP/Browser smoke test on `http://localhost:8000/console` (3 paths + HITL Approve + non-empty Arabic PDF)
- [x] Gate 7: `docker compose config` (exit 0)
- [x] Gate 8: Every checkbox in `TASK_CHECKLIST.md` verified `[x]`

---

## Phase 2 Upgrade Checklist (RoboCraft 2.0.0)
- [x] **Phase A:** Channel abstraction (`src/channels/`), Telegram primary (polling + webhook + `MockTransport`), `telegram_server.py` FastMCP, HITL card edit loop (`ForceReply`), `user_identity_vault` & `/forget`, token redaction, `telegram_sim.py`.
- [x] **Phase B:** Core normalizer/scheduler/BOM/allergy fixes, `src/agent/` planner/executor trust boundary (`PhaseToolMap`, `PlanValidator`, `GuardChain`, mandatory skeleton, `fact_ledger`, `DryRunReport`, `effects`, `VerificationReport`, `WatchdogTracker`, `PlanPatch`, provenance XML), SSE `/api/trace/{thread_id}`, XSS-safe Console + audio file upload, `evals/run_agent_eval.py`.
- [x] **Phase C:** Proactive scheduler (`daily_owner_digest` 07:30 Amman, >=2h `deposit_followup` HITL cards, reactive `low_stock_trigger`), `/pause` kill switch, `/digest_now` & `/followups_now`.
- [x] **Phase D:** `unseen_v2.jsonl` (64 cases) & placeholder holdout, `scripts/check_consistency.py` (5-run stability), `tests/test_phase_d_robustness.py` (circuit breaker, slot race compensation, lossless compaction, rate limits, crash-recovery drill).
- [x] **Phase E:** `scripts/preflight.py`, cold-start `README.md`, `DEPLOY.md`, `QUICK_CHECK_RUNBOOK.md`, `CODE_TOUR.md`, `THREAT_MODEL.md`, updated `TECHNICAL_BRIEF.md`, `DATA_SOURCE_DECLARATION.md`, `DECISIONS.md` (`F8` ADR), `AGENTS.md`.
- [ ] **Phase F:** Final `run_agent_eval` (`--mode scripted` & `--mode live --max-cost`), full gates verification, F10 Cold-Start Drill, tag `phase-f-green` and push `phase2-upgrade`.
