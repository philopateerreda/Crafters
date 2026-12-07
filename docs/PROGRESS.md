# MicroCraft Phase 2 Progress Log (`docs/PROGRESS.md`)

**Current Phase:** Phase E (P1) — Judge Zero-Friction & Documentation (`E1`–`E7`)  
**Active Branch:** `phase2-upgrade`  
**Last Updated:** 2026-12-07

---

## Completed Items & Commits

| Phase / Step | Summary | Commit / Tag | Notes |
| :--- | :--- | :--- | :--- |
| Pre-Phase 2 Snapshot | Committed working-tree snapshot on `main` and created `phase2-upgrade` | `6a25f81` (on `main`) | Baseline `30/30` pytest |
| Step 0 Audit & Plan | Whole-repo audit across all directories, live Gemini probe, secret/PII history scan | Included in Phase A commit | [docs/AUDIT.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/AUDIT.md) |
| Phase A (`A1`–`A7`) | Channel abstraction (`src/channels/`), `InboundMessage`, Telegram polling/webhook + MockTransport, `telegram_server.py` FastMCP, HITL cards/CAS/ForceReply edit loop, `user_identity_vault` `/forget`, token redaction, `purge_runtime_data.py`, `telegram_sim.py` | `1aa32c4` (`phase-a-green`) | `pytest`: **37/37 passed**; `ruff`: **0 errors**; `secret_scan`: **0**; `pii_guard`: **0**; `evals/run_eval.py`: **all gates passed** |
| Phase B (`B1`–`B18`) | Engine fixes, `src/agent/` runtime (`artifacts/`, `tools.py`, `policy_gate.py`, `trace.py`, `memory.py`, `planner.py`, `executor.py`), `fact_ledger` + `effects` tables, `record_procurement_list` MCP tool, LangGraph `agent_plan_execute` subgraph, SSE `/api/trace/{thread_id}`, XSS-safe Console + audio file upload + pending switcher, `evals/run_agent_eval.py`, `tests/test_agent_runtime.py` | `dc2ca48` (`phase-b-green`) | `pytest`: **50/50 passed**; `ruff`: **0 errors**; `secret_scan`: **0**; `pii_guard`: **0**; `evals/run_eval.py`: **all gates passed**; `evals/run_agent_eval.py --mode scripted`: **all gates passed** |
| Phase C (`C1`) | In-process asyncio `ProactiveScheduler` (`src/scheduler/proactive.py`, `Asia/Amman`): 07:30 daily owner digest, >=2h unpaid deposit follow-up HITL cards (`deposit_followup` + effect-guarded approve/reject), reactive BOM `low_stock_trigger` (`owner_ops_procurement` HITL card), `/pause` blocking, `/digest_now` & `/followups_now`, SQLite deadlock fix, `tests/test_proactive_scheduler.py` | `113c898` (`phase-c-green`) | `pytest`: **55/55 passed**; `ruff`: **0 errors**; `secret_scan`: **0**; `pii_guard`: **0** |
| Phase D (`D1`–`D7`) | Authored `unseen_v2.jsonl` (64 cases) + `unseen_v2_holdout.jsonl` (20 agent-authored placeholder cases), `scripts/check_consistency.py` (`D4` 5-run harness), LangGraph crash-resume (`resume_hitl(..., clear_crash_simulation=True)`), `tests/test_phase_d_robustness.py` (`D1`, `D2`, `D3`, `D5`, `D6`, `D7`) | Pending commit (`phase-d-green`) | `pytest`: **61/61 passed**; `ruff`: **0 errors**; `secret_scan`: **0**; `pii_guard`: **0**; `check_consistency --mode scripted`: **100%**; `run_agent_eval --mode scripted` (64 cases): **all_gates_passed: true** |

---

## Key Pointers
- [docs/AUDIT.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/AUDIT.md)
- [docs/DECISIONS.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/DECISIONS.md) (ADR-001, ADR-002)
- [docs/HUMAN_TODO.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/HUMAN_TODO.md)
- `src/agent/artifacts/` + [scripts/artifact_manifest.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/scripts/artifact_manifest.py)

---

## Exact Next Action

Execute **Phase E (`E1`–`E7`): Judge Zero-Friction & Documentation**:
1. Create `scripts/preflight.py` (validates `.env`, pings Gemini model chain, Telegram `getMe` + `getWebhookInfo`, optional Google/ElevenLabs/OpenJev, prints redacted LIVE vs MIRROR matrix per integration, exits non-zero on blocking error).
2. Write comprehensive cold-start [README.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/README.md) with 2-key setup (`GEMINI_API_KEY` + `TELEGRAM_BOT_TOKEN`), Windows PowerShell & macOS/Linux commands, Docker path, and exact judge sample prompts.
3. Create [docs/DEPLOY.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/DEPLOY.md), [docs/QUICK_CHECK_RUNBOOK.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/QUICK_CHECK_RUNBOOK.md), [docs/CODE_TOUR.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/CODE_TOUR.md), [docs/THREAT_MODEL.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/THREAT_MODEL.md); update `docs/TECHNICAL_BRIEF.md`, `docs/DATA_SOURCE_DECLARATION.md`, `docs/DECISIONS.md`, `AGENTS.md`, `TASK_CHECKLIST.md`.
