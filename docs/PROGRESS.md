# MicroCraft Phase 2 Progress Log (`docs/PROGRESS.md`)

**Current Phase:** Phase D (P1) — Robustness, Adversarial Resilience & Write Correctness (`D1`–`D7`)  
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
| Phase C (`C1`) | In-process asyncio `ProactiveScheduler` (`src/scheduler/proactive.py`, `Asia/Amman`): 07:30 daily owner digest, >=2h unpaid deposit follow-up HITL cards (`deposit_followup` + effect-guarded approve/reject), reactive BOM `low_stock_trigger` (`owner_ops_procurement` HITL card), `/pause` blocking, `/digest_now` & `/followups_now` commands, SQLite `PseudonymService` self-deadlock fix, `tests/test_proactive_scheduler.py` | Pending commit (`phase-c-green`) | `pytest`: **55/55 passed**; `ruff`: **0 errors**; `secret_scan`: **0**; `pii_guard`: **0**; `evals/run_agent_eval.py --mode scripted`: **all gates passed (F7 PASS)** |

---

## Key Pointers
- [docs/AUDIT.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/AUDIT.md)
- [docs/DECISIONS.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/DECISIONS.md) (ADR-001, ADR-002)
- [docs/HUMAN_TODO.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/HUMAN_TODO.md)
- `src/agent/artifacts/` + [scripts/artifact_manifest.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/scripts/artifact_manifest.py)

---

## Exact Next Action

Execute **Phase D (`D1`–`D7`): Robustness, Adversarial Resilience & Write Correctness**:
1. Author `data/synthetic/unseen_v2.jsonl` (`>= 60` synthetic Jordanian/English/Arabizi adversarial & edge cases) and `data/synthetic/unseen_v2_holdout.jsonl` (`~20` cases clearly marked agent-authored holdout).
2. Add `tests/test_phase_d_robustness.py` testing lossless memory compaction (`D5`), API exception boundary & timeouts/circuit breaker (`D2`), commit-time oven race & partial-failure compensation (`D3`), plan-revision rate limit & `planner_stuck` escalation (`D6`), and **crash-recovery drill (`D7`)** interrupting mid `execute_approved_effects`, restarting `MicroCraftWorkflowEngine`, resuming, and verifying zero duplicate sends/effects + completed `VerificationReport`.
3. Create `scripts/check_consistency.py` (5-run consistency & variance harness `D4` supporting `--mode scripted` and `--mode live --max-cost`).
