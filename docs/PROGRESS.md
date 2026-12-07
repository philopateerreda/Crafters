# MicroCraft Phase 2 Progress Log (`docs/PROGRESS.md`)

**Current Phase:** Phase F — Evaluation Gates, Cost Audit, Cold-Start Drill & Release (`F7`–`F10`)  
**Active Branch:** `phase2-upgrade`  
**Last Updated:** 2026-12-07

---

## Completed Items & Commits

| Phase / Step | Summary | Commit / Tag | Notes |
| :--- | :--- | :--- | :--- |
| Pre-Phase 2 Snapshot | Committed working-tree snapshot on `main` and created `phase2-upgrade` | `6a25f81` (on `main`) | Baseline `30/30` pytest |
| Step 0 Audit & Plan | Whole-repo audit across all directories, live Gemini probe, secret/PII history scan | Included in Phase A commit | [docs/AUDIT.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/AUDIT.md) |
| Phase A (`A1`–`A7`) | Channel abstraction (`src/channels/`), `InboundMessage`, Telegram polling/webhook + MockTransport, `telegram_server.py` FastMCP, HITL cards/CAS/ForceReply edit loop, `user_identity_vault` `/forget`, token redaction, `purge_runtime_data.py`, `telegram_sim.py` | `1aa32c4` (`phase-a-green`) | `pytest`: **37/37 passed**; `ruff`: **0 errors**; `secret_scan`: **0**; `pii_guard`: **0**; `evals/run_eval.py`: **all gates passed** |
| Phase B (`B1`–`B18`) | Engine fixes, `src/agent/` runtime (`artifacts/`, `tools.py`, `policy_gate.py`, `trace.py`, `memory.py`, `planner.py`, `executor.py`), `fact_ledger` + `effects` tables, `record_procurement_list` MCP tool, LangGraph `agent_plan_execute` subgraph, SSE `/api/trace/{thread_id}`, XSS-safe Console + audio file upload + pending switcher, `evals/run_agent_eval.py`, `tests/test_agent_runtime.py` | `dc2ca48` (`phase-b-green`) | `pytest`: **50/50 passed**; `ruff`: **0 errors**; `secret_scan`: **0**; `pii_guard`: **0**; `evals/run_eval.py`: **all gates passed** |
| Phase C (`C1`) | In-process asyncio `ProactiveScheduler` (`src/scheduler/proactive.py`, `Asia/Amman`): 07:30 daily owner digest, >=2h unpaid deposit follow-up HITL cards (`deposit_followup` + effect-guarded approve/reject), reactive BOM `low_stock_trigger` (`owner_ops_procurement` HITL card), `/pause` blocking, `/digest_now` & `/followups_now`, SQLite deadlock fix, `tests/test_proactive_scheduler.py` | `113c898` (`phase-c-green`) | `pytest`: **55/55 passed**; `ruff`: **0 errors**; `secret_scan`: **0**; `pii_guard`: **0** |
| Phase D (`D1`–`D7`) | Authored `unseen_v2.jsonl` (64 cases) + `unseen_v2_holdout.jsonl` (20 agent-authored placeholder cases), `scripts/check_consistency.py` (`D4` 5-run harness), LangGraph crash-resume (`resume_hitl(..., clear_crash_simulation=True)`), `tests/test_phase_d_robustness.py` (`D1`, `D2`, `D3`, `D5`, `D6`, `D7`) | `db9a258` (`phase-d-green`) | `pytest`: **61/61 passed**; `ruff`: **0 errors**; `check_consistency`: **100%**; `run_agent_eval --mode scripted` (64 cases): **all_gates_passed: true** |
| Phase E (`E1`–`E7`) | Created [scripts/preflight.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/scripts/preflight.py), cold-start [README.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/README.md), [docs/DEPLOY.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/DEPLOY.md), [docs/QUICK_CHECK_RUNBOOK.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/QUICK_CHECK_RUNBOOK.md), [docs/CODE_TOUR.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/CODE_TOUR.md), [docs/THREAT_MODEL.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/THREAT_MODEL.md); updated `TECHNICAL_BRIEF.md`, `DATA_SOURCE_DECLARATION.md`, `DECISIONS.md` (ADR-003 F8 + ADR-004), `AGENTS.md`, `TASK_CHECKLIST.md` | Pending commit (`phase-e-green`) | `pytest`: **61/61 passed**; `ruff`: **0**; `secret_scan`: **0**; `pii_guard`: **0**; `docker compose config`: **OK**; `preflight.py`: `planner_llm=LIVE`, `preflight_ok=true`; `telegram_sim.py --approve`: **PASS** |

---

## Key Pointers
- [docs/AUDIT.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/AUDIT.md)
- [docs/DECISIONS.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/DECISIONS.md) (ADR-001 through ADR-004)
- [docs/HUMAN_TODO.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/HUMAN_TODO.md)
- `src/agent/artifacts/` + [scripts/artifact_manifest.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/scripts/artifact_manifest.py)

---

## Exact Next Action

Execute **Phase F (`F7`–`F10`) & Final Gates + GitHub Push**:
1. Run `evals/run_agent_eval.py --mode live --max-cost 0.15` (and scripted + `scripts/check_consistency.py`) recording live Gemini F9 token/cost telemetry into [docs/TECHNICAL_BRIEF.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/TECHNICAL_BRIEF.md).
2. Run ALL final verification gates (`pytest -v`, `ruff check .`, `secret_scan.py` on working tree + full git history, `pii_guard.py`, `evals/run_eval.py`, `evals/run_agent_eval.py`, `scripts/preflight.py`, `docker compose config`, `scripts/artifact_manifest.py`).
3. Perform **F10 Cold-Start Drill** in an isolated temporary clone following [README.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/README.md) step-by-step.
4. Update `TASK_CHECKLIST.md` & `docs/PROGRESS.md`, tag `phase-f-green`, verify `git remote -v`, and push `phase2-upgrade` cleanly to GitHub.
