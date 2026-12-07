# MicroCraft Phase 2 Progress Log (`docs/PROGRESS.md`)

**Current Phase:** Phase C (P1) — Proactive Autonomy (`C1`)  
**Active Branch:** `phase2-upgrade`  
**Last Updated:** 2026-12-07

---

## Completed Items & Commits

| Phase / Step | Summary | Commit / Tag | Notes |
| :--- | :--- | :--- | :--- |
| Pre-Phase 2 Snapshot | Committed working-tree snapshot on `main` and created `phase2-upgrade` | `6a25f81` (on `main`) | Baseline `30/30` pytest |
| Step 0 Audit & Plan | Whole-repo audit across all directories, live Gemini probe, secret/PII history scan | Included in Phase A commit | [docs/AUDIT.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/AUDIT.md) |
| Phase A (`A1`–`A7`) | Channel abstraction (`src/channels/`), `InboundMessage`, Telegram polling/webhook + MockTransport, `telegram_server.py` FastMCP, HITL cards/CAS/ForceReply edit loop, `user_identity_vault` `/forget`, token redaction, `purge_runtime_data.py`, `telegram_sim.py` | `1aa32c4` (`phase-a-green`) | `pytest`: **37/37 passed**; `ruff`: **0 errors**; `secret_scan`: **0**; `pii_guard`: **0**; `evals/run_eval.py`: **all gates passed** |
| Phase B (`B1`–`B18`) | Engine bug fixes, `src/agent/` runtime (`artifacts/`, `tools.py`, `policy_gate.py`, `trace.py`, `memory.py`, `planner.py`, `executor.py`), `fact_ledger` + `effects` tables, `record_procurement_list` MCP tool, LangGraph `agent_plan_execute` subgraph, SSE `/api/trace/{thread_id}`, XSS-safe Console + audio file upload + pending switcher, `evals/run_agent_eval.py`, `tests/test_agent_runtime.py` | Pending commit (`phase-b-green`) | `pytest`: **50/50 passed**; `ruff`: **0 errors**; `secret_scan`: **0**; `pii_guard`: **0**; `evals/run_eval.py`: **all gates passed (200 cases)**; `evals/run_agent_eval.py --mode scripted`: **all gates passed (F7 a/b/c PASS)** |

---

## Key Pointers
- [docs/AUDIT.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/AUDIT.md)
- [docs/DECISIONS.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/DECISIONS.md) (ADR-001, ADR-002)
- [docs/HUMAN_TODO.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/HUMAN_TODO.md)
- `src/agent/artifacts/` + [scripts/artifact_manifest.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/scripts/artifact_manifest.py)

---

## Exact Next Action

Start **Phase C (P1): Proactive Autonomy (`C1`)**:
1. Create `src/scheduler/proactive.py` (in-process asyncio scheduler using `Asia/Amman`): `daily_owner_digest` (07:30 local), `deposit_followup` (>= 2h after card/slot hold without deposit), `low_stock_trigger` (reactive threshold check on BOM deduction).
2. Respect `/pause` (`system_paused`), `GuardChain`, watchdog, idempotency keys in `effects`, and HITL routing (sending proactive HITL cards / notifications through `ChannelRegistry` rather than unapproved auto-sends).
3. Wire `registry.scheduler_trigger` for `/digest_now` and `/followups_now` and lifespan background loop in `src/api/main.py`, plus `tests/test_proactive_scheduler.py`.
