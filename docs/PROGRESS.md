# MicroCraft Phase 2 Progress Log (`docs/PROGRESS.md`)

**Current Phase:** Phase B (P0) — Make It a Real Agent (`B1`–`B18`)  
**Active Branch:** `phase2-upgrade`  
**Last Updated:** 2026-12-07

---

## Completed Items & Commits

| Phase / Step | Summary | Commit / Tag | Notes |
| :--- | :--- | :--- | :--- |
| Pre-Phase 2 Snapshot | Committed working-tree snapshot on `main` and created `phase2-upgrade` | `6a25f81` (on `main`) | Baseline `30/30` pytest |
| Step 0 Audit & Plan | Whole-repo audit across all directories, live Gemini probe, secret/PII history scan | Included in Phase A commit | [docs/AUDIT.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/AUDIT.md), [docs/PHASE2_DESIGN_FOR_REVIEW.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/PHASE2_DESIGN_FOR_REVIEW.md) |
| Phase A (`A1`–`A7`) | Channel abstraction (`src/channels/`), `InboundMessage`, Telegram polling/webhook + MockTransport, `telegram_server.py` FastMCP, HITL cards/CAS/ForceReply edit loop, `user_identity_vault` `/forget`, token redaction, `purge_runtime_data.py`, `telegram_sim.py` | Pending commit (`phase-a-green`) | `pytest`: **37/37 passed**; `ruff`: **0 errors**; `secret_scan`: **0 hits**; `pii_guard`: **0 hits**; `evals/run_eval.py`: **all gates passed** |

---

## Key Pointers
- [docs/AUDIT.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/AUDIT.md)
- [docs/DECISIONS.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/DECISIONS.md) (ADR-001, ADR-002)
- [docs/HUMAN_TODO.md](file:///d:/progs/IDE/MainProjs/AI/microcraft/docs/HUMAN_TODO.md)

---

## Exact Next Action

Start **Phase B (P0): Make It a Real Agent (`B1`–`B18`)**:
1. Fix core engine/normalizer/MCP bugs surfaced in Step 0 (`normalize_arabic` `"شوكو"`, `OvenScheduler` ISO date + AM/PM + `ceil`, `InventoryEngine` `sufficient`, partial-match dropping, `ALLERGY_REGEX`, `LAYA_ALPHA`, `record_procurement_list` MCP tool, Console XSS escaping, dead `gemini-2.5-flash-lite` removal).
2. Create `src/agent/` (`artifacts/`, `tools.py`, `policy_gate.py`, `trace.py`, `memory.py`, `planner.py`, `executor.py`) + `scripts/artifact_manifest.py` + `fact_ledger` in `AuditLedger`.
3. Embed as a LangGraph subgraph keeping System 1 safety gate + Phase-scoped tools + GuardChains + Mandatory skeleton + Numeric grounding + Dry-run + Read-back VerificationReport + PlanPatch + Labeled provenance + Watchdog/Kill switch + SSE `/api/trace/{thread_id}`.
