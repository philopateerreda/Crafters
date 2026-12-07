# 3-Minute Architecture & Code Tour (`docs/CODE_TOUR.md`)

A fast map of the codebase for technical judges reviewing implementation quality, security containment, and tests.

---

## 1. Execution Flow (One Entry Point Across 4 Channels)

```text
Telegram Polling/Webhook ──┐
WhatsApp Cloud Webhook  ───┼─► ChannelAdapter ─► src/channels/base.py::handle_inbound()
FastAPI Console / CLI    ──┘                              │
                                                          ▼
                                            MicroCraftWorkflowEngine (LangGraph)
                                                          │
        ┌─────────────────────┬───────────────────────────┼───────────────────────┐
        ▼                     ▼                           ▼                       ▼
   FAST_INQUIRY          OWNER_OPS               agent_plan_execute         OWNER_ESCALATE
   (3 steps, 0 HITL)     (procurement)      ┌─────────────────────────┐     (safety/cancel)
                                            │ 1. Compute Active Phases│
                                            │ 2. Gemini/Det Planner   │
                                            │ 3. PlanValidator + DAG  │
                                            │ 4. Parallel GuardChain  │
                                            │ 5. Mandatory Skeleton   │
                                            │ 6. fact_ledger Grounding│
                                            └────────────┬────────────┘
                                                         │
                                                         ▼
                                      dispatch_approval_card_node (idempotent)
                                                         │
                                                         ▼
                                      await_owner_decision_node (ONLY interrupt())
                                             │                      │
                                     [recompute_only]         [approve/edit]
                                             │                      ▼
                                             ▼             execute_approved_writes_node
                                   recompute_hitl_patch    (DryRun -> Effects -> Verify)
```

---

## 2. Key Directories & Modules

| Path | Responsibility |
| :--- | :--- |
| `contracts/` | Pydantic v2 schemas (`InboundMessage`, `OwnerApprovalCard`, `OwnerDecision`) & FastMCP contracts (`SendTelegramCardRequest`, etc.) |
| `src/system1/` | Conformal System 1 router (`Laya -> OpenJev -> Rule` fallback) + hard allergy/escalation/compound safety policy ([policy.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/system1/policy.py)) |
| `src/agent/` | Phase-2 runtime planner/executor trust boundary: |
| ├─ `artifacts/` | Versioned JSON artifacts (`prompts_v1.json`, `policy_v1.json`, `phase_tool_map_v1.json`, `tool_schemas_v1.json`) hashed by [scripts/artifact_manifest.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/scripts/artifact_manifest.py) |
| ├─ [tools.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/agent/tools.py) | Typed `ToolRegistry` wrapping read/compute vs write tools (`side_effect`, Pydantic schemas, `enabled` toggle) |
| ├─ [policy_gate.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/agent/policy_gate.py) | `PHASE_TOOL_MAP`, `PlanValidator` (no write/out-of-phase tools, DAG check), `GuardChain` preconditions, `<instruction_hierarchy>` provenance escaping |
| ├─ [planner.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/agent/planner.py) | `GeminiPlanner` (with `CircuitBreaker` + validation retry), `DeterministicPlanner`, `ScriptedPlanner`, explicit `apply_plan_patch` |
| ├─ [executor.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/agent/executor.py) | Parallel DAG runner, mandatory skeleton (`price -> deposit -> slot -> BOM`), `verify_numeric_grounding`, `DryRunReport`, idempotent `effects` commit + compensation, `VerificationReport` |
| ├─ [memory.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/agent/memory.py) | Consented `CustomerMemoryStore` + lossless history compaction preserving active `fact_ledger` facts |
| └─ [trace.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/agent/trace.py) | Structured `AgentEvent` pub/sub (`TraceBroadcaster` → `/api/trace/{thread_id}`) + `WatchdogTracker` (steps/replans/tokens/cost/wall-clock/rate-limit) |
| `src/engine/` | Deterministic Python business logic: Levantine normalizer, menu matcher, JOD pricing/deposit calculator, BOM expander, Amman oven scheduler |
| `src/audit/ledger.py` | SQLite WAL ledger: SHA-256 `decision_audit_log`, CAS `hitl_dispatch_guard`, `fact_ledger`, `effects`, `user_identity_vault`, `telegram_update_dedup`, `poller_leases` |
| `src/mcp_servers/` | Real FastMCP servers: [telegram_server.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/mcp_servers/telegram_server.py), [sheets_server.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/mcp_servers/sheets_server.py), [calendar_server.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/mcp_servers/calendar_server.py), [invoice_server.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/mcp_servers/invoice_server.py), [whatsapp_server.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/mcp_servers/whatsapp_server.py) |
| `src/channels/` | Unified `handle_inbound` & `resume_hitl_decision` ([base.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/channels/base.py)), Telegram polling/webhook ([telegram.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/channels/telegram.py)), HMAC pseudonym vault ([privacy.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/channels/privacy.py)) |
| `src/scheduler/` | Bounded in-process `ProactiveScheduler` (`daily_owner_digest` 07:30 Amman, >=2h `deposit_followup` HITL cards, reactive `low_stock_trigger`) |
| `src/api/` | FastAPI lifespan + webhook/SSE endpoints ([main.py](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/api/main.py)) + XSS-escaped Arabic RTL Console ([index.html](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/api/static/console/index.html), [app.js](file:///d:/progs/IDE/MainProjs/AI/microcraft/src/api/static/console/app.js)) |

---

## 3. Where Key Invariants Are Verified in Tests

- **Containment & PlanValidator & GuardChains:** `tests/test_agent_runtime.py`
- **Replay-safe Two-Node HITL & Telegram Edit Loops:** `tests/test_hitl_replay_idempotency.py`, `tests/test_telegram_channel.py`
- **Allergy / Injection / Adversarial Defense:** `tests/test_adversarial_unseen.py`, `evals/run_agent_eval.py`
- **Crash-Recovery Drill & Slot Race Compensation:** `tests/test_phase_d_robustness.py`
- **Proactive Scheduler & `/pause` Gate:** `tests/test_proactive_scheduler.py`
