# Architecture Decision Records (`docs/DECISIONS.md`)

Lightweight ADRs documenting non-obvious design choices across Phase 2.

---

## ADR-001: Cryptographic `/forget` Unlinkability with Immutable Audit Chain (`A6`)
- **Status:** Accepted (Phase A)
- **Context:** `decision_audit_log` is an append-only SHA-256 hash chain whose `entry_hash` covers `thread_id`. Mutating or deleting `thread_id` inside `decision_audit_log` on `/forget` would break `verify_chain()`. Yet `/forget` requires deleting stored user identity and rendering historical audit/fact hashes unlinkable to that user.
- **Decision:** Introduce `user_identity_vault` keyed by `HMAC(server_salt, channel:raw_chat_id)` storing a random per-user `per_user_salt`, `pseudonymous_ref = HMAC(server_salt, per_user_salt:channel:raw_chat_id)[:24]`, and `raw_chat_id` solely while active. Audit and fact ledgers store only `thread_id = f"{channel}:{pseudonymous_ref}"`. Executing `/forget` or `scripts/purge_runtime_data.py --user` deletes the `user_identity_vault` row (destroying `per_user_salt` and `raw_chat_id`), wipes LangGraph checkpoints/drafts, and expires pending HITL cards without mutating `decision_audit_log`.
- **Consequences:** `verify_chain()` stays 100% valid forever, while re-linking historical ledger entries to a forgotten user becomes computationally infeasible even with `PSEUDONYM_SALT` and `raw_chat_id`. If `PSEUDONYM_SALT` is unset in `.env`, a random 32-byte salt is generated and stored in SQLite `runtime_kv`.

## ADR-002: Two-Node HITL Edit Loop via `recompute_hitl_patch_node` (`A4`, `B16`)
- **Status:** Accepted (Phase A)
- **Context:** `AGENTS.md` requires a strict two-node HITL split (`dispatch_approval_card_node` -> `await_owner_decision_node`), while `A4`/`B16` require Telegram ForceReply edits (`PlanPatch`) to recompute everything deterministically, mark the prior card `superseded`, and dispatch a new card version (`v2`) for explicit owner approval. Meanwhile, existing console tests submit direct numeric `OwnerDecision(action="edit", edited_total_jod=...)` expecting immediate execution.
- **Decision:** Add `recompute_only: bool = False` to `OwnerDecision` and a separate `recompute_hitl_patch` node. When `action == "edit"` and `recompute_only=True` (Telegram ForceReply & Phase B `PlanPatch`), `await_owner_decision_node` routes to `recompute_hitl_patch`, which marks the prior `approval_id` `superseded`, finalizes the old Telegram card, deterministically recomputes totals/slots/BOM under a new `run_id` and `card_version`, and routes back into `dispatch_approval_card -> await_owner_decision`. Direct structured console overrides (`recompute_only=False`) preserve existing single-step resume parity.
- **Consequences:** Preserves the strict two-node HITL invariant (`await_owner_decision_node` executes only `interrupt()` + validation), guarantees recomputed cards are explicitly approved before external writes, and maintains 100% backward compatibility with existing tests.

## ADR-003: Single-Agent Planner + Deterministic Executor vs. Multi-Agent Swarms (`F8`)
- **Status:** Accepted (Phase E)
- **Context:** Phase 2 requires runtime planning, parallel read/compute tool calls, compound multi-intent handling, and strict write containment. A competing option was spawning multiple specialized sub-agents (Menu Agent, Scheduler Agent, Reply Agent) communicating over message queues.
- **Decision:** Keep a single phase-scoped `GeminiPlanner` paired with deterministic `PlanValidator`, `GuardChain`, parallel asyncio `PlanExecutor`, and the existing two-node HITL subgraph.
- **Consequences:** All inter-tool dependencies resolve inside one schema-validated `AgentPlan` DAG (eliminating cross-agent handoff latency, duplicate prompt tokens, and emergent prompt-injection propagation between agents). Measured latency remains 1–2 LLM calls per turn instead of 4–6, keeping per-order inference under ~$0.004 while preserving 100% structural containment (`F7`) and auditability (`fact_ledger` + `effects`).

## ADR-004: Structured Gemini Plan DTO with JSON String Args (`B2`, `B3`)
- **Status:** Accepted (Phase E)
- **Context:** Live `google-genai` structured output (`response_schema`) rejects untyped open dictionaries (`dict[str, Any]`) inside nested OpenAPI tool/plan schemas, while `gemini-2.5-flash-lite` returned `404 NOT_FOUND` during Step 0 live probes.
- **Decision:** Default `GEMINI_PLANNER_MODEL` to `gemini-3.5-flash-lite` (verified live with `tools + response_schema`) and use `_GeminiPlanDTO` where each `PlanStep` carries typed strings (`id`, `tool`, `args_json`, `why`, `depends_on`), parsed and strictly re-validated locally against each tool's Pydantic `args_schema` inside `PlanValidator` with automatic 1-attempt validation feedback retry.
- **Consequences:** Guarantees strict schema decoding on live Gemini Flash-Lite models without sacrificing per-tool Pydantic argument validation or deterministic fallback parity.
