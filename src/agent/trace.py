"""Structured AgentEvents, SSE trace broadcaster, and deterministic watchdog budgets."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections import OrderedDict, defaultdict
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.agent.artifacts import load_behavior_artifacts
from src.audit.ledger import AuditLedger
from src.config import Settings

logger = logging.getLogger(__name__)

AgentEventType = Literal[
    "plan_created",
    "tool_called",
    "tool_result",
    "replan",
    "gate_blocked",
    "guard_blocked",
    "hitl_dispatched",
    "dry_run_report",
    "watchdog_stop",
    "planner_stuck",
    "verification_done",
]


class AgentEvent(BaseModel):
    """Structured telemetry event emitted across JSON logs, OTel, and SSE."""

    event_type: AgentEventType
    thread_id: str
    run_id: str
    plan_id: str
    prompt_version: str
    model_id: str
    policy_version: str
    tool_schema_version: str
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    payload: dict[str, Any] = Field(default_factory=dict)


class TraceBroadcaster:
    """In-memory per-thread pub/sub broadcaster feeding SSE `/api/trace/{thread_id}`."""

    MAX_THREAD_HISTORIES = 200
    MAX_EVENTS_PER_THREAD = 100

    def __init__(self) -> None:
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = defaultdict(list)
        self._recent_events: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
        self._seq: dict[str, int] = {}
        self._artifacts = load_behavior_artifacts()["versions"]

    def emit(
        self,
        *,
        event_type: AgentEventType,
        thread_id: str,
        run_id: str,
        plan_id: str,
        model_id: str,
        payload: dict[str, Any] | None = None,
    ) -> AgentEvent:
        evt = AgentEvent(
            event_type=event_type,
            thread_id=thread_id,
            run_id=run_id,
            plan_id=plan_id,
            prompt_version=self._artifacts["prompt_version"],
            model_id=model_id,
            policy_version=self._artifacts["policy_version"],
            tool_schema_version=self._artifacts["tool_schema_version"],
            payload=payload or {},
        )
        dumped = evt.model_dump()
        seq = self._seq.get(thread_id, 0) + 1
        self._seq[thread_id] = seq
        dumped["seq"] = seq
        logger.info("agent_event %s", json.dumps(dumped, ensure_ascii=False, default=str))
        hist = self._recent_events.setdefault(thread_id, [])
        hist.append(dumped)
        if len(hist) > self.MAX_EVENTS_PER_THREAD:
            del hist[: -self.MAX_EVENTS_PER_THREAD]
        self._recent_events.move_to_end(thread_id)
        # Bound total retained thread histories; never evict a thread with live subscribers.
        while len(self._recent_events) > self.MAX_THREAD_HISTORIES:
            oldest = next(iter(self._recent_events))
            if self._subscribers.get(oldest):
                self._recent_events.move_to_end(oldest)
                break
            self._recent_events.pop(oldest, None)
            self._seq.pop(oldest, None)
        for q in list(self._subscribers.get(thread_id, [])):
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(dumped)
        return evt

    def get_history(self, thread_id: str) -> list[dict[str, Any]]:
        if thread_id in self._recent_events:
            self._recent_events.move_to_end(thread_id)
        return list(self._recent_events.get(thread_id, []))

    def subscribe(self, thread_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self.MAX_EVENTS_PER_THREAD)
        self._subscribers[thread_id].append(q)
        return q

    def unsubscribe(self, thread_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._subscribers.get(thread_id)
        if subs and q in subs:
            subs.remove(q)
        if subs is not None and not subs:
            self._subscribers.pop(thread_id, None)


class WatchdogStopError(RuntimeError):
    """Raised deterministically when step/replan/token/wall-clock/cost budgets exhaust."""

    def __init__(self, reason: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.details = details or {}


class PlannerStuckError(RuntimeError):
    """Raised when plan revision rate limits or replan loops fail to resolve."""

    def __init__(self, reason: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.details = details or {}


class WatchdogTracker:
    """Deterministic external budget tracker (B18, D6) outside LLM control."""

    def __init__(self, settings: Settings) -> None:
        self.max_steps = settings.agent_max_steps
        self.max_replans = settings.agent_max_replans
        self.max_wall_sec = settings.agent_max_wall_sec
        self.max_tokens = settings.agent_max_tokens
        self.max_cost_usd = settings.agent_max_cost_usd
        self.plan_rate_limit = settings.agent_plan_rate_limit_per_min
        self.started_at = time.monotonic()
        self.steps_used = 0
        self.replans_used = 0
        self.tokens_used = 0
        self.estimated_cost_usd = 0.0

    def record_step(self, count: int = 1) -> None:
        self.steps_used += count
        self.check_budgets()

    def record_replan(self) -> None:
        self.replans_used += 1
        if self.replans_used > self.max_replans:
            raise PlannerStuckError(
                f"Replan budget exceeded ({self.replans_used} > {self.max_replans})",
                {"replans_used": self.replans_used, "max_replans": self.max_replans},
            )
        self.check_budgets()

    def record_tokens(self, input_tokens: int, output_tokens: int) -> None:
        total = max(0, int(input_tokens)) + max(0, int(output_tokens))
        self.tokens_used += total
        # Conservative Flash-Lite estimate: ~$0.10 / 1M input + ~$0.40 / 1M output
        self.estimated_cost_usd += (
            max(0, input_tokens) * 0.10 + max(0, output_tokens) * 0.40
        ) / 1_000_000.0
        self.check_budgets()

    def remaining_sec(self) -> float:
        """Seconds left in the wall-clock budget (never negative)."""
        return max(0.0, self.max_wall_sec - (time.monotonic() - self.started_at))

    def check_budgets(self) -> None:
        elapsed = time.monotonic() - self.started_at
        if self.steps_used > self.max_steps:
            raise WatchdogStopError(
                f"Step budget exceeded ({self.steps_used} > {self.max_steps})",
                {"steps_used": self.steps_used, "max_steps": self.max_steps},
            )
        if elapsed > self.max_wall_sec:
            raise WatchdogStopError(
                f"Wall-clock budget exceeded ({elapsed:.2f}s > {self.max_wall_sec:.1f}s)",
                {"elapsed_sec": round(elapsed, 2), "max_wall_sec": self.max_wall_sec},
            )
        if self.tokens_used > self.max_tokens:
            raise WatchdogStopError(
                f"Token budget exceeded ({self.tokens_used} > {self.max_tokens})",
                {"tokens_used": self.tokens_used, "max_tokens": self.max_tokens},
            )
        if self.estimated_cost_usd > self.max_cost_usd:
            raise WatchdogStopError(
                f"Cost budget exceeded (${self.estimated_cost_usd:.4f} > ${self.max_cost_usd:.4f})",
                {"estimated_cost_usd": round(self.estimated_cost_usd, 6)},
            )

    def check_plan_rate_limit(self, ledger: AuditLedger, thread_id: str) -> None:
        """Enforce per-thread plan-revision rate limit (default 15/min)."""
        allowed = ledger.check_and_record_rate_limit(
            channel="agent_plan",
            chat_hash=thread_id,
            limit_per_min=self.plan_rate_limit,
        )
        if not allowed:
            raise PlannerStuckError(
                f"Per-thread plan revision rate limit exceeded ({self.plan_rate_limit}/min)",
                {"thread_id": thread_id, "limit_per_min": self.plan_rate_limit},
            )
