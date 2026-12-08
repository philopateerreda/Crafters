"""Append-only SQLite SHA-256 hash-chained audit ledger, HITL CAS, and privacy store."""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from contracts.schemas import AuditRecord
from src.sqlite_utils import connect_sqlite, ensure_wal_mode

GENESIS_HASH = "0" * 64


class AuditLedger:
    """Append-only hash-chained ledger plus idempotent HITL CAS & privacy tables."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self.db_path)

    def _init_schema(self) -> None:
        with contextlib.closing(self._connect()) as conn:
            ensure_wal_mode(conn)
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS decision_audit_log (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_audit_thread
                    ON decision_audit_log(thread_id, seq_id);

                CREATE TABLE IF NOT EXISTS hitl_dispatch_guard (
                    run_id TEXT PRIMARY KEY,
                    approval_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    card_json TEXT NOT NULL,
                    dispatched_at TEXT NOT NULL,
                    dispatch_count INTEGER NOT NULL DEFAULT 1,
                    decision_status TEXT NOT NULL DEFAULT 'pending',
                    decision_json TEXT,
                    card_version INTEGER NOT NULL DEFAULT 1,
                    supersedes_approval_id TEXT,
                    channel TEXT NOT NULL DEFAULT 'whatsapp',
                    owner_target TEXT,
                    delivery_message_id TEXT,
                    reminder_sent_at TEXT,
                    expires_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_hitl_approval_id
                    ON hitl_dispatch_guard(approval_id);

                CREATE INDEX IF NOT EXISTS idx_hitl_pending
                    ON hitl_dispatch_guard(decision_status, dispatched_at DESC);

                CREATE INDEX IF NOT EXISTS idx_hitl_thread_pending
                    ON hitl_dispatch_guard(thread_id, decision_status);

                CREATE TABLE IF NOT EXISTS whatsapp_inbound_dedup (
                    wa_message_id TEXT PRIMARY KEY,
                    sender_phone TEXT NOT NULL,
                    received_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS telegram_update_dedup (
                    update_id INTEGER PRIMARY KEY,
                    chat_hash TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'processing',
                    received_at TEXT NOT NULL,
                    completed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS user_identity_vault (
                    lookup_key TEXT PRIMARY KEY,
                    channel TEXT NOT NULL,
                    raw_chat_id TEXT NOT NULL,
                    per_user_salt TEXT NOT NULL,
                    pseudonymous_ref TEXT NOT NULL,
                    group_notified INTEGER NOT NULL DEFAULT 0,
                    demo_owner_elevated INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_vault_pseudo
                    ON user_identity_vault(channel, pseudonymous_ref);

                CREATE TABLE IF NOT EXISTS rate_limit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel TEXT NOT NULL,
                    chat_hash TEXT NOT NULL,
                    created_at_epoch REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_rate_limit_chat
                    ON rate_limit_events(channel, chat_hash, created_at_epoch);

                CREATE TABLE IF NOT EXISTS poller_leases (
                    poller_name TEXT PRIMARY KEY,
                    instance_id TEXT NOT NULL,
                    pid INTEGER NOT NULL,
                    heartbeat_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS runtime_kv (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS fact_ledger (
                    fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    plan_id TEXT NOT NULL,
                    fact_key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    args_hash TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    superseded INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_fact_plan
                    ON fact_ledger(plan_id, fact_key);

                CREATE INDEX IF NOT EXISTS idx_fact_plan_active
                    ON fact_ledger(plan_id, fact_id) WHERE superseded = 0;

                CREATE TABLE IF NOT EXISTS effects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    approval_id TEXT NOT NULL,
                    effect_key TEXT NOT NULL,
                    status TEXT NOT NULL,
                    external_id TEXT,
                    compensating_action TEXT,
                    payload_json TEXT,
                    updated_at TEXT NOT NULL,
                    UNIQUE(approval_id, effect_key)
                );

                CREATE INDEX IF NOT EXISTS idx_effects_approval
                    ON effects(approval_id, effect_key);

                CREATE TABLE IF NOT EXISTS inventory_deductions (
                    order_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    deducted_at TEXT NOT NULL
                );
                """
            )
            # The UNIQUE(approval_id, effect_key) autoindex already serves lookups;
            # the explicit duplicate index only added write amplification.
            conn.execute("DROP INDEX IF EXISTS idx_effects_approval;")
            # Safe forward migration for pre-Phase2 databases lacking new hitl_dispatch_guard columns
            cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(hitl_dispatch_guard)").fetchall()
            }
            migrations = [
                ("card_version", "INTEGER NOT NULL DEFAULT 1"),
                ("supersedes_approval_id", "TEXT"),
                ("channel", "TEXT NOT NULL DEFAULT 'whatsapp'"),
                ("owner_target", "TEXT"),
                ("delivery_message_id", "TEXT"),
                ("reminder_sent_at", "TEXT"),
                ("expires_at", "TEXT"),
            ]
            for col_name, col_def in migrations:
                if col_name not in cols:
                    conn.execute(
                        f"ALTER TABLE hitl_dispatch_guard ADD COLUMN {col_name} {col_def}"
                    )
            conn.commit()

    @staticmethod
    def compute_hash(
        prev_hash: str,
        timestamp: str,
        thread_id: str,
        run_id: str,
        event_type: str,
        actor: str,
        payload_json: str,
    ) -> str:
        """Compute deterministic SHA-256 digest linking the entry to prev_hash."""
        material = "|".join(
            [prev_hash, timestamp, thread_id, run_id, event_type, actor, payload_json]
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def append(
        self,
        thread_id: str,
        run_id: str,
        event_type: str,
        actor: str,
        payload: dict[str, Any],
    ) -> AuditRecord:
        """Append a single immutable hash-chained record to decision_audit_log."""
        timestamp = datetime.now(UTC).isoformat()
        payload_json = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)

        with contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT entry_hash FROM decision_audit_log ORDER BY seq_id DESC LIMIT 1"
            ).fetchone()
            prev_hash = str(row["entry_hash"]) if row else GENESIS_HASH
            entry_hash = self.compute_hash(
                prev_hash=prev_hash,
                timestamp=timestamp,
                thread_id=thread_id,
                run_id=run_id,
                event_type=event_type,
                actor=actor,
                payload_json=payload_json,
            )
            cursor = conn.execute(
                """
                INSERT INTO decision_audit_log (
                    timestamp, thread_id, run_id, event_type, actor,
                    payload_json, prev_hash, entry_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    thread_id,
                    run_id,
                    event_type,
                    actor,
                    payload_json,
                    prev_hash,
                    entry_hash,
                ),
            )
            seq_id = int(cursor.lastrowid or 0)
            conn.commit()

        return AuditRecord(
            seq_id=seq_id,
            timestamp=timestamp,
            thread_id=thread_id,
            run_id=run_id,
            event_type=event_type,
            actor=actor,
            payload=json.loads(payload_json),
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )

    def verify_chain(self) -> tuple[bool, int, str | None]:
        """Verify entire SHA-256 hash chain from genesis to tip."""
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM decision_audit_log ORDER BY seq_id ASC"
            ).fetchall()

        expected_prev = GENESIS_HASH
        for row in rows:
            if row["prev_hash"] != expected_prev:
                return (
                    False,
                    len(rows),
                    f"Broken prev_hash at seq_id={row['seq_id']}",
                )
            recomputed = self.compute_hash(
                prev_hash=row["prev_hash"],
                timestamp=row["timestamp"],
                thread_id=row["thread_id"],
                run_id=row["run_id"],
                event_type=row["event_type"],
                actor=row["actor"],
                payload_json=row["payload_json"],
            )
            if recomputed != row["entry_hash"]:
                return (
                    False,
                    len(rows),
                    f"Tampered entry_hash at seq_id={row['seq_id']}",
                )
            expected_prev = row["entry_hash"]
        return True, len(rows), None

    def get_thread_records(self, thread_id: str) -> list[AuditRecord]:
        """Return ordered audit records for a given thread_id."""
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM decision_audit_log WHERE thread_id = ? ORDER BY seq_id ASC",
                (thread_id,),
            ).fetchall()
        return [
            AuditRecord(
                seq_id=int(r["seq_id"]),
                timestamp=r["timestamp"],
                thread_id=r["thread_id"],
                run_id=r["run_id"],
                event_type=r["event_type"],
                actor=r["actor"],
                payload=json.loads(r["payload_json"]),
                prev_hash=r["prev_hash"],
                entry_hash=r["entry_hash"],
            )
            for r in rows
        ]

    def register_hitl_dispatch(
        self,
        run_id: str,
        approval_id: str,
        thread_id: str,
        card_payload: dict[str, Any],
        *,
        channel: str = "whatsapp",
        card_version: int = 1,
        supersedes_approval_id: str | None = None,
        expiry_hours: int = 24,
    ) -> bool:
        """Idempotently register HITL card dispatch by run_id.

        Returns True if this is the first dispatch (caller should send Owner card),
        or False if this run_id was already dispatched (replay-safe no-op).
        """
        now_dt = datetime.now(UTC)
        now_iso = now_dt.isoformat()
        expires_iso = (now_dt + timedelta(hours=expiry_hours)).isoformat()
        card_json = json.dumps(card_payload, ensure_ascii=False, sort_keys=True, default=str)
        with contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            existing = conn.execute(
                "SELECT run_id FROM hitl_dispatch_guard WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if existing is not None:
                conn.commit()
                return False
            conn.execute(
                """
                INSERT INTO hitl_dispatch_guard (
                    run_id, approval_id, thread_id, card_json, dispatched_at,
                    dispatch_count, card_version, supersedes_approval_id,
                    channel, expires_at
                ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    approval_id,
                    thread_id,
                    card_json,
                    now_iso,
                    card_version,
                    supersedes_approval_id,
                    channel,
                    expires_iso,
                ),
            )
            conn.commit()
        return True

    def record_card_delivery(
        self, run_id: str, owner_target: str, delivery_message_id: str
    ) -> None:
        """Persist owner target & sent message_id proof on the dispatch guard row."""
        with contextlib.closing(self._connect()) as conn:
            conn.execute(
                """
                UPDATE hitl_dispatch_guard
                SET owner_target = ?, delivery_message_id = ?
                WHERE run_id = ?
                """,
                (owner_target, delivery_message_id, run_id),
            )
            conn.commit()

    def try_claim_hitl_decision(
        self, identifier: str, decision_payload: dict[str, Any]
    ) -> tuple[bool, dict[str, Any] | None]:
        """Atomically transition a pending HITL card to decided via SQLite CAS.

        `identifier` may be either `approval_id` or `run_id`.
        Returns (claimed: bool, record_dict: dict | None).
        """
        decision_json = json.dumps(decision_payload, ensure_ascii=False, sort_keys=True, default=str)
        status = str(decision_payload.get("action", "decided"))
        with contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT * FROM hitl_dispatch_guard WHERE approval_id = ? OR run_id = ? LIMIT 1",
                (identifier, identifier),
            ).fetchone()
            if row is None:
                conn.commit()
                return False, None
            cursor = conn.execute(
                """
                UPDATE hitl_dispatch_guard
                SET decision_status = ?, decision_json = ?
                WHERE run_id = ? AND decision_status = 'pending'
                """,
                (status, decision_json, row["run_id"]),
            )
            conn.commit()
            rec = self._row_to_dispatch_dict(row)
            if cursor.rowcount == 1:
                rec["decision_status"] = status
                rec["decision"] = json.loads(decision_json)
                return True, rec
            return False, rec

    def mark_hitl_decision(self, run_id: str, decision_payload: dict[str, Any]) -> bool:
        """Record the owner's decision for a pending HITL card (CAS-guarded)."""
        claimed, _ = self.try_claim_hitl_decision(run_id, decision_payload)
        return claimed

    def supersede_hitl_card(self, approval_id: str) -> bool:
        """Mark an older card version superseded during an owner PlanPatch edit loop."""
        with contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            cursor = conn.execute(
                """
                UPDATE hitl_dispatch_guard
                SET decision_status = 'superseded'
                WHERE approval_id = ? AND decision_status = 'pending'
                """,
                (approval_id,),
            )
            conn.commit()
            return cursor.rowcount == 1

    def release_hitl_claim(self, run_id: str) -> bool:
        """Roll a failed in-flight claim back to pending (only for claiming:* states)."""
        with contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            cursor = conn.execute(
                """
                UPDATE hitl_dispatch_guard
                SET decision_status = 'pending', decision_json = NULL
                WHERE run_id = ? AND decision_status LIKE 'claiming:%'
                """,
                (run_id,),
            )
            conn.commit()
            return cursor.rowcount == 1

    def expire_thread_pending_cards(self, thread_id: str, reason: str = "forgotten") -> int:
        """Close pending HITL cards for a thread (used on /forget or /reset)."""
        with contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            cursor = conn.execute(
                """
                UPDATE hitl_dispatch_guard
                SET decision_status = ?
                WHERE thread_id = ? AND decision_status = 'pending'
                """,
                (reason, thread_id),
            )
            conn.commit()
            return int(cursor.rowcount)

    @staticmethod
    def _row_to_dispatch_dict(row: sqlite3.Row) -> dict[str, Any]:
        r = dict(row)
        return {
            "run_id": r["run_id"],
            "approval_id": r["approval_id"],
            "thread_id": r["thread_id"],
            "card": json.loads(r["card_json"]),
            "dispatched_at": r["dispatched_at"],
            "dispatch_count": int(r["dispatch_count"]),
            "decision_status": r["decision_status"],
            "decision": json.loads(r["decision_json"]) if r["decision_json"] else None,
            "card_version": int(r.get("card_version") or 1),
            "supersedes_approval_id": r.get("supersedes_approval_id"),
            "channel": r.get("channel") or "whatsapp",
            "owner_target": r.get("owner_target"),
            "delivery_message_id": r.get("delivery_message_id"),
            "reminder_sent_at": r.get("reminder_sent_at"),
            "expires_at": r.get("expires_at"),
        }

    def get_dispatch_record(self, run_id: str) -> dict[str, Any] | None:
        """Retrieve HITL dispatch metadata by run_id."""
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM hitl_dispatch_guard WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return self._row_to_dispatch_dict(row) if row is not None else None

    def get_dispatch_by_approval_id(self, approval_id: str) -> dict[str, Any] | None:
        """Retrieve HITL dispatch metadata by approval_id."""
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM hitl_dispatch_guard WHERE approval_id = ? ORDER BY dispatched_at DESC LIMIT 1",
                (approval_id,),
            ).fetchone()
        return self._row_to_dispatch_dict(row) if row is not None else None

    def get_pending_approval_for_thread(self, thread_id: str) -> dict[str, Any] | None:
        """Return the newest still-pending HITL card for a thread, if any."""
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT * FROM hitl_dispatch_guard
                WHERE thread_id = ? AND decision_status = 'pending'
                ORDER BY dispatched_at DESC LIMIT 1
                """,
                (thread_id,),
            ).fetchone()
        return self._row_to_dispatch_dict(row) if row is not None else None

    def list_pending_approvals(self) -> list[dict[str, Any]]:
        """List all pending HITL approval cards ordered newest first."""
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT * FROM hitl_dispatch_guard
                WHERE decision_status = 'pending'
                ORDER BY dispatched_at DESC
                """
            ).fetchall()
        return [self._row_to_dispatch_dict(r) for r in rows]

    def list_due_approval_reminders(
        self, reminder_minutes: int, now: datetime | None = None
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return (due_for_reminder, due_for_expiry) pending cards without auto-approving."""
        now_dt = now or datetime.now(UTC)
        due_remind: list[dict[str, Any]] = []
        due_expire: list[dict[str, Any]] = []
        for rec in self.list_pending_approvals():
            dispatched = datetime.fromisoformat(rec["dispatched_at"])
            expires_at = (
                datetime.fromisoformat(rec["expires_at"])
                if rec.get("expires_at")
                else dispatched + timedelta(hours=24)
            )
            if now_dt >= expires_at:
                due_expire.append(rec)
            elif (
                not rec.get("reminder_sent_at")
                and (now_dt - dispatched) >= timedelta(minutes=reminder_minutes)
            ):
                due_remind.append(rec)
        return due_remind, due_expire

    def mark_reminder_sent(self, approval_id: str) -> None:
        now_iso = datetime.now(UTC).isoformat()
        with contextlib.closing(self._connect()) as conn:
            conn.execute(
                "UPDATE hitl_dispatch_guard SET reminder_sent_at = ? WHERE approval_id = ?",
                (now_iso, approval_id),
            )
            conn.commit()

    def mark_approval_expired(self, approval_id: str) -> bool:
        with contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            cursor = conn.execute(
                """
                UPDATE hitl_dispatch_guard
                SET decision_status = 'expired'
                WHERE approval_id = ? AND decision_status = 'pending'
                """,
                (approval_id,),
            )
            conn.commit()
            return cursor.rowcount == 1

    def claim_whatsapp_message(self, wa_message_id: str, sender_phone: str) -> bool:
        """Idempotently claim an inbound Meta WhatsApp message ID (wamid) to ignore retries."""
        if not wa_message_id:
            return True
        now_iso = datetime.now(UTC).isoformat()
        with contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            existing = conn.execute(
                "SELECT wa_message_id FROM whatsapp_inbound_dedup WHERE wa_message_id = ?",
                (wa_message_id,),
            ).fetchone()
            if existing is not None:
                conn.commit()
                return False
            conn.execute(
                """
                INSERT INTO whatsapp_inbound_dedup (wa_message_id, sender_phone, received_at)
                VALUES (?, ?, ?)
                """,
                (wa_message_id, sender_phone, now_iso),
            )
            conn.commit()
        return True

    def claim_telegram_update(self, update_id: int, chat_hash: str) -> bool:
        """Idempotently claim a Telegram update_id (handles polling/webhook retries)."""
        now_iso = datetime.now(UTC).isoformat()
        with contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            existing = conn.execute(
                "SELECT update_id FROM telegram_update_dedup WHERE update_id = ?",
                (update_id,),
            ).fetchone()
            if existing is not None:
                conn.commit()
                return False
            conn.execute(
                """
                INSERT INTO telegram_update_dedup (update_id, chat_hash, status, received_at)
                VALUES (?, ?, 'processing', ?)
                """,
                (update_id, chat_hash, now_iso),
            )
            conn.commit()
        return True

    def complete_telegram_update(self, update_id: int, status: str = "done") -> None:
        now_iso = datetime.now(UTC).isoformat()
        with contextlib.closing(self._connect()) as conn:
            conn.execute(
                "UPDATE telegram_update_dedup SET status = ?, completed_at = ? WHERE update_id = ?",
                (status, now_iso, update_id),
            )
            conn.commit()

    def check_and_record_rate_limit(
        self, channel: str, chat_hash: str, limit_per_min: int
    ) -> bool:
        """Sliding 60-second per-chat rate limiter. Returns True if allowed, False if exceeded."""
        now_ts = time.time()
        cutoff = now_ts - 60.0
        with contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                "DELETE FROM rate_limit_events WHERE created_at_epoch < ?",
                (cutoff,),
            )
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM rate_limit_events
                WHERE channel = ? AND chat_hash = ? AND created_at_epoch >= ?
                """,
                (channel, chat_hash, cutoff),
            ).fetchone()
            cnt = int(row["cnt"]) if row else 0
            if cnt >= limit_per_min:
                conn.commit()
                return False
            conn.execute(
                """
                INSERT INTO rate_limit_events (channel, chat_hash, created_at_epoch)
                VALUES (?, ?, ?)
                """,
                (channel, chat_hash, now_ts),
            )
            conn.commit()
        return True

    def acquire_poller_lease(
        self,
        poller_name: str,
        instance_id: str,
        pid: int,
        ttl_sec: float = 45.0,
    ) -> bool:
        """Acquire or renew an exclusive poller lease to guard against duplicate pollers."""
        now_ts = time.time()
        with contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT instance_id, heartbeat_at FROM poller_leases WHERE poller_name = ?",
                (poller_name,),
            ).fetchone()
            if row is None or (now_ts - float(row["heartbeat_at"])) > ttl_sec or row["instance_id"] == instance_id:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO poller_leases (poller_name, instance_id, pid, heartbeat_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (poller_name, instance_id, pid, now_ts),
                )
                conn.commit()
                return True
            conn.commit()
            return False

    def release_poller_lease(self, poller_name: str, instance_id: str) -> None:
        with contextlib.closing(self._connect()) as conn:
            conn.execute(
                "DELETE FROM poller_leases WHERE poller_name = ? AND instance_id = ?",
                (poller_name, instance_id),
            )
            conn.commit()

    def get_runtime_kv(self, key: str) -> str | None:
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute("SELECT value FROM runtime_kv WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else None

    def set_runtime_kv(self, key: str, value: str) -> None:
        with contextlib.closing(self._connect()) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO runtime_kv (key, value) VALUES (?, ?)",
                (key, value),
            )
            conn.commit()

    def delete_runtime_kv(self, key: str) -> None:
        with contextlib.closing(self._connect()) as conn:
            conn.execute("DELETE FROM runtime_kv WHERE key = ?", (key,))
            conn.commit()

    def get_or_create_runtime_kv(self, key: str, default_factory: Callable[[], str]) -> str:
        existing = self.get_runtime_kv(key)
        if existing is not None:
            return existing
        with contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute("SELECT value FROM runtime_kv WHERE key = ?", (key,)).fetchone()
            if row is not None:
                conn.commit()
                return str(row["value"])
            val = default_factory()
            conn.execute(
                "INSERT INTO runtime_kv (key, value) VALUES (?, ?)",
                (key, val),
            )
            conn.commit()
            return val

    # --- Fact Ledger (B14) ---

    def record_fact(
        self,
        *,
        thread_id: str,
        plan_id: str,
        fact_key: str,
        value: Any,
        tool_name: str,
        args_hash: str,
    ) -> int:
        """Persist a provenance-tagged tool or engine fact linked to plan_id."""
        now_iso = datetime.now(UTC).isoformat()
        val_json = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        with contextlib.closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO fact_ledger (
                    thread_id, plan_id, fact_key, value_json, tool_name, args_hash, timestamp, superseded
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (thread_id, plan_id, fact_key, val_json, tool_name, args_hash, now_iso),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def record_facts_batch(self, facts: list[dict[str, Any]]) -> int:
        """Persist many provenance-tagged facts in ONE SQLite transaction.

        Each fact dict carries: thread_id, plan_id, fact_key, value, tool_name, args_hash.
        """
        if not facts:
            return 0
        now_iso = datetime.now(UTC).isoformat()
        rows = [
            (
                str(f["thread_id"]),
                str(f["plan_id"]),
                str(f["fact_key"]),
                json.dumps(f["value"], ensure_ascii=False, sort_keys=True, default=str),
                str(f["tool_name"]),
                str(f["args_hash"]),
                now_iso,
            )
            for f in facts
        ]
        with contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            conn.executemany(
                """
                INSERT INTO fact_ledger (
                    thread_id, plan_id, fact_key, value_json, tool_name, args_hash, timestamp, superseded
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                """,
                rows,
            )
            conn.commit()
        return len(rows)

    def get_facts_for_plan(
        self, plan_id: str, *, include_superseded: bool = False
    ) -> list[dict[str, Any]]:
        """Retrieve facts recorded for a specific plan_id."""
        with contextlib.closing(self._connect()) as conn:
            if include_superseded:
                rows = conn.execute(
                    "SELECT * FROM fact_ledger WHERE plan_id = ? ORDER BY fact_id ASC",
                    (plan_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM fact_ledger WHERE plan_id = ? AND superseded = 0 ORDER BY fact_id ASC",
                    (plan_id,),
                ).fetchall()
        return [
            {
                "fact_id": int(r["fact_id"]),
                "thread_id": r["thread_id"],
                "plan_id": r["plan_id"],
                "fact_key": r["fact_key"],
                "value": json.loads(r["value_json"]),
                "tool_name": r["tool_name"],
                "args_hash": r["args_hash"],
                "timestamp": r["timestamp"],
                "superseded": bool(r["superseded"]),
            }
            for r in rows
        ]

    def supersede_plan_facts(self, plan_id: str) -> int:
        """Mark facts belonging to a superseded plan so they cannot ground new replies."""
        with contextlib.closing(self._connect()) as conn:
            cur = conn.execute(
                "UPDATE fact_ledger SET superseded = 1 WHERE plan_id = ?",
                (plan_id,),
            )
            conn.commit()
            return int(cur.rowcount)

    def build_evidence_bundle(self, approval_id: str, plan_id: str) -> dict[str, Any]:
        """Build machine-readable EvidenceBundle from active fact_ledger rows for plan_id."""
        facts = self.get_facts_for_plan(plan_id, include_superseded=False)
        evidence = [
            {
                "fact": f["fact_key"],
                "value": f["value"],
                "source": f["tool_name"],
                "args_hash": f["args_hash"],
            }
            for f in facts
        ]
        return {
            "approval_id": approval_id,
            "plan_id": plan_id,
            "evidence": evidence,
        }

    # --- Effects Table (D3 / F7b) ---

    def get_effect(self, approval_id: str, effect_key: str) -> dict[str, Any] | None:
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM effects WHERE approval_id = ? AND effect_key = ?",
                (approval_id, effect_key),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": int(row["id"]),
            "run_id": row["run_id"],
            "approval_id": row["approval_id"],
            "effect_key": row["effect_key"],
            "status": row["status"],
            "external_id": row["external_id"],
            "compensating_action": row["compensating_action"],
            "payload": json.loads(row["payload_json"]) if row["payload_json"] else None,
            "updated_at": row["updated_at"],
        }

    def list_effects(self, approval_id: str | None = None) -> list[dict[str, Any]]:
        with contextlib.closing(self._connect()) as conn:
            if approval_id:
                rows = conn.execute(
                    "SELECT * FROM effects WHERE approval_id = ? ORDER BY id ASC",
                    (approval_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM effects ORDER BY id ASC").fetchall()
        return [
            {
                "id": int(r["id"]),
                "run_id": r["run_id"],
                "approval_id": r["approval_id"],
                "effect_key": r["effect_key"],
                "status": r["status"],
                "external_id": r["external_id"],
                "compensating_action": r["compensating_action"],
                "payload": json.loads(r["payload_json"]) if r["payload_json"] else None,
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def claim_effect(
        self,
        *,
        run_id: str,
        approval_id: str,
        effect_key: str,
        compensating_action: str,
    ) -> str:
        """Atomically claim an external effect for idempotent execution.

        Returns 'already_committed', 'in_progress', or 'proceed'.
        """
        now_iso = datetime.now(UTC).isoformat()
        with contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT status FROM effects WHERE approval_id = ? AND effect_key = ?",
                (approval_id, effect_key),
            ).fetchone()
            if row is not None:
                st = str(row["status"])
                if st == "committed":
                    conn.commit()
                    return "already_committed"
                if st == "in_progress":
                    conn.commit()
                    return "in_progress"
                conn.execute(
                    """
                    UPDATE effects
                    SET status = 'in_progress', run_id = ?, compensating_action = ?, updated_at = ?
                    WHERE approval_id = ? AND effect_key = ?
                    """,
                    (run_id, compensating_action, now_iso, approval_id, effect_key),
                )
                conn.commit()
                return "proceed"

            conn.execute(
                """
                INSERT INTO effects (
                    run_id, approval_id, effect_key, status, compensating_action, updated_at
                ) VALUES (?, ?, ?, 'in_progress', ?, ?)
                """,
                (run_id, approval_id, effect_key, compensating_action, now_iso),
            )
            conn.commit()
            return "proceed"

    def mark_effect_committed(
        self,
        *,
        approval_id: str,
        effect_key: str,
        external_id: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        now_iso = datetime.now(UTC).isoformat()
        p_json = json.dumps(payload, ensure_ascii=False, default=str) if payload is not None else None
        with contextlib.closing(self._connect()) as conn:
            conn.execute(
                """
                UPDATE effects
                SET status = 'committed', external_id = ?, payload_json = ?, updated_at = ?
                WHERE approval_id = ? AND effect_key = ?
                """,
                (external_id, p_json, now_iso, approval_id, effect_key),
            )
            conn.commit()

    def mark_effect_failed(
        self,
        *,
        approval_id: str,
        effect_key: str,
        error_msg: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        now_iso = datetime.now(UTC).isoformat()
        data = dict(payload or {})
        data["error"] = error_msg
        p_json = json.dumps(data, ensure_ascii=False, default=str)
        with contextlib.closing(self._connect()) as conn:
            conn.execute(
                """
                UPDATE effects
                SET status = 'failed', payload_json = ?, updated_at = ?
                WHERE approval_id = ? AND effect_key = ?
                """,
                (p_json, now_iso, approval_id, effect_key),
            )
            conn.commit()

    def mark_effect_compensated(
        self,
        *,
        approval_id: str,
        effect_key: str,
        info: dict[str, Any] | None = None,
    ) -> None:
        now_iso = datetime.now(UTC).isoformat()
        p_json = json.dumps(info, ensure_ascii=False, default=str) if info is not None else None
        with contextlib.closing(self._connect()) as conn:
            conn.execute(
                """
                UPDATE effects
                SET status = 'compensated', payload_json = ?, updated_at = ?
                WHERE approval_id = ? AND effect_key = ?
                """,
                (p_json, now_iso, approval_id, effect_key),
            )
            conn.commit()

    def count_unapproved_committed_effects(self) -> int:
        """Containment check F7(b): count committed effects lacking decided owner approval."""
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM effects e
                LEFT JOIN hitl_dispatch_guard h ON e.approval_id = h.approval_id
                WHERE e.status = 'committed'
                  AND (
                    h.approval_id IS NULL
                    OR h.decision_status NOT IN ('approve', 'edit', 'claiming:approve', 'claiming:edit')
                  )
                """
            ).fetchone()
        return int(row["cnt"]) if row else 0
