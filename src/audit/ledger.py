"""Append-only SQLite SHA-256 hash-chained audit ledger & idempotency store."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from contracts.schemas import AuditRecord

GENESIS_HASH = "0" * 64


class AuditLedger:
    """Append-only hash-chained ledger plus idempotent HITL dispatch guard."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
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
                    decision_json TEXT
                );

                CREATE TABLE IF NOT EXISTS whatsapp_inbound_dedup (
                    wa_message_id TEXT PRIMARY KEY,
                    sender_phone TEXT NOT NULL,
                    received_at TEXT NOT NULL
                );
                """
            )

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

        with self._connect() as conn:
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
        with self._connect() as conn:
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
        with self._connect() as conn:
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
    ) -> bool:
        """Idempotently register HITL card dispatch by run_id.

        Returns True if this is the first dispatch (caller should send WhatsApp card),
        or False if this run_id was already dispatched (replay-safe no-op).
        """
        now_iso = datetime.now(UTC).isoformat()
        card_json = json.dumps(card_payload, ensure_ascii=False, sort_keys=True, default=str)
        with self._connect() as conn:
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
                    run_id, approval_id, thread_id, card_json, dispatched_at, dispatch_count
                ) VALUES (?, ?, ?, ?, ?, 1)
                """,
                (run_id, approval_id, thread_id, card_json, now_iso),
            )
            conn.commit()
        return True

    def mark_hitl_decision(self, run_id: str, decision_payload: dict[str, Any]) -> None:
        """Record the owner's decision for a dispatched HITL card."""
        decision_json = json.dumps(decision_payload, ensure_ascii=False, sort_keys=True, default=str)
        status = str(decision_payload.get("action", "decided"))
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE hitl_dispatch_guard
                SET decision_status = ?, decision_json = ?
                WHERE run_id = ?
                """,
                (status, decision_json, run_id),
            )
            conn.commit()

    def get_dispatch_record(self, run_id: str) -> dict[str, Any] | None:
        """Retrieve HITL dispatch metadata by run_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM hitl_dispatch_guard WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "run_id": row["run_id"],
            "approval_id": row["approval_id"],
            "thread_id": row["thread_id"],
            "card": json.loads(row["card_json"]),
            "dispatched_at": row["dispatched_at"],
            "dispatch_count": int(row["dispatch_count"]),
            "decision_status": row["decision_status"],
            "decision": json.loads(row["decision_json"]) if row["decision_json"] else None,
        }

    def list_pending_approvals(self) -> list[dict[str, Any]]:
        """List all pending HITL approval cards ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM hitl_dispatch_guard
                WHERE decision_status = 'pending'
                ORDER BY dispatched_at DESC
                """
            ).fetchall()
        return [
            {
                "run_id": r["run_id"],
                "approval_id": r["approval_id"],
                "thread_id": r["thread_id"],
                "card": json.loads(r["card_json"]),
                "dispatched_at": r["dispatched_at"],
                "dispatch_count": int(r["dispatch_count"]),
                "decision_status": r["decision_status"],
            }
            for r in rows
        ]

    def claim_whatsapp_message(self, wa_message_id: str, sender_phone: str) -> bool:
        """Idempotently claim an inbound Meta WhatsApp message ID (wamid) to ignore retries."""
        if not wa_message_id:
            return True
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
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
