"""Pseudonymous identity vault, salted-hash resolution, rate limiting, and /forget erasure."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import secrets
from datetime import UTC, datetime

from src.audit.ledger import AuditLedger
from src.config import Settings


class PseudonymService:
    """Maps raw channel chat IDs to unlinkable salted-hash references.

    Per-user random salts live in `user_identity_vault`. Deleting a user's vault row
    during `/forget` destroys the salt and chat_id mapping, rendering all historical
    records in `decision_audit_log` and `fact_ledger` computationally unlinkable
    without mutating or breaking the append-only SHA-256 audit hash chain.
    """

    def __init__(self, ledger: AuditLedger, settings: Settings) -> None:
        self.ledger = ledger
        self.settings = settings

    def _server_salt(self) -> str:
        env_salt = (self.settings.pseudonym_salt or "").strip()
        if env_salt:
            return env_salt
        return self.ledger.get_or_create_runtime_kv(
            "server_pseudonym_salt", lambda: secrets.token_hex(32)
        )

    def _lookup_key(self, channel: str, raw_chat_id: str) -> str:
        salt = self._server_salt().encode("utf-8")
        msg = f"{channel}:{raw_chat_id}".encode()
        return hmac.new(salt, msg, hashlib.sha256).hexdigest()

    def _compute_pseudonymous_ref(
        self, channel: str, raw_chat_id: str, per_user_salt: str
    ) -> str:
        salt = self._server_salt().encode("utf-8")
        msg = f"{per_user_salt}:{channel}:{raw_chat_id}".encode()
        return hmac.new(salt, msg, hashlib.sha256).hexdigest()[:24]

    def resolve_identity(self, channel: str, raw_chat_id: str) -> tuple[str, str]:
        """Return (pseudonymous_ref, thread_id) creating a vault record if absent."""
        # Pre-compute salt & user ref inputs before acquiring BEGIN IMMEDIATE write lock
        lkey = self._lookup_key(channel, raw_chat_id)
        user_salt = secrets.token_hex(16)
        candidate_pref = self._compute_pseudonymous_ref(channel, raw_chat_id, user_salt)
        now_iso = datetime.now(UTC).isoformat()
        with contextlib.closing(self.ledger._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT pseudonymous_ref FROM user_identity_vault WHERE lookup_key = ?",
                (lkey,),
            ).fetchone()
            if row is not None:
                pref = str(row["pseudonymous_ref"])
                conn.execute(
                    "UPDATE user_identity_vault SET updated_at = ? WHERE lookup_key = ?",
                    (now_iso, lkey),
                )
                conn.commit()
                return pref, f"{channel}:{pref}"

            pref = candidate_pref
            conn.execute(
                """
                INSERT INTO user_identity_vault (
                    lookup_key, channel, raw_chat_id, per_user_salt,
                    pseudonymous_ref, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (lkey, channel, raw_chat_id, user_salt, pref, now_iso, now_iso),
            )
            conn.commit()
        return pref, f"{channel}:{pref}"

    def lookup_chat_id_by_ref(self, channel: str, pseudonymous_ref: str) -> str | None:
        """Resolve an active chat_id from its pseudonymous_ref for outbound delivery."""
        with contextlib.closing(self.ledger._connect()) as conn:
            row = conn.execute(
                """
                SELECT raw_chat_id FROM user_identity_vault
                WHERE channel = ? AND pseudonymous_ref = ?
                LIMIT 1
                """,
                (channel, pseudonymous_ref),
            ).fetchone()
        return str(row["raw_chat_id"]) if row is not None else None

    def mark_group_notified_if_needed(self, channel: str, raw_chat_id: str) -> bool:
        """Return True on first group message (and set flag), False thereafter."""
        self.resolve_identity(channel, raw_chat_id)
        lkey = self._lookup_key(channel, raw_chat_id)
        with contextlib.closing(self.ledger._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT group_notified FROM user_identity_vault WHERE lookup_key = ?",
                (lkey,),
            ).fetchone()
            if row is not None and int(row["group_notified"]) == 1:
                conn.commit()
                return False
            conn.execute(
                "UPDATE user_identity_vault SET group_notified = 1 WHERE lookup_key = ?",
                (lkey,),
            )
            conn.commit()
        return True

    def is_verified_owner(self, channel: str, raw_sender_id: str) -> bool:
        """Verify whether the raw sender ID belongs to the configured owner (or DEMO_MODE owner)."""
        if channel == "telegram":
            owner_id = (self.settings.owner_telegram_chat_id or "").strip()
            if owner_id and raw_sender_id == owner_id:
                return True
            if self.settings.demo_mode:
                lkey = self._lookup_key(channel, raw_sender_id)
                with contextlib.closing(self.ledger._connect()) as conn:
                    row = conn.execute(
                        "SELECT demo_owner_elevated FROM user_identity_vault WHERE lookup_key = ?",
                        (lkey,),
                    ).fetchone()
                if row is not None and int(row["demo_owner_elevated"]) == 1:
                    return True
            return False
        if channel == "whatsapp":
            return raw_sender_id == (self.settings.owner_whatsapp_number or "").strip()
        return False

    def resolve_owner_telegram_chat_id(self) -> str:
        """Return target Telegram chat_id for Owner cards (configured or demo-elevated)."""
        configured = (self.settings.owner_telegram_chat_id or "").strip()
        if configured:
            return configured
        if self.settings.demo_mode:
            with contextlib.closing(self.ledger._connect()) as conn:
                row = conn.execute(
                    """
                    SELECT raw_chat_id FROM user_identity_vault
                    WHERE channel = 'telegram' AND demo_owner_elevated = 1
                    ORDER BY updated_at DESC LIMIT 1
                    """
                ).fetchone()
            if row is not None:
                return str(row["raw_chat_id"])
        return ""

    def elevate_demo_owner(self, channel: str, raw_chat_id: str, code: str) -> bool:
        """Allow one judge account to become owner when DEMO_MODE=true and code matches."""
        if not self.settings.demo_mode:
            return False
        expected = (self.settings.demo_owner_code or "").strip()
        if not expected or not hmac.compare_digest(code.strip(), expected):
            return False
        self.resolve_identity(channel, raw_chat_id)
        lkey = self._lookup_key(channel, raw_chat_id)
        with contextlib.closing(self.ledger._connect()) as conn:
            conn.execute(
                "UPDATE user_identity_vault SET demo_owner_elevated = 1 WHERE lookup_key = ?",
                (lkey,),
            )
            conn.commit()
        return True

    def check_rate_limit(self, channel: str, raw_chat_id: str) -> bool:
        """Enforce per-chat sliding rate limit using lookup_key hash."""
        lkey = self._lookup_key(channel, raw_chat_id)
        return self.ledger.check_and_record_rate_limit(
            channel=channel,
            chat_hash=lkey,
            limit_per_min=self.settings.telegram_rate_limit_per_min,
        )

    def forget_user(self, channel: str, raw_chat_id: str) -> str | None:
        """Delete stored user identity vault entry, returning the wiped thread_id if found."""
        lkey = self._lookup_key(channel, raw_chat_id)
        with contextlib.closing(self.ledger._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT pseudonymous_ref FROM user_identity_vault WHERE lookup_key = ?",
                (lkey,),
            ).fetchone()
            if row is None:
                conn.commit()
                return None
            thread_id = f"{channel}:{row['pseudonymous_ref']}"
            conn.execute("DELETE FROM user_identity_vault WHERE lookup_key = ?", (lkey,))
            conn.execute(
                "DELETE FROM rate_limit_events WHERE channel = ? AND chat_hash = ?",
                (channel, lkey),
            )
            conn.commit()
        self.ledger.expire_thread_pending_cards(thread_id, reason="forgotten")
        return thread_id
