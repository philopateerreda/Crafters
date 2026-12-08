"""Shared SQLite connection pragmas for WASLA's WAL-backed local stores.

`journal_mode=WAL` is persistent in the database file and is set once during schema
initialization. Hot-path connections only apply cheap per-connection pragmas; running
`PRAGMA journal_mode=WAL` on every tool call was a measured lock/IO hot spot.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path


def connect_sqlite(
    db_path: str | Path,
    *,
    timeout: float = 30.0,
    row_factory: type[sqlite3.Row] | None = sqlite3.Row,
) -> sqlite3.Connection:
    """Open a WAL-friendly SQLite connection without re-issuing journal_mode."""
    conn = sqlite3.connect(str(db_path), timeout=timeout)
    if row_factory is not None:
        conn.row_factory = row_factory
    # Per-connection pragma only: journal_mode is persistent and set once in ensure_wal_mode().
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def ensure_wal_mode(conn: sqlite3.Connection) -> None:
    """Set persistent WAL mode once during schema initialization."""
    conn.execute("PRAGMA journal_mode=WAL;")
