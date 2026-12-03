#!/usr/bin/env python3
"""Zero-PII guard for MicroCraft repository.

Ensures no real Jordanian personal phone numbers or personal emails appear anywhere
in code, datasets, samples, tests, or documentation.
Allowed synthetic Jordanian mobile range: 0790000001 through 0790000999
(and +962790000001 through +962790000999).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "data/runtime",
    "node_modules",
}

SKIP_SUFFIXES = {
    ".db",
    ".db-shm",
    ".db-wal",
    ".sqlite",
    ".sqlite3",
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".ogg",
    ".opus",
    ".wav",
    ".mp3",
    ".pyc",
    ".pyo",
}

# Matches local 07[789]xxxxxxx or international +9627[789]xxxxxxx / 9627[789]xxxxxxx
JO_PHONE_RE = re.compile(r"(?<!\d)(?:\+?962[\s\-]?|0)(7[789][\s\-]?\d{7})(?!\d)")

# Matches personal email addresses on common consumer domains
PERSONAL_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@(?:gmail|yahoo|hotmail|outlook|live|icloud)\.com\b",
    re.IGNORECASE,
)


def is_allowed_synthetic_phone(digits_after_prefix: str) -> bool:
    """Return True iff normalized 9-digit suffix (7XXXXXXXX) is inside 790000001..790000999."""
    compact = re.sub(r"[\s\-]", "", digits_after_prefix)
    if len(compact) != 9 or not compact.isdigit():
        return False
    num = int(compact)
    return 790000000 <= num <= 790000999


def should_skip(path: Path) -> bool:
    """Determine if a file should be excluded from PII scanning."""
    rel_parts = path.relative_to(ROOT_DIR).parts
    for i in range(len(rel_parts)):
        prefix = "/".join(rel_parts[: i + 1])
        if rel_parts[i] in SKIP_DIRS or prefix in SKIP_DIRS:
            return True
    if path.suffix.lower() in SKIP_SUFFIXES:
        return True
    return path.name == "pii_guard.py"


def scan_file(path: Path) -> list[str]:
    """Scan a single file for non-synthetic Jordanian phones or personal emails."""
    violations: list[str] = []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return violations

    rel = path.relative_to(ROOT_DIR).as_posix()
    for line_no, line in enumerate(text.splitlines(), start=1):
        for match in JO_PHONE_RE.finditer(line):
            suffix = match.group(1)
            if not is_allowed_synthetic_phone(suffix):
                violations.append(
                    f"{rel}:{line_no} [Real/Non-Synthetic JO Phone] {match.group(0)}"
                )
        for match in PERSONAL_EMAIL_RE.finditer(line):
            violations.append(f"{rel}:{line_no} [Personal Email] {match.group(0)}")
    return violations


def main() -> int:
    """Run PII guard across the repository."""
    all_violations: list[str] = []
    for path in sorted(ROOT_DIR.rglob("*")):
        if not path.is_file() or should_skip(path):
            continue
        all_violations.extend(scan_file(path))

    if all_violations:
        print(f"PII GUARD FAILED: {len(all_violations)} violation(s) detected:")
        for v in all_violations:
            print(f"  - {v}")
        return 1

    print("PII GUARD PASSED: 0 real PII found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
