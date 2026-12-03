#!/usr/bin/env python3
"""Secret scanner for MicroCraft repository.

Scans tracked/workspace files for leaked API keys, private keys, or non-empty
credential literals. Prints masked findings only and exits non-zero on hit.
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

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("AWS Access Key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Google API Key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("OpenAI Key", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9\-_]{24,}\b")),
    ("ElevenLabs Key", re.compile(r"\bsk_[0-9a-fA-F]{32,}\b")),
    ("GitHub Token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b")),
    ("GitHub Fine-Grained Token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    ("Slack Token", re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b")),
    ("Private Key Block", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----")),
    ("Meta Graph Token", re.compile(r"\bEAA[A-Za-z0-9]{30,}\b")),
]

SAFE_PLACEHOLDERS = {
    "example",
    "dummy",
    "test",
    "placeholder",
    "changeme",
    "your_",
    "fake",
    "mock",
    "microcraft-verify-token-example",
}


def mask_secret(value: str) -> str:
    """Mask middle characters of a potential secret for safe reporting."""
    if len(value) <= 8:
        return "***"
    return f"{value[:4]}...{value[-4:]}"


def should_skip(path: Path) -> bool:
    """Determine if a file or directory should be skipped during scanning."""
    rel_parts = path.relative_to(ROOT_DIR).parts
    for i in range(len(rel_parts)):
        prefix = "/".join(rel_parts[: i + 1])
        if rel_parts[i] in SKIP_DIRS or prefix in SKIP_DIRS:
            return True
    if path.suffix.lower() in SKIP_SUFFIXES:
        return True
    if path.name == ".env":
        return True
    return path.name == "secret_scan.py"


def scan_file(path: Path) -> list[str]:
    """Scan a single text file for secret patterns."""
    findings: list[str] = []
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return findings

    rel = path.relative_to(ROOT_DIR).as_posix()
    for line_no, line in enumerate(content.splitlines(), start=1):
        lower_line = line.lower()
        if any(ph in lower_line for ph in SAFE_PLACEHOLDERS) and "private key" not in lower_line:
            continue
        for label, pattern in SECRET_PATTERNS:
            for match in pattern.finditer(line):
                findings.append(
                    f"{rel}:{line_no} [{label}] {mask_secret(match.group(0))}"
                )
    return findings


def main() -> int:
    """Run secret scan across the repository."""
    all_findings: list[str] = []
    for path in sorted(ROOT_DIR.rglob("*")):
        if not path.is_file() or should_skip(path):
            continue
        all_findings.extend(scan_file(path))

    if all_findings:
        print(f"SECRET SCAN FAILED: {len(all_findings)} potential secret(s) detected:")
        for finding in all_findings:
            print(f"  - {finding}")
        return 1

    print("SECRET SCAN PASSED: 0 secrets found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
