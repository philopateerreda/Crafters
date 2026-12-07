#!/usr/bin/env python3
"""Print SHA-256 manifest of MicroCraft versioned behavior artifacts and datasets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent.artifacts import get_artifact_manifest  # noqa: E402


def main() -> int:
    manifest = get_artifact_manifest()
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
