"""Versioned behavior artifact loader and SHA-256 content-hash manifest."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

ARTIFACTS_DIR = Path(__file__).resolve().parent


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def load_behavior_artifacts() -> dict[str, Any]:
    """Load versioned prompt, policy, phase-tool-map, and tool-schema artifacts."""
    prompts = json.loads((ARTIFACTS_DIR / "prompts_v1.json").read_text(encoding="utf-8"))
    policy = json.loads((ARTIFACTS_DIR / "policy_v1.json").read_text(encoding="utf-8"))
    phase_map = json.loads((ARTIFACTS_DIR / "phase_tool_map_v1.json").read_text(encoding="utf-8"))
    tool_schemas = json.loads((ARTIFACTS_DIR / "tool_schemas_v1.json").read_text(encoding="utf-8"))
    return {
        "prompts": prompts,
        "policy": policy,
        "phase_map": phase_map,
        "tool_schemas": tool_schemas,
        "versions": {
            "prompt_version": prompts["prompt_version"],
            "policy_version": policy["policy_version"],
            "phase_map_version": phase_map["phase_map_version"],
            "tool_schema_version": tool_schemas["tool_schema_version"],
        },
    }


def get_artifact_manifest() -> dict[str, Any]:
    """Return manifest of versioned behavior artifacts and eval datasets with SHA-256 hashes."""
    project_root = ARTIFACTS_DIR.parent.parent.parent
    targets = [
        ARTIFACTS_DIR / "prompts_v1.json",
        ARTIFACTS_DIR / "policy_v1.json",
        ARTIFACTS_DIR / "phase_tool_map_v1.json",
        ARTIFACTS_DIR / "tool_schemas_v1.json",
        project_root / "data" / "menu_catalog.json",
        project_root / "data" / "recipes_bom.json",
        project_root / "data" / "delivery_zones.json",
        project_root / "data" / "synthetic" / "eval_dataset_200.jsonl",
        project_root / "data" / "synthetic" / "adversarial_cases.jsonl",
    ]
    unseen = project_root / "data" / "synthetic" / "unseen_v2.jsonl"
    holdout = project_root / "data" / "synthetic" / "unseen_v2_holdout.jsonl"
    if unseen.exists():
        targets.append(unseen)
    if holdout.exists():
        targets.append(holdout)

    loaded = load_behavior_artifacts()
    entries = []
    for path in targets:
        if path.exists():
            entries.append(
                {
                    "name": path.relative_to(project_root).as_posix(),
                    "sha256": _sha256_file(path),
                    "size_bytes": path.stat().st_size,
                }
            )
    return {
        "versions": loaded["versions"],
        "artifacts": entries,
    }
