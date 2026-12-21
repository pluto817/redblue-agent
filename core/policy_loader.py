"""Loader for built-in compliance policy presets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from core.schemas import PolicyPreset

_DEFAULT_POLICIES_DIR = Path(__file__).resolve().parent / "policies"


def load_all_policies(policies_dir: Optional[Path] = None) -> Dict[str, PolicyPreset]:
    """Load all JSON policy presets indexed by `policy_id`."""
    target_dir = policies_dir or _DEFAULT_POLICIES_DIR
    presets: Dict[str, PolicyPreset] = {}
    if not target_dir.exists():
        return presets
    for json_path in sorted(target_dir.glob("*.json")):
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        preset = PolicyPreset.model_validate(raw)
        presets[preset.policy_id] = preset
    return presets


def list_policies(policies_dir: Optional[Path] = None) -> List[PolicyPreset]:
    """Return sorted list of built-in compliance policies."""
    presets = load_all_policies(policies_dir=policies_dir)
    return [presets[k] for k in sorted(presets.keys())]


def load_policy(policy_id: str, policies_dir: Optional[Path] = None) -> PolicyPreset:
    """Load a single compliance policy by ID, raising KeyError if not found."""
    presets = load_all_policies(policies_dir=policies_dir)
    if policy_id not in presets:
        available = ", ".join(sorted(presets.keys())) or "<none>"
        raise KeyError(f"Unknown policy_id '{policy_id}'. Available policies: {available}")
    return presets[policy_id]
