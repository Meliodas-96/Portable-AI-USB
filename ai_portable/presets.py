"""Presets persistentes de usuario en config/presets/*.json."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

from .core import PRESETS_DIR, load_json, save_json
from .models import LaunchPlan

_PERSIST_FIELDS = (
    "mode", "profile_label", "ngl", "n_cpu_moe", "fit_target_mib", "ctx",
    "kv_type", "flash_attn", "batch_size", "ubatch_size", "threads",
    "threads_batch", "poll", "load_mode", "parallel", "cache_ram_mib", "cache_reuse",
    "reasoning", "reasoning_budget", "reasoning_effort", "sampling", "spec_type", "use_mmproj",
    "host", "port", "open_browser", "extra_args",
)


def _slug(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-").lower()
    return clean[:48] or "preset"


def list_presets() -> List[Dict[str, Any]]:
    if not PRESETS_DIR.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for p in sorted(PRESETS_DIR.glob("*.json")):
        data = load_json(p, {})
        if data:
            data["_file"] = str(p)
            data["_name"] = p.stem
            out.append(data)
    return out


def save_preset(name: str, plan: LaunchPlan) -> Path:
    slug = _slug(name)
    path = PRESETS_DIR / f"{slug}.json"
    payload = {"name": name.strip() or slug}
    for key in _PERSIST_FIELDS:
        payload[key] = getattr(plan, key)
    save_json(path, payload)
    return path


def apply_preset(plan: LaunchPlan, preset: Dict[str, Any]) -> None:
    for key in _PERSIST_FIELDS:
        if key in preset:
            setattr(plan, key, preset[key])
    if plan.reasoning_effort and plan.model.reasoning_effort_levels and plan.reasoning_effort not in plan.model.reasoning_effort_levels:
        plan.reasoning_effort = plan.model.reasoning_effort_levels[0]
    elif plan.reasoning_effort and not plan.model.reasoning_effort_levels:
        plan.reasoning_effort = ""
