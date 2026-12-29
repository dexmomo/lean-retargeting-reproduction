"""YAML configuration loader with deep-merge override support."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "configs" / "default.yaml"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(
    config_path: str | Path | None = None,
    overrides: list[str | Path | dict[str, Any]] | None = None,
) -> dict[str, Any]:
    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if config_path is not None:
        p_cfg = Path(config_path).resolve()
        if p_cfg != DEFAULT_CONFIG_PATH.resolve():
            with p_cfg.open("r", encoding="utf-8") as f:
                cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    for ov in overrides or []:
        if isinstance(ov, dict):
            cfg = deep_merge(cfg, ov)
        else:
            p = Path(ov)
            with p.open("r", encoding="utf-8") as f:
                cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    return cfg
