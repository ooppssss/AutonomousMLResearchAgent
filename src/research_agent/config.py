"""Configuration loading for harness and model router."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml

from research_agent.models import HarnessConfig, HarnessFlags

DEFAULT_HARNESS_YAML = Path("config/harness.yaml")
DEFAULT_MODELS_YAML = Path("config/models.yaml")

PRESET_FLAGS: dict[str, HarnessFlags] = {
    "A": HarnessFlags(
        lock_protocol=False,
        verification=False,
        critic=False,
        decision_policy=False,
        routing=False,
        single_agent=False,
    ),
    "B": HarnessFlags(
        lock_protocol=True,
        verification=False,
        critic=False,
        decision_policy=False,
        routing=False,
        single_agent=False,
    ),
    "P": HarnessFlags(
        lock_protocol=True,
        verification=True,
        critic=True,
        decision_policy=True,
        routing=True,
        single_agent=False,
    ),
    "S": HarnessFlags(
        lock_protocol=True,
        verification=True,
        critic=True,
        decision_policy=True,
        routing=True,
        single_agent=True,
    ),
    "P-no-routing": HarnessFlags(
        lock_protocol=True,
        verification=True,
        critic=True,
        decision_policy=True,
        routing=False,
        single_agent=False,
    ),
}


def load_harness_config(
    path: str | Path | None = None,
    preset: str | None = None,
) -> HarnessConfig:
    """Load HarnessConfig from YAML and optionally apply a preset flag set (A, B, P, S, P-no-routing)."""
    cfg_path = Path(path) if path else DEFAULT_HARNESS_YAML
    data: dict[str, Any] = {}
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    cfg = HarnessConfig.model_validate(data)
    if preset is not None:
        if preset not in PRESET_FLAGS:
            raise ValueError(f"Unknown config preset '{preset}'. Expected one of {list(PRESET_FLAGS)}")
        cfg = cfg.model_copy(update={"flags": PRESET_FLAGS[preset]})
    return cfg


def load_models_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load models.yaml dictionary."""
    cfg_path = Path(path) if path else DEFAULT_MODELS_YAML
    if not cfg_path.exists():
        return {}
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
