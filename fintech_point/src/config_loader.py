"""Configuration loading and validation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load scoring and filtering configuration from YAML."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid configuration format in {path}")
    return data


def resolve_project_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the project root unless already absolute."""
    path = Path(relative_or_abs)
    return path if path.is_absolute() else PROJECT_ROOT / path
