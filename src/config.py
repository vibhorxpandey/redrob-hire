"""Configuration loading: resolves the project ``data/`` directory and
caches parsed YAML configs. No global mutable state — the cache is keyed
by absolute path and is read-only after load.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import yaml

# Project root = parent of this file's parent (src/ -> project root).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"


@functools.lru_cache(maxsize=None)
def load_yaml(name: str) -> dict[str, Any]:
    """Load and cache a YAML config from ``data/<name>``.

    Args:
        name: File name relative to the data directory, e.g. ``skills_bank.yaml``.

    Returns:
        Parsed YAML as a dict.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = DATA_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} did not parse to a mapping")
    return data
