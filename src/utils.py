"""Shared utilities for configuration, paths, logging, and JSON serialization."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def get_project_root() -> Path:
    """Return the root directory of the parking-occupancy-detection project."""
    return Path(__file__).resolve().parent.parent


def resolve_path(path: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a path relative to the project root unless already absolute."""
    p = Path(path)
    if p.is_absolute():
        return p
    root = base_dir if base_dir is not None else get_project_root()
    return (root / p).resolve()


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if it does not exist and return the Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load YAML configuration file from project root or explicit path."""
    resolved = resolve_path(config_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    return config


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder supporting NumPy scalars, arrays, and Path objects."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


def save_json(data: Any, path: str | Path, indent: int = 2) -> Path:
    """Save data to JSON file, creating parent directories if needed."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, cls=_NumpyEncoder)
    return out_path


def load_json(path: str | Path) -> Any:
    """Load JSON data from file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"JSON file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def setup_logger(name: str = "parking_occupancy", level: int = logging.INFO) -> logging.Logger:
    """Configure and return a clean console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s - %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
