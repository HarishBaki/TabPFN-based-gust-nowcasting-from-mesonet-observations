"""Path and experiment configuration."""

from __future__ import annotations

import datetime
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


@dataclass(frozen=True)
class Paths:
    nysm_dir: Path
    hrrr_dir: Path
    derived_dir: Path
    results_dir: Path
    figures_dir: Path


def _resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def load_paths(path: str | os.PathLike | None = None) -> Paths:
    """Read paths from `path`, $GUSTNOW_PATHS, configs/paths.yaml, or the example file, in that order."""
    candidates = [path, os.environ.get("GUSTNOW_PATHS"), CONFIG_DIR / "paths.yaml", CONFIG_DIR / "paths.example.yaml"]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            cfg = yaml.safe_load(Path(candidate).read_text())
            return Paths(**{k: _resolve(v) for k, v in cfg.items()})
    raise FileNotFoundError("No paths config found")


def load_experiment(path: str | os.PathLike | None = None) -> dict:
    """Read `path`, $GUSTNOW_EXPERIMENT, or configs/experiment.yaml, in that order."""
    path = path or os.environ.get("GUSTNOW_EXPERIMENT") or CONFIG_DIR / "experiment.yaml"
    return yaml.safe_load(Path(path).read_text())


def parse_time(value: str | datetime.datetime) -> datetime.datetime:
    if isinstance(value, datetime.datetime):
        return value
    return datetime.datetime.strptime(value, "%Y-%m-%d %H:%M")
