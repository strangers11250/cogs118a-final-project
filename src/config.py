"""Configuration loader integrating .env runtime variables and YAML config files."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class RuntimeEnv:
    """Environment-level execution settings loaded from .env."""

    n_jobs: int
    data_dir: Path
    config_dir: Path
    results_dir: Path
    paper_figures_dir: Path
    log_level: str


def load_runtime_env(project_root: Path = PROJECT_ROOT) -> RuntimeEnv:
    """Load .env runtime variables and resolve project paths."""
    load_dotenv(project_root / ".env")
    return RuntimeEnv(
        n_jobs=int(os.getenv("N_JOBS", "-1")),
        data_dir=project_root / os.getenv("DATA_DIR", "data"),
        config_dir=project_root / os.getenv("CONFIG_DIR", "configs"),
        results_dir=project_root / os.getenv("RESULTS_DIR", "results"),
        paper_figures_dir=project_root / os.getenv("PAPER_FIGURES_DIR", "paper/figures"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML configuration file into a dictionary."""
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_all_configs(project_root: Path = PROJECT_ROOT) -> tuple[RuntimeEnv, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return (env, experiment_cfg, hyperparams_cfg, datasets_cfg)."""
    env = load_runtime_env(project_root)
    experiment_cfg = load_yaml(env.config_dir / "experiment.yaml")
    hyperparams_cfg = load_yaml(env.config_dir / "hyperparameters.yaml")["classifiers"]
    datasets_cfg = load_yaml(env.config_dir / "datasets.yaml")
    return env, experiment_cfg, hyperparams_cfg, datasets_cfg
