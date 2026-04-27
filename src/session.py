from __future__ import annotations

import json
import os
from typing import Dict

from .config import ExperimentConfig
from .pipeline import build_args


def init_run(config: ExperimentConfig, save_path: str | None = None) -> Dict:
    if save_path is None:
        save_path = config.build_save_path()
    os.makedirs(save_path, exist_ok=True)

    args = build_args(config, save_path)
    with open(os.path.join(save_path, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(args, f, indent=2)

    return args


def load_run(save_path: str) -> Dict:
    config_path = os.path.join(save_path, "run_config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"run_config.json not found at: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)
