from __future__ import annotations

import json
import os
from typing import Dict

from .ablation import run_asc_ablation_suite
from .baseline_protonet import run_protonet_baseline
from .baseline_supervised import run_supervised_baseline
from .config import ExperimentConfig
from .data import prepare_splits
from .train_main import run_main_training
from .utils import select_device
from .visualize import generate_figures


def build_args(config: ExperimentConfig, save_path: str | None = None) -> Dict:
    args = config.to_dict()
    if save_path is None:
        save_path = config.build_save_path()
    args["save-path"] = save_path
    args["modelname"] = config.modelname
    args["val_categories"] = config.val_categories
    args["test_category"] = config.test_category
    return args


def run_pipeline(config: ExperimentConfig, run_main: bool = True, run_supervised: bool = True, run_protonet: bool = True, run_ablation: bool = True, run_visualization: bool = True) -> Dict[str, str]:
    save_path = config.build_save_path()
    os.makedirs(save_path, exist_ok=True)

    args = build_args(config, save_path)
    device = select_device()

    with open(os.path.join(save_path, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(args, f, indent=2)

    outputs = {"save_path": save_path, "device": str(device)}

    splits = prepare_splits(args, save_path)

    if run_main:
        outputs["main"] = run_main_training(args, device=device, modelname=config.modelname)
    if run_supervised:
        outputs["supervised"] = run_supervised_baseline(args, device=device, modelname=config.modelname, splits=splits)
    if run_protonet:
        outputs["protonet"] = run_protonet_baseline(args, device=device, modelname=config.modelname, splits=splits)
    if run_ablation:
        outputs["ablation"] = run_asc_ablation_suite(args, device=device, modelname=config.modelname, splits=splits)
    if run_visualization:
        outputs["figures"] = generate_figures(save_path)

    return outputs
