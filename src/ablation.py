from __future__ import annotations

import csv
import json
import os
import os.path as osp
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from .data import SplitArtifacts, prepare_splits
from .models import SubspaceProjection, create_model, create_optimizers
from .utils import clone_state_dict, compute_classification_metrics, flip, make_file_logger, set_seed


def run_asc_ablation_suite(args: dict, device: torch.device, modelname: str, splits: SplitArtifacts | None = None) -> str:
    save_path = args["save-path"]
    ablation_dir = osp.join(save_path, "ablation_asc")
    os.makedirs(ablation_dir, exist_ok=True)
    logs_dir = osp.join(ablation_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    log = make_file_logger(osp.join(logs_dir, "ablation.log"))

    log_every_epoch = max(1, int(args.get("log_every_epoch", 5)))
    quiet_console = bool(args.get("quiet_console", True))

    splits = splits or prepare_splits(args, save_path)

    ablation_configs = [
        {"name": "asc_full", "lamb": args["lamb"], "subspace_dim": max(1, args["shot"] - 1)},
        {"name": "no_discriminative_loss", "lamb": 0.0, "subspace_dim": max(1, args["shot"] - 1)},
        {"name": "subspace_dim_1", "lamb": args["lamb"], "subspace_dim": 1},
        {"name": "subspace_dim_shot", "lamb": args["lamb"], "subspace_dim": max(1, args["shot"])},
    ]

    all_rows: List[Dict] = []
    aggregate_rows: List[Dict] = []

    for cfg in ablation_configs:
        cfg_name = cfg["name"]
        log(f"===== Ablation Config: {cfg_name} =====", echo=(not quiet_console))
        cfg_dir = osp.join(ablation_dir, cfg_name)
        os.makedirs(cfg_dir, exist_ok=True)
        seed_rows: List[Dict] = []

        for seed_value in args["seeds"]:
            log(f"-- Seed {seed_value}", echo=(not quiet_console))
            set_seed(seed_value)
            seed_dir = osp.join(cfg_dir, f"seed_{seed_value}")
            os.makedirs(seed_dir, exist_ok=True)

            model = create_model(modelname, device)
            optimizer, lr_scheduler = create_optimizers(model, args)
            projection = SubspaceProjection(num_dim=cfg["subspace_dim"])

            shot_local = 2 if args["shot"] == 1 else args["shot"]
            best_val_acc = -1.0
            best_epoch = 0
            best_state = None

            for epoch in range(1, args["max-epoch"] + 1):
                model.train()

                for _category, train_loader in zip(splits.train_categories, splits.train_loaders):
                    for _i, batch in enumerate(train_loader, 1):
                        data, _ = batch
                        data = data.to(device)

                        p = args["shot"] * args["train-way"]
                        qq = p + args["query"] * args["train-way"]
                        data_shot, data_query = data[:p], data[p:qq]

                        if args["shot"] == 1:
                            data_shot = torch.cat((data_shot, flip(data_shot, 3)), dim=0)

                        proto = model(data_shot)
                        proto = proto.reshape(shot_local, args["train-way"], -1)
                        proto = torch.transpose(proto, 0, 1)
                        hyperplanes, mu = projection.create_subspace(proto, args["train-way"], shot_local)

                        labels = torch.arange(args["train-way"], device=device).repeat(args["query"]).long()
                        logits, dloss = projection.projection_metric(model(data_query), hyperplanes, mu=mu)
                        loss = F.cross_entropy(logits, labels) + cfg["lamb"] * dloss

                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()

                model.eval()
                y_true_val, y_pred_val = [], []

                with torch.no_grad():
                    for _category, val_loader in zip(splits.val_categories, splits.val_loaders):
                        for _i, batch in enumerate(val_loader, 1):
                            data, _ = batch
                            data = data.to(device)

                            p = args["shot"] * args["test-way"]
                            data_shot, data_query = data[:p], data[p:]
                            if args["shot"] == 1:
                                data_shot = torch.cat((data_shot, flip(data_shot, 3)), dim=0)

                            proto = model(data_shot)
                            proto = proto.reshape(shot_local, args["test-way"], -1)
                            proto = torch.transpose(proto, 0, 1)
                            hyperplanes, mu = projection.create_subspace(proto, args["test-way"], shot_local)

                            labels = torch.arange(args["test-way"], device=device).repeat(args["query"]).long()
                            logits, _ = projection.projection_metric(model(data_query), hyperplanes, mu=mu)
                            preds = torch.argmax(logits, dim=1)
                            y_true_val.extend(labels.detach().cpu().numpy().tolist())
                            y_pred_val.extend(preds.detach().cpu().numpy().tolist())

                val_metrics = compute_classification_metrics(y_true_val, y_pred_val)
                val_acc = val_metrics["accuracy"]
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_epoch = epoch
                    best_state = clone_state_dict(model.state_dict())

                lr_scheduler.step()
                if epoch == 1 or epoch == args["max-epoch"] or epoch % log_every_epoch == 0:
                    log(
                        (
                            f"Config {cfg_name} | Seed {seed_value} | Epoch {epoch}/{args['max-epoch']} | "
                            f"ValAcc={val_acc:.4f}"
                        ),
                        echo=(not quiet_console),
                    )

            if best_state is not None:
                model.load_state_dict(best_state)
                torch.save(best_state, osp.join(seed_dir, "best_model.pth"))

            model.eval()
            y_true_test, y_pred_test = [], []
            with torch.no_grad():
                for _i, batch in enumerate(splits.test_loader, 1):
                    data, _ = batch
                    data = data.to(device)

                    p = args["shot"] * args["test-way"]
                    data_shot, data_query = data[:p], data[p:]
                    if args["shot"] == 1:
                        data_shot = torch.cat((data_shot, flip(data_shot, 3)), dim=0)

                    proto = model(data_shot)
                    proto = proto.reshape(shot_local, args["test-way"], -1)
                    proto = torch.transpose(proto, 0, 1)
                    hyperplanes, mu = projection.create_subspace(proto, args["test-way"], shot_local)

                    labels = torch.arange(args["test-way"], device=device).repeat(args["query"]).long()
                    logits, _ = projection.projection_metric(model(data_query), hyperplanes, mu=mu)
                    preds = torch.argmax(logits, dim=1)
                    y_true_test.extend(labels.detach().cpu().numpy().tolist())
                    y_pred_test.extend(preds.detach().cpu().numpy().tolist())

            test_metrics = compute_classification_metrics(y_true_test, y_pred_test)
            row = {
                "config": cfg_name,
                "seed": seed_value,
                "lamb": cfg["lamb"],
                "subspace_dim": cfg["subspace_dim"],
                "best_val_acc": best_val_acc,
                "best_val_epoch": best_epoch,
                "test_acc": test_metrics["accuracy"],
                "test_f1_macro": test_metrics["f1_macro"],
                "test_precision_macro": test_metrics["precision_macro"],
                "test_recall_macro": test_metrics["recall_macro"],
                "test_f1_weighted": test_metrics["f1_weighted"],
            }
            seed_rows.append(row)
            all_rows.append(row)

        with open(osp.join(cfg_dir, "seed_summary.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(seed_rows[0].keys()))
            writer.writeheader()
            writer.writerows(seed_rows)

        metrics_to_agg = ["best_val_acc", "test_acc", "test_f1_macro", "test_precision_macro", "test_recall_macro", "test_f1_weighted"]
        agg_row = {"config": cfg_name, "lamb": cfg["lamb"], "subspace_dim": cfg["subspace_dim"], "n_seeds": len(seed_rows)}
        for metric in metrics_to_agg:
            values = np.array([r[metric] for r in seed_rows], dtype=np.float64)
            agg_row[f"{metric}_mean"] = float(values.mean())
            agg_row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        aggregate_rows.append(agg_row)

        with open(osp.join(cfg_dir, "aggregate_summary.json"), "w", encoding="utf-8") as f:
            json.dump(agg_row, f, indent=2)

    with open(osp.join(ablation_dir, "all_configs_seed_summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    with open(osp.join(ablation_dir, "ablation_aggregate_summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(aggregate_rows[0].keys()))
        writer.writeheader()
        writer.writerows(aggregate_rows)

    with open(osp.join(ablation_dir, "ablation_aggregate_summary.json"), "w", encoding="utf-8") as f:
        json.dump(aggregate_rows, f, indent=2)

    log(f"Saved ablation outputs to: {ablation_dir}", echo=True)
    return ablation_dir
