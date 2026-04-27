from __future__ import annotations

import csv
import json
import os
import os.path as osp
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from .data import ALL_CATEGORIES, prepare_splits
from .models import SubspaceProjection, create_model, create_optimizers
from .utils import (
    Averager,
    Timer,
    compute_classification_metrics,
    compute_confusion_matrix,
    flip,
    iter_batches,
    make_file_logger,
    set_seed,
)


def _init_metric_log() -> Dict[str, List]:
    return {
        "train_loss": [],
        "val_loss": [],
        "test_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "test_accuracy": [],
        "train_precision_macro": [],
        "train_recall_macro": [],
        "train_f1_macro": [],
        "train_precision_weighted": [],
        "train_recall_weighted": [],
        "train_f1_weighted": [],
        "val_precision_macro": [],
        "val_recall_macro": [],
        "val_f1_macro": [],
        "val_precision_weighted": [],
        "val_recall_weighted": [],
        "val_f1_weighted": [],
        "test_precision_macro": [],
        "test_recall_macro": [],
        "test_f1_macro": [],
        "test_precision_weighted": [],
        "test_recall_weighted": [],
        "test_f1_weighted": [],
        "train_confusion_matrix": [],
        "val_confusion_matrix": [],
        "test_confusion_matrix": [],
    }


def _append_metrics(log: dict, prefix: str, metric_dict: dict) -> None:
    for key, value in metric_dict.items():
        metric_key = f"{prefix}_{key}"
        if metric_key not in log:
            log[metric_key] = []
        log[metric_key].append(value)


def run_main_training(args: dict, device: torch.device, modelname: str | None = None) -> str:
    save_path = args["save-path"]
    os.makedirs(save_path, exist_ok=True)
    logs_dir = osp.join(save_path, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    log = make_file_logger(osp.join(logs_dir, "main_training.log"))

    log_every_epoch = max(1, int(args.get("log_every_epoch", 5)))
    use_tqdm = bool(args.get("use_tqdm", False))
    quiet_console = bool(args.get("quiet_console", True))

    splits = prepare_splits(args, save_path)
    modelname = modelname or args.get("modelname", "efnetb3")

    projection_pro = SubspaceProjection(num_dim=args["subspace-dim"])
    shot_num = 2 if args["shot"] == 1 else args["shot"]

    seed_summaries = []
    all_epoch_rows = []

    for seed_value in args["seeds"]:
        log(f"===== Seed {seed_value} =====", echo=(not quiet_console))
        set_seed(seed_value)

        seed_save_path = osp.join(save_path, f"seed_{seed_value}")
        os.makedirs(seed_save_path, exist_ok=True)

        model = create_model(modelname, device)
        optimizer, lr_scheduler = create_optimizers(model, args)

        trlog = {category: _init_metric_log() for category in ALL_CATEGORIES}
        trlog["max_acc"] = 0.0
        trlog["max_epoch"] = 0
        trlog["seed"] = seed_value

        timer = Timer()

        for epoch in range(1, args["max-epoch"] + 1):
            model.train()

            for category, train_loader in zip(splits.train_categories, splits.train_loaders):
                tl = Averager()
                y_true_epoch: List[int] = []
                y_pred_epoch: List[int] = []

                for _i, batch in iter_batches(train_loader, f"Training {category}", use_tqdm):
                    data, _ = batch
                    data = data.to(device)

                    p = args["shot"] * args["train-way"]
                    qq = p + args["query"] * args["train-way"]
                    data_shot, data_query = data[:p], data[p:qq]

                    if args["shot"] == 1:
                        data_shot = torch.cat((data_shot, flip(data_shot, 3)), dim=0)

                    proto = model(data_shot)
                    proto = proto.reshape(shot_num, args["train-way"], -1)
                    proto = torch.transpose(proto, 0, 1)
                    hyperplanes, mu = projection_pro.create_subspace(proto, args["train-way"], shot_num)

                    label = torch.arange(args["train-way"], device=device).repeat(args["query"]).long()
                    logits, dloss = projection_pro.projection_metric(model(data_query), hyperplanes, mu=mu)
                    loss = F.cross_entropy(logits, label) + args["lamb"] * dloss

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    tl.add(loss.item())
                    pred = torch.argmax(logits, dim=1)
                    y_true_epoch.extend(label.detach().cpu().numpy().tolist())
                    y_pred_epoch.extend(pred.detach().cpu().numpy().tolist())

                train_metrics = compute_classification_metrics(y_true_epoch, y_pred_epoch)
                train_cm = compute_confusion_matrix(y_true_epoch, y_pred_epoch, args["train-way"])
                trlog[category]["train_loss"].append(tl.item())
                _append_metrics(trlog[category], "train", train_metrics)
                trlog[category]["train_confusion_matrix"].append(train_cm)

                all_epoch_rows.append(
                    {
                        "seed": seed_value,
                        "epoch": epoch,
                        "split": "train",
                        "category": category,
                        "loss": tl.item(),
                        **train_metrics,
                    }
                )

            model.eval()
            for category, val_loader in zip(splits.val_categories, splits.val_loaders):
                vl = Averager()
                y_true_epoch = []
                y_pred_epoch = []

                for _i, batch in iter_batches(val_loader, f"Validating {category}", use_tqdm):
                    data, _ = batch
                    data = data.to(device)

                    p = args["shot"] * args["test-way"]
                    data_shot, data_query = data[:p], data[p:]

                    if args["shot"] == 1:
                        data_shot = torch.cat((data_shot, flip(data_shot, 3)), dim=0)

                    proto = model(data_shot)
                    proto = proto.reshape(shot_num, args["test-way"], -1)
                    proto = torch.transpose(proto, 0, 1)
                    hyperplanes, mu = projection_pro.create_subspace(proto, args["test-way"], shot_num)

                    label = torch.arange(args["test-way"], device=device).repeat(args["query"]).long()
                    logits, _ = projection_pro.projection_metric(model(data_query), hyperplanes, mu=mu)
                    loss = F.cross_entropy(logits, label)

                    vl.add(loss.item())
                    pred = torch.argmax(logits, dim=1)
                    y_true_epoch.extend(label.detach().cpu().numpy().tolist())
                    y_pred_epoch.extend(pred.detach().cpu().numpy().tolist())

                val_metrics = compute_classification_metrics(y_true_epoch, y_pred_epoch)
                val_cm = compute_confusion_matrix(y_true_epoch, y_pred_epoch, args["test-way"])
                trlog[category]["val_loss"].append(vl.item())
                _append_metrics(trlog[category], "val", val_metrics)
                trlog[category]["val_confusion_matrix"].append(val_cm)

                all_epoch_rows.append(
                    {
                        "seed": seed_value,
                        "epoch": epoch,
                        "split": "val",
                        "category": category,
                        "loss": vl.item(),
                        **val_metrics,
                    }
                )

                if val_metrics["accuracy"] > trlog["max_acc"]:
                    trlog["max_acc"] = val_metrics["accuracy"]
                    trlog["max_epoch"] = epoch
                    torch.save(model.state_dict(), osp.join(seed_save_path, f"max-acc_{category}.pth"))

            tel = Averager()
            y_true_epoch = []
            y_pred_epoch = []
            category = splits.test_category

            for _i, batch in iter_batches(splits.test_loader, f"Testing {category}", use_tqdm):
                data, _ = batch
                data = data.to(device)

                p = args["shot"] * args["test-way"]
                data_shot, data_query = data[:p], data[p:]
                if args["shot"] == 1:
                    data_shot = torch.cat((data_shot, flip(data_shot, 3)), dim=0)

                proto = model(data_shot)
                proto = proto.reshape(shot_num, args["test-way"], -1)
                proto = torch.transpose(proto, 0, 1)
                hyperplanes, mu = projection_pro.create_subspace(proto, args["test-way"], shot_num)

                label = torch.arange(args["test-way"], device=device).repeat(args["query"]).long()
                logits, _ = projection_pro.projection_metric(model(data_query), hyperplanes, mu=mu)
                loss = F.cross_entropy(logits, label)

                tel.add(loss.item())
                pred = torch.argmax(logits, dim=1)
                y_true_epoch.extend(label.detach().cpu().numpy().tolist())
                y_pred_epoch.extend(pred.detach().cpu().numpy().tolist())

            test_metrics = compute_classification_metrics(y_true_epoch, y_pred_epoch)
            test_cm = compute_confusion_matrix(y_true_epoch, y_pred_epoch, args["test-way"])
            trlog[category]["test_loss"].append(tel.item())
            _append_metrics(trlog[category], "test", test_metrics)
            trlog[category]["test_confusion_matrix"].append(test_cm)

            all_epoch_rows.append(
                {
                    "seed": seed_value,
                    "epoch": epoch,
                    "split": "test",
                    "category": category,
                    "loss": tel.item(),
                    **test_metrics,
                }
            )

            torch.save(trlog, osp.join(seed_save_path, "trlog"))
            torch.save(model.state_dict(), osp.join(seed_save_path, "epoch-last.pth"))
            if epoch % args["save-epoch"] == 0:
                torch.save(model.state_dict(), osp.join(seed_save_path, f"epoch-{epoch}.pth"))

            lr_scheduler.step()
            if epoch == 1 or epoch == args["max-epoch"] or epoch % log_every_epoch == 0:
                status = (
                    f"Seed {seed_value} | Epoch {epoch}/{args['max-epoch']} | "
                    f"MaxValAcc={trlog['max_acc']:.4f} | "
                    f"TestAcc={test_metrics['accuracy']:.4f} | "
                    f"TestF1={test_metrics['f1_macro']:.4f} | "
                    f"ETA {timer.measure()}/{timer.measure(epoch / args['max-epoch'])}"
                )
                log(status, echo=(not quiet_console))

        seed_summaries.append(
            {
                "seed": seed_value,
                "max_val_acc": trlog["max_acc"],
                "max_val_epoch": trlog["max_epoch"],
                "test_category": splits.test_category,
                "final_test_acc": trlog[splits.test_category]["test_accuracy"][-1],
                "final_test_f1_macro": trlog[splits.test_category]["test_f1_macro"][-1],
                "final_test_precision_macro": trlog[splits.test_category]["test_precision_macro"][-1],
                "final_test_recall_macro": trlog[splits.test_category]["test_recall_macro"][-1],
                "final_test_f1_weighted": trlog[splits.test_category]["test_f1_weighted"][-1],
            }
        )

    summary_csv_path = osp.join(save_path, "seed_summary.csv")
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(seed_summaries[0].keys()))
        writer.writeheader()
        writer.writerows(seed_summaries)

    epoch_csv_path = osp.join(save_path, "epoch_metrics_all_seeds.csv")
    with open(epoch_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_epoch_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_epoch_rows)

    confusion_export = {}
    for seed_value in args["seeds"]:
        seed_trlog_path = osp.join(save_path, f"seed_{seed_value}", "trlog")
        if os.path.exists(seed_trlog_path):
            seed_trlog = torch.load(seed_trlog_path, map_location="cpu")
            confusion_export[f"seed_{seed_value}"] = {}
            for category in ALL_CATEGORIES:
                confusion_export[f"seed_{seed_value}"][category] = {
                    "train": seed_trlog.get(category, {}).get("train_confusion_matrix", []),
                    "val": seed_trlog.get(category, {}).get("val_confusion_matrix", []),
                    "test": seed_trlog.get(category, {}).get("test_confusion_matrix", []),
                }

    with open(osp.join(save_path, "confusion_matrices_all_seeds.json"), "w", encoding="utf-8") as f:
        json.dump(confusion_export, f)

    aggregate_metrics = [
        "max_val_acc",
        "final_test_acc",
        "final_test_f1_macro",
        "final_test_precision_macro",
        "final_test_recall_macro",
        "final_test_f1_weighted",
    ]
    aggregate_summary = {"n_seeds": len(seed_summaries)}
    for metric_name in aggregate_metrics:
        values = np.array([s[metric_name] for s in seed_summaries], dtype=np.float64)
        aggregate_summary[f"{metric_name}_mean"] = float(values.mean())
        aggregate_summary[f"{metric_name}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0

    with open(osp.join(save_path, "aggregate_summary.json"), "w", encoding="utf-8") as f:
        json.dump(aggregate_summary, f, indent=2)

    log(f"Saved main training outputs to: {save_path}", echo=True)
    return save_path
