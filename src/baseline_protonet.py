from __future__ import annotations

import copy
import csv
import json
import os
import os.path as osp
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from .data import SplitArtifacts, prepare_splits
from .models import create_model
from .utils import Averager, compute_classification_metrics, flip, make_file_logger, set_seed


def euclidean_metric(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    n = a.shape[0]
    m = b.shape[0]
    a = a.unsqueeze(1).expand(n, m, -1)
    b = b.unsqueeze(0).expand(n, m, -1)
    return -((a - b) ** 2).sum(dim=2)


def run_protonet_baseline(args: dict, device: torch.device, modelname: str, splits: SplitArtifacts | None = None) -> str:
    save_path = args["save-path"]
    baseline_dir = osp.join(save_path, "baseline_protonet")
    os.makedirs(baseline_dir, exist_ok=True)
    logs_dir = osp.join(baseline_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    log = make_file_logger(osp.join(logs_dir, "protonet_baseline.log"))

    log_every_epoch = max(1, int(args.get("log_every_epoch", 5)))
    quiet_console = bool(args.get("quiet_console", True))

    splits = splits or prepare_splits(args, save_path)

    seed_summaries: List[Dict] = []
    epoch_rows: List[Dict] = []

    for seed_value in args["seeds"]:
        log(f"===== ProtoNet Seed {seed_value} =====", echo=(not quiet_console))
        set_seed(seed_value)
        seed_dir = osp.join(baseline_dir, f"seed_{seed_value}")
        os.makedirs(seed_dir, exist_ok=True)

        encoder = create_model(modelname, device)
        optimizer = torch.optim.Adam(encoder.parameters(), lr=args["lr"])
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

        best_state = None
        best_val_acc = -1.0
        best_epoch = 0

        for epoch in range(1, args["max-epoch"] + 1):
            encoder.train()
            train_loss = Averager()
            y_true_train, y_pred_train = [], []

            for _category, train_loader in zip(splits.train_categories, splits.train_loaders):
                for _i, batch in enumerate(train_loader, 1):
                    data, _ = batch
                    data = data.to(device)
                    p = args["shot"] * args["train-way"]
                    qq = p + args["query"] * args["train-way"]
                    data_shot, data_query = data[:p], data[p:qq]

                    if args["shot"] == 1:
                        data_shot = torch.cat((data_shot, flip(data_shot, 3)), dim=0)

                    shot_local = 2 if args["shot"] == 1 else args["shot"]
                    proto = encoder(data_shot)
                    proto = proto.reshape(shot_local, args["train-way"], -1).mean(dim=0)
                    query_feat = encoder(data_query)
                    logits = euclidean_metric(query_feat, proto)

                    labels = torch.arange(args["train-way"], device=device).repeat(args["query"]).long()
                    loss = F.cross_entropy(logits, labels)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    train_loss.add(loss.item())
                    preds = torch.argmax(logits, dim=1)
                    y_true_train.extend(labels.detach().cpu().numpy().tolist())
                    y_pred_train.extend(preds.detach().cpu().numpy().tolist())

            train_metrics = compute_classification_metrics(y_true_train, y_pred_train)
            epoch_rows.append({"seed": seed_value, "epoch": epoch, "split": "train", "loss": train_loss.item(), **train_metrics})

            encoder.eval()
            val_loss = Averager()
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

                        shot_local = 2 if args["shot"] == 1 else args["shot"]
                        proto = encoder(data_shot)
                        proto = proto.reshape(shot_local, args["test-way"], -1).mean(dim=0)
                        query_feat = encoder(data_query)
                        logits = euclidean_metric(query_feat, proto)

                        labels = torch.arange(args["test-way"], device=device).repeat(args["query"]).long()
                        loss = F.cross_entropy(logits, labels)

                        val_loss.add(loss.item())
                        preds = torch.argmax(logits, dim=1)
                        y_true_val.extend(labels.detach().cpu().numpy().tolist())
                        y_pred_val.extend(preds.detach().cpu().numpy().tolist())

            val_metrics = compute_classification_metrics(y_true_val, y_pred_val)
            epoch_rows.append({"seed": seed_value, "epoch": epoch, "split": "val", "loss": val_loss.item(), **val_metrics})

            if val_metrics["accuracy"] > best_val_acc:
                best_val_acc = val_metrics["accuracy"]
                best_epoch = epoch
                best_state = copy.deepcopy(encoder.state_dict())

            scheduler.step()
            if epoch == 1 or epoch == args["max-epoch"] or epoch % log_every_epoch == 0:
                log(
                    (
                        f"Seed {seed_value} | Epoch {epoch}/{args['max-epoch']} | "
                        f"TrainAcc={train_metrics['accuracy']:.4f} | "
                        f"ValAcc={val_metrics['accuracy']:.4f}"
                    ),
                    echo=(not quiet_console),
                )

        if best_state is not None:
            encoder.load_state_dict(best_state)
            torch.save(best_state, osp.join(seed_dir, "best_model.pth"))

        encoder.eval()
        test_loss = Averager()
        y_true_test, y_pred_test = [], []
        with torch.no_grad():
            for _i, batch in enumerate(splits.test_loader, 1):
                data, _ = batch
                data = data.to(device)

                p = args["shot"] * args["test-way"]
                data_shot, data_query = data[:p], data[p:]
                if args["shot"] == 1:
                    data_shot = torch.cat((data_shot, flip(data_shot, 3)), dim=0)

                shot_local = 2 if args["shot"] == 1 else args["shot"]
                proto = encoder(data_shot)
                proto = proto.reshape(shot_local, args["test-way"], -1).mean(dim=0)
                query_feat = encoder(data_query)
                logits = euclidean_metric(query_feat, proto)

                labels = torch.arange(args["test-way"], device=device).repeat(args["query"]).long()
                loss = F.cross_entropy(logits, labels)

                test_loss.add(loss.item())
                preds = torch.argmax(logits, dim=1)
                y_true_test.extend(labels.detach().cpu().numpy().tolist())
                y_pred_test.extend(preds.detach().cpu().numpy().tolist())

        test_metrics = compute_classification_metrics(y_true_test, y_pred_test)
        epoch_rows.append({"seed": seed_value, "epoch": best_epoch, "split": "test", "loss": test_loss.item(), **test_metrics})

        seed_summaries.append(
            {
                "seed": seed_value,
                "best_val_acc": best_val_acc,
                "best_val_epoch": best_epoch,
                "test_category": splits.test_category,
                "test_acc": test_metrics["accuracy"],
                "test_f1_macro": test_metrics["f1_macro"],
                "test_precision_macro": test_metrics["precision_macro"],
                "test_recall_macro": test_metrics["recall_macro"],
                "test_f1_weighted": test_metrics["f1_weighted"],
            }
        )

    with open(osp.join(baseline_dir, "seed_summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(seed_summaries[0].keys()))
        writer.writeheader()
        writer.writerows(seed_summaries)

    with open(osp.join(baseline_dir, "epoch_metrics_all_seeds.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(epoch_rows[0].keys()))
        writer.writeheader()
        writer.writerows(epoch_rows)

    metrics_for_agg = ["best_val_acc", "test_acc", "test_f1_macro", "test_precision_macro", "test_recall_macro", "test_f1_weighted"]
    aggregate = {"n_seeds": len(seed_summaries)}
    for key in metrics_for_agg:
        values = np.array([row[key] for row in seed_summaries], dtype=np.float64)
        aggregate[f"{key}_mean"] = float(values.mean())
        aggregate[f"{key}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0

    with open(osp.join(baseline_dir, "aggregate_summary.json"), "w", encoding="utf-8") as f:
        json.dump(aggregate, f, indent=2)

    with open(osp.join(baseline_dir, "baseline_config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "method": "protonet_episodic",
                "modelname": modelname,
                "train_way": args["train-way"],
                "test_way": args["test-way"],
                "shot": args["shot"],
                "query": args["query"],
            },
            f,
            indent=2,
        )

    log(f"Saved ProtoNet baseline outputs to: {baseline_dir}", echo=True)
    return baseline_dir
