from __future__ import annotations

import copy
import csv
import json
import os
import os.path as osp
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .data import SplitArtifacts, prepare_splits
from .models import create_model
from .utils import Averager, compute_classification_metrics, make_file_logger, set_seed


class AggregatedImageDataset(Dataset):
    def __init__(self, dataset_list, global_label_map=None):
        self.samples = []
        label_space = set()

        for ds in dataset_list:
            for i in range(len(ds.data)):
                path = ds.data[i]
                label_str = ds.sample_meta[i]["label_str"]
                self.samples.append((path, label_str))
                label_space.add(label_str)

        if global_label_map is None:
            self.global_label_map = {lbl: idx for idx, lbl in enumerate(sorted(label_space))}
        else:
            self.global_label_map = global_label_map

        self.transform = dataset_list[0].transform if len(dataset_list) > 0 else None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label_str = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = img.resize((84, 84)).convert("RGB")
        image = self.transform(img)
        label = self.global_label_map[label_str]
        return image, label


def run_supervised_baseline(args: dict, device: torch.device, modelname: str, splits: SplitArtifacts | None = None) -> str:
    save_path = args["save-path"]
    baseline_dir = osp.join(save_path, "baseline_supervised")
    os.makedirs(baseline_dir, exist_ok=True)
    logs_dir = osp.join(baseline_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    log = make_file_logger(osp.join(logs_dir, "supervised_baseline.log"))

    log_every_epoch = max(1, int(args.get("log_every_epoch", 5)))
    quiet_console = bool(args.get("quiet_console", True))

    splits = splits or prepare_splits(args, save_path)

    train_ds_tmp = AggregatedImageDataset(splits.train_sets)
    global_label_map = train_ds_tmp.global_label_map

    train_ds = AggregatedImageDataset(splits.train_sets, global_label_map=global_label_map)
    val_ds = AggregatedImageDataset(splits.val_sets, global_label_map=global_label_map)
    test_ds = AggregatedImageDataset([splits.testset], global_label_map=global_label_map)

    num_classes = len(global_label_map)
    baseline_args = {"epochs": args["max-epoch"], "batch_size": 32, "lr": 1e-3}

    seed_summaries: List[Dict] = []
    epoch_rows: List[Dict] = []

    for seed_value in args["seeds"]:
        log(f"===== Supervised Seed {seed_value} =====", echo=(not quiet_console))
        set_seed(seed_value)
        seed_dir = osp.join(baseline_dir, f"seed_{seed_value}")
        os.makedirs(seed_dir, exist_ok=True)

        train_loader = DataLoader(train_ds, batch_size=baseline_args["batch_size"], shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

        encoder = create_model(modelname, device)
        with torch.no_grad():
            dummy = torch.randn(2, 3, 84, 84, device=device)
            feat_dim = encoder(dummy).shape[1]

        head = nn.Linear(feat_dim, num_classes).to(device)
        optimizer = torch.optim.Adam(list(encoder.parameters()) + list(head.parameters()), lr=baseline_args["lr"])
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

        best_state = None
        best_val_acc = -1.0
        best_epoch = 0

        for epoch in range(1, baseline_args["epochs"] + 1):
            encoder.train()
            head.train()

            train_loss = Averager()
            y_true_train, y_pred_train = [], []
            for images, labels in train_loader:
                images = images.to(device)
                labels = labels.to(device)

                logits = head(encoder(images))
                loss = F.cross_entropy(logits, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_loss.add(loss.item())
                preds = torch.argmax(logits, dim=1)
                y_true_train.extend(labels.detach().cpu().numpy().tolist())
                y_pred_train.extend(preds.detach().cpu().numpy().tolist())

            train_metrics = compute_classification_metrics(y_true_train, y_pred_train)

            encoder.eval()
            head.eval()
            val_loss = Averager()
            y_true_val, y_pred_val = [], []
            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device)
                    labels = labels.to(device)
                    logits = head(encoder(images))
                    loss = F.cross_entropy(logits, labels)
                    val_loss.add(loss.item())
                    preds = torch.argmax(logits, dim=1)
                    y_true_val.extend(labels.detach().cpu().numpy().tolist())
                    y_pred_val.extend(preds.detach().cpu().numpy().tolist())

            val_metrics = compute_classification_metrics(y_true_val, y_pred_val)

            epoch_rows.append({"seed": seed_value, "epoch": epoch, "split": "train", "loss": train_loss.item(), **train_metrics})
            epoch_rows.append({"seed": seed_value, "epoch": epoch, "split": "val", "loss": val_loss.item(), **val_metrics})

            if val_metrics["accuracy"] > best_val_acc:
                best_val_acc = val_metrics["accuracy"]
                best_epoch = epoch
                best_state = {"encoder": copy.deepcopy(encoder.state_dict()), "head": copy.deepcopy(head.state_dict())}

            scheduler.step()
            if epoch == 1 or epoch == baseline_args["epochs"] or epoch % log_every_epoch == 0:
                log(
                    (
                        f"Seed {seed_value} | Epoch {epoch}/{baseline_args['epochs']} | "
                        f"TrainAcc={train_metrics['accuracy']:.4f} | "
                        f"ValAcc={val_metrics['accuracy']:.4f}"
                    ),
                    echo=(not quiet_console),
                )

        if best_state is not None:
            encoder.load_state_dict(best_state["encoder"])
            head.load_state_dict(best_state["head"])
            torch.save(best_state, osp.join(seed_dir, "best_model.pth"))

        encoder.eval()
        head.eval()
        test_loss = Averager()
        y_true_test, y_pred_test = [], []
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)
                logits = head(encoder(images))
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
                "method": "supervised_efficientnet_linear",
                "modelname": modelname,
                "num_classes": num_classes,
                "label_map": global_label_map,
                "epochs": baseline_args["epochs"],
                "batch_size": baseline_args["batch_size"],
                "learning_rate": baseline_args["lr"],
            },
            f,
            indent=2,
        )

    log(f"Saved supervised baseline outputs to: {baseline_dir}", echo=True)
    return baseline_dir
