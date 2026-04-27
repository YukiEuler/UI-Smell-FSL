from __future__ import annotations

import csv
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


def _aggregate_curve(rows, split_name, metric_name, category_name=None):
    bucket = defaultdict(list)
    for r in rows:
        if r["split"] != split_name:
            continue
        if category_name is not None and r["category"] != category_name:
            continue
        bucket[r["epoch"]].append(r[metric_name])

    epochs = sorted(bucket.keys())
    mean_vals = []
    std_vals = []
    for ep in epochs:
        vals = np.array(bucket[ep], dtype=np.float64)
        mean_vals.append(vals.mean())
        std_vals.append(vals.std(ddof=1) if len(vals) > 1 else 0.0)
    return np.array(epochs), np.array(mean_vals), np.array(std_vals)


def generate_figures(save_path: str) -> str:
    epoch_csv_path = os.path.join(save_path, "epoch_metrics_all_seeds.csv")
    confusion_json_path = os.path.join(save_path, "confusion_matrices_all_seeds.json")
    manifest_path = os.path.join(save_path, "split_manifest.json")
    fig_dir = os.path.join(save_path, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    if not os.path.exists(epoch_csv_path):
        raise FileNotFoundError(f"Per-epoch metrics not found: {epoch_csv_path}")

    rows = []
    with open(epoch_csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "seed": int(row["seed"]),
                    "epoch": int(row["epoch"]),
                    "split": row["split"],
                    "category": row["category"],
                    "loss": float(row["loss"]),
                    "accuracy": float(row["accuracy"]),
                    "precision_macro": float(row["precision_macro"]),
                    "recall_macro": float(row["recall_macro"]),
                    "f1_macro": float(row["f1_macro"]),
                    "precision_weighted": float(row["precision_weighted"]),
                    "recall_weighted": float(row["recall_weighted"]),
                    "f1_weighted": float(row["f1_weighted"]),
                }
            )

    test_category_local = None
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        test_category_local = manifest.get("test_category")

    for metric_name, metric_title, y_lim in [
        ("accuracy", "Accuracy", (0.0, 1.0)),
        ("f1_macro", "F1 Macro", (0.0, 1.0)),
        ("loss", "Loss", None),
    ]:
        plt.figure(figsize=(8, 5))
        for split_name in ["train", "val", "test"]:
            category_name = test_category_local if split_name == "test" else None
            ep, mean_vals, std_vals = _aggregate_curve(rows, split_name, metric_name, category_name)
            if len(ep) == 0:
                continue
            label = split_name if category_name is None else f"{split_name} ({category_name})"
            plt.plot(ep, mean_vals, label=label)
            plt.fill_between(ep, mean_vals - std_vals, mean_vals + std_vals, alpha=0.2)

        plt.xlabel("Epoch")
        plt.ylabel(metric_title)
        plt.title(f"{metric_title} Across Epochs (mean +/- std over seeds)")
        if y_lim is not None:
            plt.ylim(*y_lim)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, f"curve_{metric_name}.png"), dpi=200)
        plt.close()

    if os.path.exists(confusion_json_path):
        with open(confusion_json_path, "r", encoding="utf-8") as f:
            conf_all = json.load(f)

        if test_category_local is None:
            test_candidates = [r["category"] for r in rows if r["split"] == "test"]
            if len(test_candidates) > 0:
                test_category_local = test_candidates[0]

        cm_list = []
        for _seed_key, seed_data in conf_all.items():
            if test_category_local not in seed_data:
                continue
            test_cms = seed_data[test_category_local].get("test", [])
            if len(test_cms) == 0:
                continue
            cm_list.append(np.array(test_cms[-1], dtype=np.float64))

        if len(cm_list) > 0:
            cm_mean = np.mean(np.stack(cm_list, axis=0), axis=0)
            plt.figure(figsize=(6.5, 5.5))
            plt.imshow(cm_mean, interpolation="nearest", cmap="Blues")
            plt.title(f"Mean Test Confusion Matrix ({test_category_local})")
            plt.colorbar(fraction=0.046, pad=0.04)
            plt.xlabel("Predicted label")
            plt.ylabel("True label")

            n_class = cm_mean.shape[0]
            for i in range(n_class):
                for j in range(n_class):
                    val = cm_mean[i, j]
                    color = "white" if val > cm_mean.max() * 0.5 else "black"
                    plt.text(j, i, f"{val:.1f}", ha="center", va="center", color=color, fontsize=8)

            plt.tight_layout()
            plt.savefig(os.path.join(fig_dir, "confusion_test_mean.png"), dpi=220)
            plt.close()

    print(f"Figures saved to: {fig_dir}")
    return fig_dir
