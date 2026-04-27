from __future__ import annotations

import random
import time
from collections import OrderedDict
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from tqdm import tqdm


def select_device(min_cuda_major: int = 7) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")

    major, _minor = torch.cuda.get_device_capability(0)
    if major < min_cuda_major:
        print(
            f"GPU capability sm_{major}x is below required sm_{min_cuda_major}x. "
            "Falling back to CPU."
        )
        return torch.device("cpu")
    return torch.device("cuda")


def set_seed(seed_value: int) -> None:
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def flip(x: torch.Tensor, dim: int) -> torch.Tensor:
    dim = x.dim() + dim if dim < 0 else dim
    indices = [slice(None, None) if i != dim else torch.arange(x.size(i) - 1, -1, -1).long() for i in range(x.dim())]
    return x[tuple(indices)]


class Averager:
    def __init__(self) -> None:
        self.n = 0
        self.v = 0.0

    def add(self, x: float) -> None:
        self.v = (self.v * self.n + x) / (self.n + 1)
        self.n += 1

    def item(self) -> float:
        return float(self.v)


class Timer:
    def __init__(self) -> None:
        self.o = time.time()

    def measure(self, p: float = 1.0) -> str:
        x = int((time.time() - self.o) / p)
        if x >= 3600:
            return f"{x / 3600:.1f}h"
        if x >= 60:
            return f"{round(x / 60)}m"
        return f"{x}s"


def compute_classification_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    if len(y_true_arr) == 0:
        return {
            "accuracy": 0.0,
            "precision_macro": 0.0,
            "recall_macro": 0.0,
            "f1_macro": 0.0,
            "precision_weighted": 0.0,
            "recall_weighted": 0.0,
            "f1_weighted": 0.0,
        }

    classes = np.unique(np.concatenate([y_true_arr, y_pred_arr]))
    class_support = np.array([(y_true_arr == c).sum() for c in classes], dtype=np.float64)
    pred_support = np.array([(y_pred_arr == c).sum() for c in classes], dtype=np.float64)

    precision_list: List[float] = []
    recall_list: List[float] = []
    f1_list: List[float] = []

    for idx, c in enumerate(classes):
        tp = np.logical_and(y_true_arr == c, y_pred_arr == c).sum()
        fp = pred_support[idx] - tp
        fn = class_support[idx] - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        precision_list.append(float(precision))
        recall_list.append(float(recall))
        f1_list.append(float(f1))

    precision_macro = float(np.mean(precision_list))
    recall_macro = float(np.mean(recall_list))
    f1_macro = float(np.mean(f1_list))

    weights = class_support / class_support.sum() if class_support.sum() > 0 else np.zeros_like(class_support)
    precision_weighted = float(np.sum(weights * np.array(precision_list)))
    recall_weighted = float(np.sum(weights * np.array(recall_list)))
    f1_weighted = float(np.sum(weights * np.array(f1_list)))
    accuracy = float((y_true_arr == y_pred_arr).mean())

    return {
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
    }


def compute_confusion_matrix(y_true: List[int], y_pred: List[int], n_classes: int) -> List[List[int]]:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm.tolist()


def clone_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.clone()


def clone_state_dict(state_dict: OrderedDict) -> OrderedDict:
    return OrderedDict([(name, clone_tensor(param)) for name, param in state_dict.items()])


def make_file_logger(log_file_path: str):
    def _log(message: str, echo: bool = False) -> None:
        with open(log_file_path, "a", encoding="utf-8") as f:
            f.write(message + "\n")
        if echo:
            print(message)

    return _log


def iter_batches(loader, desc: str, use_tqdm: bool):
    if use_tqdm:
        return tqdm(enumerate(loader, 1), desc=desc, leave=False)
    return enumerate(loader, 1)
