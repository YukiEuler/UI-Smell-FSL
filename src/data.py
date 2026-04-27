from __future__ import annotations

import csv
import json
import os
import os.path as osp
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


ALL_CATEGORIES = [
    "bare", "form", "menu", "modal", "news", "other", "profile",
    "settings", "terms", "tutorial", "login", "gallery", "list",
]


class UiSmell(Dataset):
    def __init__(self, setname: str, img_path: str, category: str):
        root_path = osp.join(img_path, category, "materials")
        csv_path = osp.join(root_path, f"{setname}.csv")

        image_root = osp.join(img_path, category)
        data: List[str] = []
        label: List[int] = []
        sample_meta: List[Dict[str, str]] = []

        label_map: Dict[str, int] = {}
        label_counter = 0

        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = row.get("filename") or row.get("name") or row.get("image")
                lbl = row.get("label") or row.get("class")
                if name is None or lbl is None:
                    raw_values = list(row.values())
                    if len(raw_values) < 2:
                        continue
                    name, lbl = raw_values[0], raw_values[1]

                if lbl not in label_map:
                    label_map[lbl] = label_counter
                    label_counter += 1

                path = osp.join(image_root, name)
                data.append(path)
                label.append(label_map[lbl])

                original_screen_id = row.get("original_screen_id")
                if not original_screen_id:
                    original_screen_id = osp.splitext(osp.basename(name))[0]

                sample_meta.append(
                    {
                        "path": path,
                        "label_str": lbl,
                        "label_id": str(label_map[lbl]),
                        "category": category,
                        "split": setname,
                        "original_screen_id": original_screen_id,
                        "augmentation_type": row.get("augmentation_type", "unknown"),
                        "is_synthetic": str(row.get("is_synthetic", "unknown")).lower(),
                    }
                )

        self.data = data
        self.label = label
        self.label_map = label_map
        self.sample_meta = sample_meta

        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: int):
        path, label = self.data[i], self.label[i]
        img = Image.open(path).convert("RGB")
        img = img.resize((84, 84)).convert("RGB")
        image = self.transform(img)
        return image, label


class CategoriesSampler:
    def __init__(self, label: Sequence[int], n_batch: int, n_cls: int, n_per: int):
        self.n_batch = n_batch
        self.n_cls = n_cls
        self.n_per = n_per

        label_arr = np.array(label)
        self.m_ind = []
        for i in range(max(label_arr) + 1):
            ind = np.argwhere(label_arr == i).reshape(-1)
            ind_t = torch.from_numpy(ind)
            if len(ind_t) > 4:
                self.m_ind.append(ind_t)

    def __len__(self):
        return self.n_batch

    def __iter__(self):
        for _ in range(self.n_batch):
            batch = []
            classes = torch.randperm(len(self.m_ind))[: self.n_cls]
            for c in classes:
                l = self.m_ind[c]
                pos = torch.randperm(len(l))[: self.n_per]
                batch.append(l[pos])
            yield torch.stack(batch).t().reshape(-1)


@dataclass
class SplitArtifacts:
    train_categories: List[str]
    val_categories: List[str]
    test_category: str
    train_loaders: List[DataLoader]
    val_loaders: List[DataLoader]
    test_loader: DataLoader
    train_sets: List[UiSmell]
    val_sets: List[UiSmell]
    testset: UiSmell


def _collect_original_ids(dataset_list: Sequence[UiSmell]):
    ids = set()
    for ds in dataset_list:
        for m in ds.sample_meta:
            ids.add((m["category"], m["original_screen_id"]))
    return ids


def prepare_splits(args: dict, save_path: str) -> SplitArtifacts:
    val_categories = args.get("val_categories", ["form", "tutorial"])
    test_category = args.get("test_category", "login")
    train_categories = [c for c in ALL_CATEGORIES if c not in val_categories + [test_category]]

    train_loaders: List[DataLoader] = []
    val_loaders: List[DataLoader] = []
    train_sets: List[UiSmell] = []
    val_sets: List[UiSmell] = []

    for category in train_categories:
        trainset = UiSmell("train", args["data-path"], category=category)
        sampler = CategoriesSampler(trainset.label, args["num_sampler"], args["train-way"], args["shot"] + args["query"])
        train_loaders.append(DataLoader(dataset=trainset, batch_sampler=sampler, shuffle=False))
        train_sets.append(trainset)

    for category in val_categories:
        valset = UiSmell("val", args["data-path"], category=category)
        sampler = CategoriesSampler(valset.label, args["num_sampler"], args["test-way"], args["shot"] + args["query"])
        val_loaders.append(DataLoader(dataset=valset, batch_sampler=sampler, shuffle=False))
        val_sets.append(valset)

    testset = UiSmell("test", args["data-path"], category=test_category)
    test_sampler = CategoriesSampler(testset.label, args["num_sampler"], args["test-way"], args["shot"] + args["query"])
    test_loader = DataLoader(dataset=testset, batch_sampler=test_sampler, shuffle=False)

    train_ids = _collect_original_ids(train_sets)
    val_ids = _collect_original_ids(val_sets)
    test_ids = _collect_original_ids([testset])

    assert len(train_ids.intersection(val_ids)) == 0, "Leakage detected train-val overlap"
    assert len(train_ids.intersection(test_ids)) == 0, "Leakage detected train-test overlap"
    assert len(val_ids.intersection(test_ids)) == 0, "Leakage detected val-test overlap"

    os.makedirs(save_path, exist_ok=True)
    manifest = {
        "train_categories": train_categories,
        "val_categories": val_categories,
        "test_category": test_category,
        "num_train_original_ids": len(train_ids),
        "num_val_original_ids": len(val_ids),
        "num_test_original_ids": len(test_ids),
    }
    with open(osp.join(save_path, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return SplitArtifacts(
        train_categories=train_categories,
        val_categories=val_categories,
        test_category=test_category,
        train_loaders=train_loaders,
        val_loaders=val_loaders,
        test_loader=test_loader,
        train_sets=train_sets,
        val_sets=val_sets,
        testset=testset,
    )
