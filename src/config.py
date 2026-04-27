from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import List


@dataclass
class ExperimentConfig:
    data_path: str = "/kaggle/input/ui-smells-dataset-separate/ui-smell-dataset-filtered/ui-smell-dataset-filtered"
    save_root: str = "/kaggle/working/save"
    modelname: str = "efnetb3"

    num_sampler: int = 100
    max_epoch: int = 20
    save_epoch: int = 5

    shot: int = 5
    query: int = 5
    train_way: int = 5
    test_way: int = 5

    seeds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    lamb: float = 0.03
    lr: float = 0.001
    log_every_epoch: int = 5
    use_tqdm: bool = False
    quiet_console: bool = True

    val_categories: List[str] = field(default_factory=lambda: ["form", "tutorial"])
    test_category: str = "login"

    def build_save_path(self) -> str:
        now = datetime.now()
        stamp = f"{now.year:04d}_{now.month:02d}_{now.day:02d}_{now.hour:02d}_{now.minute:02d}"
        run_name = f"{self.modelname}-{self.shot}-{self.lamb}-{self.lr}-{self.num_sampler}_{stamp}"
        return f"{self.save_root}/{run_name}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["save-path"] = self.build_save_path()
        d["max-epoch"] = d.pop("max_epoch")
        d["save-epoch"] = d.pop("save_epoch")
        d["train-way"] = d.pop("train_way")
        d["test-way"] = d.pop("test_way")
        d["data-path"] = d.pop("data_path")
        d["subspace-dim"] = max(1, self.shot - 1)
        d["seed"] = self.seeds[0]
        return d
