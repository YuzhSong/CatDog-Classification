from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

MODELS = ("vgg11", "resnet18", "vit_small")


@dataclass
class Config:
    experiment_id: str = "custom"
    model: str = "resnet18"
    baseline: str = ""
    purpose: str = ""
    plan: str = ""
    owner_role: str = ""
    hypothesis: str = ""
    changed_factor: str = ""
    seed: int = 42
    split_seed: int = 42
    data_root: str = "data"
    split_file: str = "data/splits/cifar10_catdog_seed42.json"
    output_root: str = "outputs"
    pretrained: bool = True
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 1e-4
    head_lr: float | None = None
    label_smoothing: float = 0.0
    weight_decay: float = 0.01
    optimizer: str = "adamw"
    momentum: float = 0.9
    scheduler: str = "cosine"
    warmup_ratio: float = 0.05
    augmentation: str = "flip"
    image_size: int = 224
    amp: bool = True
    num_workers: int = 4
    device: str = "auto"
    deterministic: bool = True
    train_fraction: float = 1.0
    profile: bool = True
    stage: str = "screening"
    synthetic: bool = False

    def validate(self) -> Config:
        if self.head_lr is not None and (
            type(self.head_lr) not in (int, float) or not 0 < self.head_lr < float("inf")
        ):
            raise ValueError("Invalid head_lr")
        if type(self.label_smoothing) not in (int, float) or not 0 <= self.label_smoothing < 1:
            raise ValueError("Invalid label_smoothing")
        for key in ("learning_rate", "weight_decay", "warmup_ratio", "train_fraction"):
            if type(getattr(self, key)) not in (int, float):
                raise ValueError(f"{key} must be numeric; use decimals such as 0.00003 in YAML")
        if self.model not in MODELS:
            raise ValueError(f"Unknown model: {self.model}")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.experiment_id):
            raise ValueError("experiment_id must be a simple directory name")
        if self.epochs < 1 or self.batch_size < 1 or self.num_workers < 0:
            raise ValueError("Invalid epoch, batch size or worker count")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid learning rate or weight decay")
        if self.optimizer not in ("adamw", "sgd") or self.scheduler not in ("cosine", "constant"):
            raise ValueError("Unsupported optimizer or scheduler")
        if self.augmentation not in ("none", "flip", "color_jitter", "light_crop"):
            raise ValueError("Unsupported augmentation")
        if self.image_size != 224:
            raise ValueError("The benchmark fixes all model inputs at 224 x 224")
        if not 0 < self.train_fraction <= 1 or not 0 <= self.warmup_ratio < 1:
            raise ValueError("Invalid train_fraction or warmup_ratio")
        if self.stage not in ("screening", "final", "improvement", "smoke"):
            raise ValueError("Unsupported experiment stage")
        if self.synthetic and self.stage != "smoke":
            raise ValueError("Synthetic data is restricted to smoke checks")
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def fingerprint(self) -> str:
        # Execution location/device can change when moving a run to another machine.
        data = self.to_dict()
        if self.head_lr is None:
            data.pop("head_lr")
        if not self.label_smoothing:
            data.pop("label_smoothing")
        # New descriptive metadata must not invalidate historical checkpoints.
        for key in ("plan", "owner_role", "hypothesis", "changed_factor"):
            data.pop(key)
        for key in ("output_root", "data_root", "split_file", "device", "num_workers", "profile"):
            data.pop(key)
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def load_config(path: str | Path, _seen: set[Path] | None = None) -> Config:
    path = Path(path).resolve()
    seen = set() if _seen is None else _seen
    if path in seen:
        raise ValueError(f"Circular config inheritance: {path}")
    seen.add(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config must contain a mapping: {path}")
    parent = raw.pop("extends", None)
    base = load_config(path.parent / parent, seen).to_dict() if parent else {}
    unknown = set(raw) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    return Config(**(base | raw)).validate()
