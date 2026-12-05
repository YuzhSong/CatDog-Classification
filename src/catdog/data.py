from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR10

from catdog.config import Config
from catdog.io import read_json, sha256, write_json

LABEL_MAP = {3: 0, 5: 1}
CLASS_NAMES = ["cat", "dog"]


def make_split(train_targets: list[int], test_targets: list[int], seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    train, val = [], []
    for label in LABEL_MAP:
        indices = np.flatnonzero(np.asarray(train_targets) == label)
        if len(indices) != 5000:
            raise ValueError(f"Expected 5000 official training images for class {label}")
        indices = rng.permutation(indices)
        train.extend(indices[:4000].tolist())
        val.extend(indices[4000:].tolist())
    test = [i for i, label in enumerate(test_targets) if label in LABEL_MAP]
    manifest = {
        "version": 1,
        "dataset": "torchvision.CIFAR10/python",
        "archive_md5": CIFAR10.tgz_md5,
        "split_seed": seed,
        "label_map": {str(k): v for k, v in LABEL_MAP.items()},
        "class_names": CLASS_NAMES,
        "sources": {"train": "official_train", "val": "official_train", "test": "official_test"},
        "train": sorted(train),
        "val": sorted(val),
        "test": test,
    }
    validate_split(manifest, train_targets, test_targets, seed)
    return manifest


def validate_split(manifest: dict, train_targets: list[int], test_targets: list[int], seed: int):
    if manifest.get("version") != 1 or manifest.get("split_seed") != seed:
        raise ValueError("Split version/seed mismatch; use the original split file")
    if manifest.get("label_map") != {"3": 0, "5": 1}:
        raise ValueError("Unexpected cat/dog label mapping")
    if manifest.get("sources") != {
        "train": "official_train",
        "val": "official_train",
        "test": "official_test",
    }:
        raise ValueError("Invalid official data sources")
    for split, expected_per_class in (("train", 4000), ("val", 1000), ("test", 1000)):
        indices = manifest[split]
        targets = test_targets if split == "test" else train_targets
        if len(indices) != len(set(indices)):
            raise ValueError(f"Duplicate indices in {split}")
        if any(not isinstance(i, int) or i < 0 or i >= len(targets) for i in indices):
            raise ValueError(f"Invalid index in {split}")
        counts = Counter(targets[i] for i in indices)
        if counts != Counter({3: expected_per_class, 5: expected_per_class}):
            raise ValueError(f"Invalid class balance in {split}: {counts}")
    if set(manifest["train"]) & set(manifest["val"]):
        raise ValueError("Training/validation leakage")
    expected = {i for i, label in enumerate(train_targets) if label in LABEL_MAP}
    if set(manifest["train"]) | set(manifest["val"]) != expected:
        raise ValueError("Incomplete official training partition")


def prepare_data(config: Config, download: bool = False) -> dict:
    train = CIFAR10(config.data_root, train=True, download=download)
    test = CIFAR10(config.data_root, train=False, download=download)
    path = Path(config.split_file)
    if path.exists():
        manifest = read_json(path)
        validate_split(manifest, train.targets, test.targets, config.split_seed)
    else:
        manifest = make_split(train.targets, test.targets, config.split_seed)
        write_json(path, manifest)
    return manifest


def subset_indices(indices: list[int], targets: list[int], fraction: float, seed: int) -> list[int]:
    if fraction == 1:
        return indices
    rng = np.random.default_rng(seed)
    selected = []
    for label in LABEL_MAP:
        group = [i for i in indices if targets[i] == label]
        count = max(1, int(len(group) * fraction))
        selected.extend(rng.choice(group, count, replace=False).tolist())
    return sorted(selected)


class BinaryCifar(Dataset):
    def __init__(self, raw: CIFAR10, indices: list[int], transform):
        self.raw, self.indices, self.transform = raw, indices, transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original = self.indices[index]
        image = Image.fromarray(self.raw.data[original])
        return self.transform(image), LABEL_MAP[self.raw.targets[original]], original

    def image(self, original_index: int) -> Image.Image:
        return Image.fromarray(self.raw.data[original_index])


class SyntheticImages(Dataset):
    """Deterministic, clearly synthetic input for offline pipeline checks only."""

    def __init__(self, transform, size=4):
        self.transform, self.size = transform, size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        pixels = np.random.default_rng(index).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        return self.transform(Image.fromarray(pixels)), index % 2, index


def get_dataset(config: Config, split: str, transform):
    if config.synthetic:
        if split == "test":
            raise ValueError("Synthetic data cannot be used for final testing")
        return SyntheticImages(transform)
    manifest = read_json(config.split_file)
    raw = CIFAR10(config.data_root, train=split != "test", download=False)
    indices = manifest[split]
    if split == "train":
        indices = subset_indices(indices, raw.targets, config.train_fraction, config.split_seed)
    return BinaryCifar(raw, indices, transform)


def seed_worker(worker_id: int):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def loader(dataset, config: Config, train: bool, generator=None):
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=train,
        num_workers=config.num_workers,
        pin_memory=config.device.startswith("cuda"),
        worker_init_fn=seed_worker,
        generator=generator,
    )


def split_fingerprint(config: Config) -> str:
    return "synthetic-not-an-experiment" if config.synthetic else sha256(config.split_file)
