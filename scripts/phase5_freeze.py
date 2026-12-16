"""Rebuild the locked list from validation archives only. No access to images or test scores."""

import json
from pathlib import Path

from phase4_audit import ARCHIVE, BASE, SPLIT, audit, read, reference, require, source

from catdog.config import Config

ROOT = Path("docs/phase5")
SEEDS = [42, 123, 2026]
GROUPS = ["B01", "V01", "C2_V01", "B02", "O02", "B03", "T03"]
DEMO = ["V01", "O02", "T03", "C2_V01"]
PAIRS = [["V01", "B01"], ["C2_V01", "V01"], ["O02", "B02"], ["T03", "B03"]]


def run_id(group, seed):
    if seed == 42:
        return group
    prefix = {"C2_V01": "", "O02": "J_"}.get(group, "A_")
    return f"{prefix}{group}_{seed}"


def freeze():
    labels = reference()
    entries = []
    for group in GROUPS:
        for seed in SEEDS:
            i = run_id(group, seed)
            folder = ARCHIVE / i if (ARCHIVE / i).is_dir() else source(i)
            result = read(folder / "result.json")
            c = Config(**result["config"]).validate()
            require(
                c.seed == seed
                and c.experiment_id == i
                and c.epochs == 10
                and c.train_fraction == 1
                and not c.synthetic,
                i,
            )
            row = audit(folder, c, labels)
            if folder.parent == ARCHIVE:
                checksum = read(folder / "manifest.json")["sha256"]
                root = "phase4"
            else:
                checksum = read(folder / "eval_val/metrics.json")["checkpoint_sha256"]
                root = "original"
            meta = read(folder / "model.json")["preprocessing"]
            base = {"vgg11": "B01", "resnet18": "B02", "vit_small": "B03"}[c.model]
            require(meta == read(BASE / base / "model.json")["preprocessing"], i + " preprocessing")
            entries.append(
                dict(
                    group=group,
                    id=i,
                    seed=seed,
                    epoch=row["best"],
                    demo=seed == 42 and group in DEMO,
                    root=root,
                    path=result["checkpoint"],
                    sha256=checksum,
                    config=c.to_dict(),
                    fingerprint=c.fingerprint,
                    preprocessing=meta,
                    validation=result["best_val"],
                    archive=folder.as_posix(),
                )
            )
    require(len({x["sha256"] for x in entries}) == 21, "Duplicate weight")
    return dict(
        source_commit="a541f7c9ef37cbe183181e6e18ddd6f7652c82c0",
        split_sha256=SPLIT,
        split_file="data/splits/cifar10_catdog_seed42.json",
        classes=["cat", "dog"],
        label_map={"3": 0, "5": 1},
        seeds=SEEDS,
        pairs=PAIRS,
        demo_seed=42,
        primary="T03",
        confidence_threshold=0.95,
        ece_bins=10,
        selection="max validation accuracy, then min hard-label CE",
        precision_recall="macro",
        brier="binary dog",
        inference="FP32",
        entries=entries,
    )


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "MODEL_MANIFEST.json"
    data = freeze()
    if path.exists():
        require(read(path) == data, "Frozen manifest mismatch")
    else:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    for x in data["entries"]:
        print(x["id"], x["epoch"], x["sha256"][:8])
