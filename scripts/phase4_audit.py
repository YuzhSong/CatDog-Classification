"""Audit completed phase 4 runs on the server or recompute from archived validation records."""

import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

from catdog.config import Config, load_config

BASE = Path("docs/evidence/baseline_seed42")
ARCHIVE = Path("docs/phase4/evidence")
SPLIT = "c7a9d1dce2b836a300d6382d0d5cd6be86cfb22ef15d612ec167f7ea2f43913e"
PAIRS = [("B01", "V01", "V03"), ("B02", "R02", "R04"), ("B03", "T03", "T04")]


def source(i):
    if i.startswith("B"):
        return BASE / i
    if i.startswith("R"):
        return Path("docs/evidence/phase3_resnet18/raw") / i / "seed42"
    return Path("docs/analysis") / ("vgg11" if i.startswith("V") else "vit_small") / "evidence" / i


def read(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scores(rows, labels):
    require(
        len(rows) == 2000 and {int(x["index"]): int(x["target"]) for x in rows} == labels,
        "Validation set mismatch",
    )
    matrix = [[0, 0], [0, 0]]
    bins = [0.0] * 10
    errors = []
    brier = ce = 0
    for x in rows:
        y, z = int(x["target"]), int(x["prediction"])
        p = [float(x["p_cat"]), float(x["p_dog"])]
        require(
            z in (0, 1)
            and min(p) >= 0
            and max(p) <= 1
            and abs(sum(p) - 1) < 1e-6
            and p[z] == max(p),
            "Invalid probabilities",
        )
        matrix[y][z] += 1
        bins[min(9, int(p[z] * 10))] += p[z] - int(y == z)
        brier += (p[1] - y) ** 2
        ce -= math.log(p[y])
        if z != y:
            errors.append(p[z])
    n = len(rows)
    f1 = sum(d / (2 * d + len(errors)) for d in (matrix[0][0], matrix[1][1]))
    return dict(
        accuracy=1 - len(errors) / n,
        macro_f1=f1,
        probability_ce=ce / n,
        ece=sum(map(abs, bins)) / n,
        brier=brier / n,
        wrong95=sum(p >= 0.95 for p in errors),
        errors=len(errors),
        wrong_conf=sum(errors) / max(1, len(errors)),
    ), matrix


def audit(folder, c, labels, server=False):
    i = c.experiment_id
    result = read(folder / "result.json")
    actual = Config(**result["config"]).validate()
    require(
        actual == c
        and result["config_fingerprint"] == c.fingerprint
        and result["experiment_id"] == i
        and result["seed"] == c.seed
        and result["model"] == c.model
        and result["status"] == "completed"
        and not result["synthetic"]
        and c.pretrained
        and result["split_sha256"] == SPLIT
        and c.split_seed == 42
        and result["train_samples"] == 8000
        and result["val_samples"] == 2000
        and result["epochs_completed"] == c.epochs,
        i + " protocol",
    )
    hist = table(folder / "history.csv")
    require(
        [int(x["epoch"]) for x in hist] == list(range(1, c.epochs + 1))
        and all(math.isfinite(float(v)) for x in hist for v in x.values()),
        i + " history",
    )
    best = max(hist, key=lambda x: (float(x["val_accuracy"]), -float(x["val_loss"])))
    m = result["best_val"]
    metrics, cm = scores(table(folder / "best_val_predictions.csv"), labels)
    require(
        int(best["epoch"]) == result["best_epoch"]
        and cm == m["confusion_matrix"]
        and abs(metrics["probability_ce"] - m["loss"]) < 0.0001,
        i + " predictions",
    )
    metrics["loss"] = m["loss"]
    for key in ("accuracy", "macro_f1", "loss"):
        require(
            abs(metrics[key] - m[key]) < 1e-7 and abs(float(best["val_" + key]) - m[key]) < 1e-7,
            i + " " + key,
        )
    if c.plan == "phase4":
        require(
            load_config(folder / "config.yaml") == c
            and read(folder / "model.json")["preprocessing"]
            == read(
                BASE
                / ("B0" + str(["vgg11", "resnet18", "vit_small"].index(c.model) + 1))
                / "model.json"
            )["preprocessing"],
            i + " weights",
        )
        require("4090" in read(folder / "environment.json")["gpu"], i + " GPU")
        if getattr(c, "head_lr", None) is not None:
            require(
                all(
                    math.isclose(
                        float(x["head_lr"]) * c.learning_rate, float(x["learning_rate"]) * c.head_lr
                    )
                    for x in hist
                ),
                i + " head schedule",
            )
        if server:
            import torch

            path = folder / "best.pt"
            require(
                path.is_file()
                and (folder / "last.pt").is_file()
                and not (folder / "failure.json").exists(),
                i + " checkpoints",
            )
            ck = torch.load(path, weights_only=False, map_location="meta")
            require(
                ck["config_fingerprint"] == c.fingerprint
                and ck["split_sha256"] == SPLIT
                and ck["epoch"] == result["best_epoch"]
                and ck["metrics"] == m
                and ck["model"],
                i + " best.pt",
            )
            manifest = {
                "checkpoint": str(path),
                "sha256": sha(path),
                "bytes": path.stat().st_size,
                "epoch": ck["epoch"],
                "source": {p.name: sha(p) for p in sorted(Path("src/catdog").glob("*.py"))},
            }
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        else:
            manifest = read(folder / "manifest.json")
            require(
                manifest["epoch"] == result["best_epoch"] and len(manifest["sha256"]) == 64,
                i + " manifest",
            )
    return dict(
        id=i,
        seed=c.seed,
        model=c.model,
        epochs=c.epochs,
        best=result["best_epoch"],
        **metrics,
        gap_pp=100 * (float(best["train_accuracy"]) - metrics["accuracy"]),
        end_gap_pp=100 * (float(hist[-1]["train_accuracy"]) - float(hist[-1]["val_accuracy"])),
        end_loss=float(hist[-1]["val_loss"]),
        seconds=result["training_seconds"],
    )


def reference():
    labels = {
        int(x["index"]): int(x["target"]) for x in table(BASE / "B01/best_val_predictions.csv")
    }
    split = read(BASE / "B01/split.json")
    require(
        len(labels) == 2000
        and set(labels) == set(split["val"])
        and not set(labels).intersection(split["train"]),
        "Reference split",
    )
    return labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group")
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    labels = reference()
    paths = sorted((Path("configs/phase4") / args.group).glob("*.yaml"))
    require(
        paths and sha(Path("data/splits/cifar10_catdog_seed42.json")) == SPLIT,
        "Missing plan or split mismatch",
    )
    for path in paths:
        c = load_config(path)
        row = audit(Path(c.output_root) / c.experiment_id / f"seed{c.seed}", c, labels, True)
        if args.archive:
            dest = ARCHIVE / c.experiment_id
            dest.mkdir(parents=True, exist_ok=True)
            for name in (
                "history.csv",
                "config.yaml",
                "result.json",
                "model.json",
                "environment.json",
                "best_val_predictions.csv",
                "manifest.json",
            ):
                shutil.copyfile(
                    Path(c.output_root) / c.experiment_id / f"seed{c.seed}" / name, dest / name
                )
        print(c.experiment_id, row["accuracy"], row["loss"], row["ece"], row["brier"], flush=True)
