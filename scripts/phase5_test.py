"""Single frozen evaluation. Does not promote or modify any training artifact."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import torch
from phase4_audit import read, require, sha
from phase5_freeze import ROOT, freeze
from torchvision.datasets import CIFAR10

from catdog.config import Config
from catdog.data import CLASS_NAMES, LABEL_MAP, get_dataset, loader, validate_split
from catdog.engine import epoch_pass
from catdog.evaluate import load_trained, predict
from catdog.io import write_csv, write_json
from catdog.models import build_transforms
from catdog.queue import gpu_lock

LOCK = "41390c7e3a56b94d647cca8ab369ebc40d9e940dd3d67c2a86831c8a543e7adf"


def verify_manifest(data):
    require(
        hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() == LOCK,
        "Changed freeze",
    )


def check_entry(entry, path, split_hash):
    require(path.name == "best.pt" and sha(path) == entry["sha256"], entry["id"] + " weight")
    ck = torch.load(path, map_location="meta", weights_only=False)
    result = read(path.parent / "result.json")
    require(
        ck["epoch"] == entry["epoch"] == result["best_epoch"]
        and ck["class_names"] == CLASS_NAMES
        and ck["metrics"] == entry["validation"] == result["best_val"]
        and ck["model_meta"] == entry["preprocessing"]
        and ck["model"]
        and ck["split_sha256"] == result["split_sha256"] == split_hash
        and Config(**ck["config"]).validate().to_dict() == entry["config"]
        and Config(**result["config"]).validate().fingerprint
        == entry["fingerprint"]
        == ck["config_fingerprint"]
        and result["status"] == "completed"
        and result["epochs_completed"] == 10,
        entry["id"] + " metadata",
    )
    print("checked", entry["id"], entry["sha256"], flush=True)


def demo(items, paths, image):
    package = Path("outputs/phase5/demo")
    package.mkdir(parents=True, exist_ok=True)
    rows = []
    for e, path in zip(items, paths, strict=True):
        if not e["demo"]:
            continue
        dest = package / (e["group"] + ".pt")
        if not dest.exists():
            shutil.copyfile(path, dest)
        require(sha(dest) == e["sha256"], "Demo hash")
        first = predict(dest, image, "cpu")
        second = predict(dest, image, "cpu")
        p, q = first["cat_probability"], first["dog_probability"]
        require(
            first == second
            and 0 <= p <= 1
            and 0 <= q <= 1
            and abs(p + q - 1) < 1e-6
            and first["predicted_class"] == CLASS_NAMES[int(q > p)],
            "Invalid demo prediction",
        )
        rows.append(dict(group=e["group"], sha256=e["sha256"], image_sha256=sha(image), **first))
    require(len(rows) == 4, "Missing demo")
    (package / "SHA256SUMS").write_text("".join(f"{r['sha256']}  {r['group']}.pt\n" for r in rows))
    write_json(ROOT / "demo_checks.json", rows)
    shutil.copyfile(ROOT / "MODEL_MANIFEST.json", package / "MODEL_MANIFEST.json")


def main(args):
    data = read(ROOT / "MODEL_MANIFEST.json")
    verify_manifest(data)
    require(data == freeze(), "Archive mismatch")
    split_path = args.original / data["split_file"]
    require(sha(split_path) == data["split_sha256"], "Wrong split")
    split = read(split_path)
    items = data["entries"]
    paths = [getattr(args, e["root"]) / e["path"] for e in items]
    for e, path in zip(items, paths, strict=True):
        check_entry(e, path, data["split_sha256"])
    torch.set_num_threads(4)
    home = args.original / "data"
    train = CIFAR10(home, train=True)
    with tempfile.TemporaryDirectory() as d:
        image = Path(d) / "validation.png"
        train[split["val"][0]][0].save(image)
        demo(items, paths, image)
    print("Demo passed", flush=True)
    if not args.final_test:
        return
    test = CIFAR10(home, train=False)
    validate_split(split, train.targets, test.targets, 42)
    labels = {i: LABEL_MAP[test.targets[i]] for i in split["test"]}
    require(len(labels) == 2000 and sum(labels.values()) == 1000, "Test balance")
    hashes = {
        part: {hashlib.sha256(raw.data[i].tobytes()).hexdigest() for i in split[part]}
        for part, raw in [("train", train), ("val", train), ("test", test)]
    }
    overlaps = {
        a + "_" + b: len(hashes[a] & hashes[b])
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]
    }
    write_json(
        ROOT / "split_audit.json", dict(overlaps=overlaps, split_sha256=data["split_sha256"])
    )
    print("Exact pixel overlaps", overlaps, flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    for e, path in zip(items, paths, strict=True):
        folder = ROOT / "test" / e["id"]
        if (folder / "metrics.json").exists():
            previous = read(folder / "metrics.json")
            require(
                previous["sha256"] == e["sha256"]
                and previous["predictions_sha256"] == sha(folder / "predictions.csv"),
                "Invalid prior result",
            )
            continue
        require(sha(path) == e["sha256"], "Changed weight")
        model, c, ck = load_trained(path, "cuda", home, split_path)
        c.num_workers = 2
        dataset = get_dataset(c, "test", build_transforms(c, ck["model_meta"], False))
        require(dataset[0][0].shape == (3, 224, 224), "Input size")
        metrics = epoch_pass(model, loader(dataset, c, False), c.device, False)
        rows = metrics.pop("predictions")
        require(
            len(rows) == 2000 and {r["index"]: r["target"] for r in rows} == labels,
            "Wrong test labels",
        )
        write_csv(folder / "predictions.csv", rows)
        write_json(
            folder / "metrics.json",
            dict(
                **metrics,
                sha256=e["sha256"],
                id=e["id"],
                split="test",
                lock=LOCK,
                predictions_sha256=sha(folder / "predictions.csv"),
            ),
        )
        print("completed", e["id"], metrics["sample_count"], flush=True)
        del model, ck, dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--phase4", type=Path, required=True)
    parser.add_argument("--final-test", action="store_true")
    with gpu_lock("cuda"):
        main(parser.parse_args())
