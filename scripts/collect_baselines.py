"""Run on the training server; export audited lightweight Baseline evidence."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from catdog.config import Config, load_config
from catdog.evaluate import evaluate
from catdog.io import read_json, sha256, write_csv, write_json

EXPECTED_SPLIT = "c7a9d1dce2b836a300d6382d0d5cd6be86cfb22ef15d612ec167f7ea2f43913e"
DESTINATION = Path("docs/evidence/baseline_seed42")


def main():
    assert not list(Path("outputs").glob("T*")), "This export is restricted to Baselines"
    assert not list(Path("outputs").glob("*/seed*/eval_test")), "Test evaluation is out of scope"
    destination = DESTINATION
    destination.mkdir(parents=True, exist_ok=True)
    results, histories, summary, predictions = [], {}, [], {}
    protocol = None
    for identity, name in (("B01", "vgg11"), ("B02", "resnet18"), ("B03", "vit_small")):
        run = Path("outputs") / identity / "seed42"
        result = read_json(run / "result.json")
        config = Config(**result["config"])
        declared = load_config(next(Path("configs/experiments").glob(f"{identity}_*.yaml")))
        assert config.fingerprint == declared.fingerprint
        assert result["status"] == "completed" and result["epochs_completed"] == 10
        assert result["train_samples"] == 8000 and result["val_samples"] == 2000
        assert result["model"] == name and config.seed == 42 and config.pretrained
        assert not config.synthetic and config.train_fraction == 1 and config.stage == "screening"
        assert config.fingerprint == result["config_fingerprint"]
        assert result["split_sha256"] == EXPECTED_SPLIT == sha256(run / "split.json")
        assert sha256(config.split_file) == EXPECTED_SPLIT
        assert not (run / "failure.json").exists()
        assert not (run / "eval_test").exists()
        normalized = config.to_dict()
        for key in ("experiment_id", "model", "purpose"):
            normalized.pop(key)
        if protocol is None:
            protocol = normalized
        assert normalized == protocol, "Baseline protocols differ"
        for checkpoint in ("best.pt", "last.pt"):
            assert (run / checkpoint).stat().st_size > 1_000_000
        state = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        assert len(state["history"]) == 10 and state["config_fingerprint"] == config.fingerprint
        assert state["split_sha256"] == EXPECTED_SPLIT
        assert all(key in state for key in ("optimizer", "scheduler", "scaler", "rng"))
        del state
        if not (run / "eval_val/metrics.json").exists():
            evaluate(run / "best.pt", device="cuda")
        metrics = read_json(run / "eval_val/metrics.json")
        assert metrics["split"] == "val" and metrics["sample_count"] == 2000
        assert metrics["checkpoint_sha256"] == sha256(run / "best.pt")
        assert metrics["split_sha256"] == EXPECTED_SPLIT
        assert metrics["accuracy"] == result["best_val"]["accuracy"]
        with (run / "history.csv").open(newline="", encoding="utf-8") as stream:
            history = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
        assert [row["epoch"] for row in history] == list(range(1, 11))
        assert all(np.isfinite(v) for row in history for v in row.values())
        best = max(history, key=lambda r: (r["val_accuracy"], -r["val_loss"]))
        assert int(best["epoch"]) == result["best_epoch"]
        assert best["val_accuracy"] == result["best_val"]["accuracy"]
        with (run / "eval_val/predictions.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        predictions[identity] = {
            int(r["index"]): (int(r["target"]), int(r["prediction"])) for r in rows
        }
        assert len(predictions[identity]) == 2000
        target = destination / identity
        target.mkdir(exist_ok=True)
        for filename in (
            "result.json",
            "history.csv",
            "config.yaml",
            "environment.json",
            "model.json",
            "split.json",
            "curves.png",
            "best_val_predictions.csv",
        ):
            shutil.copy2(run / filename, target / filename)
        shutil.copytree(run / "eval_val", target / "eval_val", dirs_exist_ok=True)
        write_json(
            target / "checkpoint_manifest.json",
            {
                "server_directory": str(run.resolve()),
                "best_sha256": sha256(run / "best.pt"),
                "last_sha256": sha256(run / "last.pt"),
                "best_bytes": (run / "best.pt").stat().st_size,
                "last_bytes": (run / "last.pt").stat().st_size,
                "weights_exported": False,
                "resume_state_verified": True,
            },
        )
        histories[identity] = history
        summary.append(
            {
                "id": identity,
                "model": name,
                "best_epoch": result["best_epoch"],
                "best_val_accuracy": metrics["accuracy"],
                "best_val_macro_f1": metrics["macro_f1"],
                "best_val_loss": metrics["loss"],
                "last_val_accuracy": history[-1]["val_accuracy"],
                "last_val_loss": history[-1]["val_loss"],
                "last_train_accuracy": history[-1]["train_accuracy"],
                "last_train_loss": history[-1]["train_loss"],
                "training_seconds": result["training_seconds"],
                "peak_cuda_gib": result["peak_cuda_bytes"] / 1024**3,
                "parameters": result["complexity"]["parameters"],
                "forward_ms_batch1_fp32": metrics["forward_ms_batch1_fp32"],
            }
        )
        results.append(result)
    common_indices = set(predictions["B01"])
    assert all(set(rows) == common_indices for rows in predictions.values())
    assert all(len({rows[i][0] for rows in predictions.values()}) == 1 for i in common_indices)
    pairwise = []
    for a, b in (("B01", "B02"), ("B01", "B03"), ("B02", "B03")):
        counts = {"a_only_correct": 0, "b_only_correct": 0, "both_correct": 0, "both_wrong": 0}
        for i in common_indices:
            ca = predictions[a][i][0] == predictions[a][i][1]
            cb = predictions[b][i][0] == predictions[b][i][1]
            key = (
                "both_correct"
                if ca and cb
                else "a_only_correct"
                if ca
                else "b_only_correct"
                if cb
                else "both_wrong"
            )
            counts[key] += 1
        pairwise.append({"a": a, "b": b, **counts})
    write_csv(destination / "summary.csv", summary)
    write_json(
        destination / "audit.json",
        {
            "passed": True,
            "completed_baselines": [r["experiment_id"] for r in results],
            "fixed_split_sha256": EXPECTED_SPLIT,
            "shared_protocol": protocol,
            "validation_only": True,
            "tuning_runs_executed": [],
            "test_evaluations": [],
            "paired_validation_errors": pairwise,
        },
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    colors = {"B01": "#3972ad", "B02": "#dc8835", "B03": "#428569"}
    for identity, history in histories.items():
        epochs = [r["epoch"] for r in history]
        for axis, metric, label in zip(
            axes.flat,
            ("val_accuracy", "val_loss", "train_loss", "learning_rate"),
            (
                "Validation accuracy",
                "Validation cross-entropy",
                "Training cross-entropy",
                "Learning rate at epoch start",
            ),
            strict=True,
        ):
            axis.plot(
                epochs,
                [r[metric] for r in history],
                marker="o",
                label=identity,
                color=colors[identity],
            )
            axis.set(xlabel="Epoch", ylabel=label, xticks=range(1, 11))
            axis.grid(alpha=0.2)
            axis.legend()
    fig.tight_layout()
    fig.savefig(destination / "comparison.png", dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
