from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import yaml

from catdog.config import Config, load_config
from catdog.io import read_json, write_csv, write_json


def experiment_configs(directory: str | Path = "configs/experiments") -> list[Config]:
    return [load_config(path) for path in sorted(Path(directory).glob("*.yaml"))]


def check_plan(directory: str | Path = "configs/experiments") -> dict:
    configs = experiment_configs(directory)
    if not configs:
        raise ValueError("No experiment configs found")
    if any(c.plan == "phase3" for c in configs):
        from catdog.phase3 import validate_phase3

        return validate_phase3(configs)
    by_id = {config.experiment_id: config for config in configs}
    if len(by_id) != len(configs):
        raise ValueError("Duplicate experiment IDs")
    deltas = []
    ignored = {"experiment_id", "baseline", "purpose"}
    baselines = [config for config in configs if config.experiment_id.startswith("B")]
    if len(baselines) != 3 or {c.model for c in baselines} != {"vgg11", "resnet18", "vit_small"}:
        raise ValueError("Expected one baseline for each of the three architectures")
    fixed = baselines[0].to_dict()
    for baseline in baselines:
        if any(
            baseline.to_dict()[key] != value
            for key, value in fixed.items()
            if key not in ignored | {"model"}
        ):
            raise ValueError("Baseline training protocols differ")
    for config in configs:
        if config.baseline:
            if config.baseline not in by_id or not config.baseline.startswith("B"):
                raise ValueError(f"Unknown baseline for {config.experiment_id}: {config.baseline}")
            base = by_id[config.baseline]
            changes = {
                key: {"from": base.to_dict()[key], "to": value}
                for key, value in config.to_dict().items()
                if key not in ignored and base.to_dict()[key] != value
            }
            factors = {"learning_rate", "weight_decay", "augmentation", "optimizer", "scheduler"}
            if len(changes) != 1 or not set(changes) <= factors:
                raise ValueError(f"{config.experiment_id} must change exactly one training factor")
            deltas.append(
                {"id": config.experiment_id, "baseline": config.baseline, "changes": changes}
            )
    if len(deltas) < 10:
        raise ValueError("Expected at least 10 parameter changes, excluding baselines")
    return {"baseline_count": len(baselines), "tuning_count": len(deltas), "deltas": deltas}


def collect_results(output_root: str | Path) -> list[dict]:
    results = []
    for path in sorted(Path(output_root).glob("*/seed*/result.json")):
        result = read_json(path)
        if result.get("status") == "completed":
            results.append(result | {"result_path": str(path)})
    return results


def summarize(output_root: str | Path = "outputs") -> dict:
    import numpy as np

    results = collect_results(output_root)
    rows = []
    groups = defaultdict(list)
    for result in results:
        config, val = result["config"], result["best_val"]
        row = {
            key: result[key]
            for key in (
                "experiment_id",
                "model",
                "seed",
                "stage",
                "synthetic",
                "epochs_completed",
                "best_epoch",
                "training_seconds",
                "peak_cuda_bytes",
                "split_sha256",
                "eligible_for_tuning_count",
                "checkpoint",
            )
        }
        row |= {
            key: config[key]
            for key in (
                "learning_rate",
                "weight_decay",
                "optimizer",
                "scheduler",
                "augmentation",
                "train_fraction",
                "pretrained",
            )
        }
        row |= {
            "best_val_accuracy": val["accuracy"],
            "plan": config.get("plan", ""),
            "owner_role": config.get("owner_role", ""),
            "hypothesis": config.get("hypothesis", ""),
            "best_val_macro_f1": val["macro_f1"],
            "best_val_loss": val["loss"],
            "parameters": result["complexity"]["parameters"],
            "macs": result["complexity"].get("macs"),
            "flops_2x_macs": result["complexity"].get("flops_2x_macs"),
        }
        rows.append(row)
        # Separate every experimental factor except the training seed.
        protocol = config.copy()
        for key in (
            "seed",
            "output_root",
            "data_root",
            "split_file",
            "device",
            "num_workers",
            "profile",
        ):
            protocol.pop(key)
        key = (yaml.safe_dump(protocol, sort_keys=True), result["split_sha256"])
        groups[key].append(row)
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    write_csv(root / "summary.csv", rows)
    repeated = []
    for group in groups.values():
        values = [row["best_val_accuracy"] for row in group]
        repeated.append(
            {
                "experiment_id": group[0]["experiment_id"],
                "model": group[0]["model"],
                "seeds": ",".join(str(row["seed"]) for row in group),
                "n": len(values),
                "split_sha256": group[0]["split_sha256"],
                "val_accuracy_mean": float(np.mean(values)),
                "val_accuracy_sample_std": float(np.std(values, ddof=1))
                if len(values) > 1
                else None,
            }
        )
    write_csv(root / "seed_summary.csv", repeated)
    # Keep final-test results separate; these are never used by select_final.
    test_rows, test_groups = [], defaultdict(list)
    for result in results:
        metrics_path = Path(result["result_path"]).parent / "eval_test/metrics.json"
        if result["stage"] != "final" or result["synthetic"] or not metrics_path.exists():
            continue
        metrics = read_json(metrics_path)
        if (
            metrics.get("config_fingerprint") != result["config_fingerprint"]
            or metrics.get("split_sha256") != result["split_sha256"]
        ):
            raise ValueError(f"Test evaluation metadata does not match the run: {metrics_path}")
        row = {
            "experiment_id": result["experiment_id"],
            "model": result["model"],
            "seed": result["seed"],
            "test_accuracy": metrics["accuracy"],
            "test_macro_f1": metrics["macro_f1"],
            "split_sha256": result["split_sha256"],
            "checkpoint_sha256": metrics["checkpoint_sha256"],
        }
        test_rows.append(row)
        protocol = result["config"].copy()
        for key in (
            "seed",
            "output_root",
            "data_root",
            "split_file",
            "device",
            "num_workers",
            "profile",
        ):
            protocol.pop(key)
        test_groups[(yaml.safe_dump(protocol, sort_keys=True), result["split_sha256"])].append(row)
    write_csv(root / "test_summary.csv", test_rows)
    test_repeated = []
    for group in test_groups.values():
        row = {
            "experiment_id": group[0]["experiment_id"],
            "model": group[0]["model"],
            "n": len(group),
            "seeds": ",".join(str(r["seed"]) for r in group),
            "split_sha256": group[0]["split_sha256"],
        }
        for metric in ("test_accuracy", "test_macro_f1"):
            values = [r[metric] for r in group]
            row[metric + "_mean"] = float(np.mean(values))
            row[metric + "_sample_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        test_repeated.append(row)
    write_csv(root / "test_seed_summary.csv", test_repeated)
    count = len({r["experiment_id"] for r in results if r["eligible_for_tuning_count"]})
    report = {
        "completed_runs": len(results),
        "completed_tuning_configurations": count,
        "planned_tuning_configurations": 12
        if Path(output_root).name == "phase3"
        or any(r["config"].get("plan") == "phase3" for r in results)
        else 10,
        "summary": str(root / "summary.csv"),
    }
    write_json(root / "progress.json", report)
    return report


def select_final(output_root="outputs", destination="configs/final", epochs=20, seeds=(42,)):
    if epochs < 1 or not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Final epochs must be positive and training seeds must be unique")
    candidates = [
        r
        for r in collect_results(output_root)
        if r["stage"] == "screening"
        and not r["synthetic"]
        and r["config"]["train_fraction"] == 1
        and r["config"]["pretrained"]
    ]
    if not candidates:
        raise ValueError("No completed full-data screening runs")
    planned = {f"B{i:02d}" for i in range(1, 4)} | {f"T{i:02d}" for i in range(1, 11)}
    missing = planned - {r["experiment_id"] for r in candidates}
    if missing:
        raise ValueError(f"Complete the 13-run screening plan first; missing: {sorted(missing)}")
    protocols = {
        (r["split_sha256"], r["config"]["epochs"], r["config"]["batch_size"], r["config"]["seed"])
        for r in candidates
    }
    if len(protocols) != 1:
        raise ValueError(
            "Screening runs use different splits, budgets or seeds; select a comparable set"
        )
    expected = {"vgg11", "resnet18", "vit_small"}
    if {r["model"] for r in candidates} != expected:
        raise ValueError("Complete screening for all three architectures first")
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Selection directory is nonempty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    selected = []
    for name in sorted(expected):
        best = max(
            (r for r in candidates if r["model"] == name),
            key=lambda r: (r["best_val"]["accuracy"], -r["best_val"]["loss"]),
        )
        for seed in seeds:
            config = replace(
                Config(**best["config"]),
                experiment_id=f"F_{name}",
                stage="final",
                epochs=epochs,
                seed=seed,
                baseline=best["experiment_id"],
                purpose="Full-budget training selected using validation only",
            )
            path = destination / f"F_{name}_seed{seed}.yaml"
            path.write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")
            selected.append(
                {
                    "model": name,
                    "source_experiment": best["experiment_id"],
                    "source_result": best["result_path"],
                    "seed": seed,
                    "config": str(path),
                }
            )
    write_json(
        destination / "selection.json",
        {
            "criterion": "highest validation accuracy, then lowest validation loss",
            "test_set_used": False,
            "selected": selected,
        },
    )
    return selected
