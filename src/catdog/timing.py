from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from catdog.experiments import collect_results
from catdog.io import write_json


def timing_report(output_root="outputs/quick"):
    reports = []
    for result in collect_results(output_root):
        if result["synthetic"]:
            continue
        history_path = Path(result["result_path"]).parent / "history.csv"
        with history_path.open(encoding="utf-8", newline="") as stream:
            history = list(csv.DictReader(stream))
        train = float(np.mean([float(row["train_seconds"]) for row in history]))
        val = float(np.mean([float(row["val_seconds"]) for row in history]))
        fraction = result["config"]["train_fraction"]
        per_epoch = result["training_seconds"] / result["epochs_completed"]
        overhead = max(0, per_epoch - train - val)
        full_estimate = train / fraction + val + overhead
        screening_runs = {"vgg11": 4, "resnet18": 5, "vit_small": 4}[result["model"]]
        reports.append(
            {
                "model": result["model"],
                "train_samples": result["train_samples"],
                "val_samples": result["val_samples"],
                "train_fraction": fraction,
                "measured_train_seconds_per_epoch": train,
                "measured_val_seconds_per_epoch": val,
                "measured_total_seconds_per_epoch": per_epoch,
                "estimated_full_data_seconds_per_epoch": full_estimate,
                "estimated_screening_seconds": full_estimate * 10 * screening_runs,
                "estimated_one_final_seed_seconds": full_estimate * 20,
                "peak_cuda_gib": result["peak_cuda_bytes"] / 1024**3,
            }
        )
    if not reports:
        raise ValueError("No completed real-data timing runs with train/validation timing fields")
    report = {
        "models": reports,
        "models_measured": len({row["model"] for row in reports}),
        "all_three_models_measured": {row["model"] for row in reports}
        == {"vgg11", "resnet18", "vit_small"},
        "estimated_13_screening_hours": sum(r["estimated_screening_seconds"] for r in reports)
        / 3600,
        "estimated_three_final_models_one_seed_hours": sum(
            r["estimated_one_final_seed_seconds"] for r in reports
        )
        / 3600,
        "method": (
            "Scale training time by 1/train_fraction; keep validation and measured IO overhead"
        ),
        "limitations": (
            "Estimate only; excludes setup, downloads, failures and extra optimization; "
            "short-run timing can drift"
        ),
    }
    write_json(Path(output_root) / "timing_report.json", report)
    return report
