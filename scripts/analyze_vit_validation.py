"""Compute supplemental ViT validation analyses from saved predictions and histories."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "docs" / "analysis" / "vit_small"
TABLES = ANALYSIS / "tables"
RUNS = {
    "B03": ROOT / "docs" / "evidence" / "baseline_seed42" / "B03",
    "T01": ANALYSIS / "evidence" / "T01",
    "T02": ANALYSIS / "evidence" / "T02",
    "T03": ANALYSIS / "evidence" / "T03",
    "T04": ANALYSIS / "evidence" / "T04",
}


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def probability_metrics(rows: list[dict[str, str]]) -> dict[str, float]:
    confidences = []
    correctness = []
    brier_terms = []
    errors = []
    correct = []
    for row in rows:
        target = int(row["target"])
        prediction = int(row["prediction"])
        p_cat = float(row["p_cat"])
        p_dog = float(row["p_dog"])
        confidence = max(p_cat, p_dog)
        is_correct = target == prediction
        confidences.append(confidence)
        correctness.append(float(is_correct))
        brier_terms.append((p_dog - target) ** 2)
        (correct if is_correct else errors).append(confidence)

    ece = 0.0
    for bin_index in range(10):
        lower = bin_index / 10
        upper = (bin_index + 1) / 10
        selected = [
            index
            for index, confidence in enumerate(confidences)
            if lower <= confidence < upper or (bin_index == 9 and confidence == 1.0)
        ]
        if selected:
            average_confidence = sum(confidences[index] for index in selected) / len(selected)
            average_accuracy = sum(correctness[index] for index in selected) / len(selected)
            ece += len(selected) / len(rows) * abs(average_accuracy - average_confidence)

    return {
        "ece10": ece,
        "brier_binary": sum(brier_terms) / len(brier_terms),
        "mean_error_confidence": sum(errors) / len(errors),
        "mean_correct_confidence": sum(correct) / len(correct),
    }


def class_metrics(rows: list[dict[str, str]], label: int) -> dict[str, float]:
    tp = sum(int(row["target"]) == label and int(row["prediction"]) == label for row in rows)
    fp = sum(int(row["target"]) != label and int(row["prediction"]) == label for row in rows)
    fn = sum(int(row["target"]) == label and int(row["prediction"]) != label for row in rows)
    support = tp + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / support if support else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": support}


def curve_metrics(history: list[dict[str, str]]) -> dict[str, float | int]:
    parsed = [{key: float(value) for key, value in row.items()} for row in history]
    low_loss = min(parsed, key=lambda row: row["val_loss"])
    final = parsed[-1]
    late = [row["val_accuracy"] for row in parsed[-3:]]
    return {
        "lowest_val_loss_epoch": int(low_loss["epoch"]),
        "lowest_val_loss": low_loss["val_loss"],
        "final_train_accuracy": final["train_accuracy"],
        "final_val_accuracy": final["val_accuracy"],
        "final_gap_pp": (final["train_accuracy"] - final["val_accuracy"]) * 100,
        "late_val_accuracy_range_pp": (max(late) - min(late)) * 100,
    }


def main() -> None:
    predictions = {
        run_id: load_csv(path / "best_val_predictions.csv") for run_id, path in RUNS.items()
    }
    histories = {run_id: load_csv(path / "history.csv") for run_id, path in RUNS.items()}
    results = {
        run_id: json.loads((path / "result.json").read_text(encoding="utf-8"))
        for run_id, path in RUNS.items()
    }

    calibration_rows = []
    class_rows = []
    curve_rows = []
    for run_id, rows in predictions.items():
        metrics = probability_metrics(rows)
        calibration_rows.append({"experiment_id": run_id, **metrics})
        for label, name in ((0, "cat"), (1, "dog")):
            class_rows.append(
                {"experiment_id": run_id, "class": name, **class_metrics(rows, label)}
            )
        best = results[run_id]["best_val"]
        curve_rows.append(
            {
                "experiment_id": run_id,
                "best_epoch": results[run_id]["best_epoch"],
                "best_val_accuracy": best["accuracy"],
                "best_val_loss": best["loss"],
                **curve_metrics(histories[run_id]),
            }
        )

    write_csv(
        TABLES / "calibration_comparison.csv",
        calibration_rows,
        [
            "experiment_id",
            "ece10",
            "brier_binary",
            "mean_error_confidence",
            "mean_correct_confidence",
        ],
    )
    write_csv(
        TABLES / "per_class_comparison.csv",
        class_rows,
        ["experiment_id", "class", "precision", "recall", "f1", "support"],
    )
    write_csv(
        TABLES / "curve_analysis.csv",
        curve_rows,
        [
            "experiment_id",
            "best_epoch",
            "best_val_accuracy",
            "best_val_loss",
            "lowest_val_loss_epoch",
            "lowest_val_loss",
            "final_train_accuracy",
            "final_val_accuracy",
            "final_gap_pp",
            "late_val_accuracy_range_pp",
        ],
    )

    baseline = {int(row["index"]): row for row in predictions["B03"]}
    error_rows = []
    for run_id in ("T01", "T02", "T03", "T04"):
        candidate = {int(row["index"]): row for row in predictions[run_id]}
        for index, base_row in baseline.items():
            run_row = candidate[index]
            base_correct = int(base_row["target"]) == int(base_row["prediction"])
            run_correct = int(run_row["target"]) == int(run_row["prediction"])
            if base_correct and not run_correct:
                status = "new_error"
            elif not base_correct and run_correct:
                status = "repaired"
            elif not base_correct and not run_correct:
                status = "persistent_error"
            else:
                continue
            error_rows.append(
                {
                    "experiment_id": run_id,
                    "index": index,
                    "target": "cat" if int(run_row["target"]) == 0 else "dog",
                    "baseline_prediction": "cat" if int(base_row["prediction"]) == 0 else "dog",
                    "prediction": "cat" if int(run_row["prediction"]) == 0 else "dog",
                    "status": status,
                    "baseline_confidence": max(float(base_row["p_cat"]), float(base_row["p_dog"])),
                    "candidate_confidence": max(float(run_row["p_cat"]), float(run_row["p_dog"])),
                }
            )
    write_csv(
        TABLES / "error_case_candidates.csv",
        sorted(
            error_rows,
            key=lambda row: (row["experiment_id"], row["status"], -row["candidate_confidence"]),
        ),
        [
            "experiment_id",
            "index",
            "target",
            "baseline_prediction",
            "prediction",
            "status",
            "baseline_confidence",
            "candidate_confidence",
        ],
    )

    common_errors = []
    for index, base_row in baseline.items():
        all_rows = [base_row] + [
            next(row for row in predictions[run_id] if int(row["index"]) == index)
            for run_id in ("T01", "T02", "T03", "T04")
        ]
        if all(int(row["target"]) != int(row["prediction"]) for row in all_rows):
            common_errors.append(index)

    summary = {
        "calibration_metric_definition": {
            "ece10": "Expected calibration error with 10 equal-width confidence bins.",
            "brier_binary": "Mean squared error between p_dog and the binary dog target.",
        },
        "persistent_errors_all_five_runs": common_errors,
        "persistent_error_count_all_five_runs": len(common_errors),
    }
    (TABLES / "supplemental_analysis.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
