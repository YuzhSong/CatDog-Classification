"""Compute paired accuracy uncertainty versus the B03 validation predictions."""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "docs" / "analysis" / "vit_small"
BASELINE = ROOT / "docs" / "evidence" / "baseline_seed42" / "B03" / "best_val_predictions.csv"
CANDIDATES = {
    "T01": ANALYSIS / "evidence" / "T01" / "best_val_predictions.csv",
    "T02": ANALYSIS / "evidence" / "T02" / "best_val_predictions.csv",
    "T03": ANALYSIS / "evidence" / "T03" / "best_val_predictions.csv",
    "T04": ANALYSIS / "evidence" / "T04" / "best_val_predictions.csv",
}
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 42


def load_correctness(path: Path) -> dict[int, int]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {
            int(row["index"]): int(int(row["target"]) == int(row["prediction"]))
            for row in csv.DictReader(handle)
        }


def exact_mcnemar_p_value(new_errors: int, repaired_errors: int) -> float:
    discordant = new_errors + repaired_errors
    if not discordant:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(new_errors, repaired_errors) + 1))
    return min(1.0, 2.0 * tail / (2**discordant))


def bootstrap_interval(differences: list[int]) -> tuple[float, float]:
    generator = random.Random(BOOTSTRAP_SEED)
    size = len(differences)
    samples = [
        sum(differences[generator.randrange(size)] for _ in range(size)) / size
        for _ in range(BOOTSTRAP_REPLICATES)
    ]
    samples.sort()
    return samples[int(0.025 * BOOTSTRAP_REPLICATES)], samples[int(0.975 * BOOTSTRAP_REPLICATES)]


def main() -> None:
    baseline = load_correctness(BASELINE)
    rows = []
    for experiment_id, path in CANDIDATES.items():
        candidate = load_correctness(path)
        indexes = sorted(baseline)
        differences = [candidate[index] - baseline[index] for index in indexes]
        repaired = sum(difference == 1 for difference in differences)
        new_errors = sum(difference == -1 for difference in differences)
        delta_accuracy = sum(differences) / len(differences)
        ci_lower, ci_upper = bootstrap_interval(differences)
        rows.append(
            {
                "experiment_id": experiment_id,
                "paired_sample_count": len(differences),
                "repaired_baseline_errors": repaired,
                "new_errors": new_errors,
                "net_correct_change": repaired - new_errors,
                "accuracy_delta_pp": delta_accuracy * 100,
                "bootstrap_95ci_lower_pp": ci_lower * 100,
                "bootstrap_95ci_upper_pp": ci_upper * 100,
                "mcnemar_exact_two_sided_p": exact_mcnemar_p_value(new_errors, repaired),
            }
        )

    output = ANALYSIS / "tables" / "paired_uncertainty.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        fields = list(rows[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
