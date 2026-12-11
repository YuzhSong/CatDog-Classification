import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "analysis" / "vit_small" / "figures" / "calibration.png"
RUNS = {
    "B03": ROOT / "docs" / "evidence" / "baseline_seed42" / "B03" / "best_val_predictions.csv",
    **{
        x: ROOT / "docs" / "analysis" / "vit_small" / "evidence" / x / "best_val_predictions.csv"
        for x in ("T01", "T02", "T03", "T04")
    },
}


def main():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot([0, 1], [0, 1], "--", color="black", label="perfect calibration")
    for offset, (name, path) in enumerate(RUNS.items()):
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        values = []
        for i in range(10):
            chosen = [
                (
                    max(float(r["p_cat"]), float(r["p_dog"])),
                    int(r["target"]) == int(r["prediction"]),
                )
                for r in rows
                if i / 10 <= max(float(r["p_cat"]), float(r["p_dog"])) < (i + 1) / 10
                or (i == 9 and max(float(r["p_cat"]), float(r["p_dog"])) == 1)
            ]
            if chosen:
                values.append(
                    (
                        sum(x[0] for x in chosen) / len(chosen),
                        sum(x[1] for x in chosen) / len(chosen),
                        len(chosen),
                    )
                )
        axes[0].plot([x[0] for x in values], [x[1] for x in values], marker="o", label=name)
        axes[1].bar(
            [i + offset * 0.15 for i in range(len(values))],
            [x[2] for x in values],
            width=0.15,
            label=name,
        )
    axes[0].set(
        xlabel="Mean confidence",
        ylabel="Empirical accuracy",
        xlim=(0, 1),
        ylim=(0, 1),
        title="Reliability diagram",
    )
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].set(
        xlabel="Non-empty confidence bins (low to high)",
        ylabel="Sample count",
        title="Confidence-bin coverage",
    )
    axes[1].legend()
    fig.suptitle("ViT-Small validation calibration | seed 42")
    fig.tight_layout()
    fig.savefig(OUT, dpi=180)


if __name__ == "__main__":
    main()
