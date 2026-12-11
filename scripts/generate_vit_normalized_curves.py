"""Create comparable ViT training curves from saved history CSV files."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_ROOT = ROOT / "docs" / "analysis" / "vit_small"
HISTORIES = {
    "B03": ROOT / "docs" / "evidence" / "baseline_seed42" / "B03" / "history.csv",
    "T01": ANALYSIS_ROOT / "evidence" / "T01" / "history.csv",
    "T02": ANALYSIS_ROOT / "evidence" / "T02" / "history.csv",
    "T03": ANALYSIS_ROOT / "evidence" / "T03" / "history.csv",
    "T04": ANALYSIS_ROOT / "evidence" / "T04" / "history.csv",
}
NORMALIZED_DIR = ANALYSIS_ROOT / "figures" / "normalized_curves"
COMPARISON_PATH = ANALYSIS_ROOT / "figures" / "comparison.png"
VALIDATION_COMPARISON_PATH = ANALYSIS_ROOT / "figures" / "comparison_validation_metrics_lr.png"


def load_history(path: Path) -> list[dict[str, float]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(handle)]


def axis_limits(histories: dict[str, list[dict[str, float]]]) -> dict[str, tuple[float, float]]:
    loss_values = [
        row[key]
        for history in histories.values()
        for row in history
        for key in ("train_loss", "val_loss")
    ]
    score_values = [
        row[key]
        for history in histories.values()
        for row in history
        for key in ("val_accuracy", "val_macro_f1")
    ]
    learning_rates = [row["learning_rate"] for history in histories.values() for row in history]
    return {
        "loss": (0.0, max(loss_values) * 1.08),
        "score": (min(score_values) - 0.01, 1.0),
        "learning_rate": (0.0, max(learning_rates) * 1.08),
    }


def configure_axes(axes, limits: dict[str, tuple[float, float]]) -> None:
    axes[0].set(xlabel="Epoch", ylabel="Loss", xlim=(1, 10), ylim=limits["loss"])
    axes[1].set(
        xlabel="Epoch",
        ylabel="Score",
        xlim=(1, 10),
        ylim=limits["score"],
    )
    axes[2].set(
        xlabel="Epoch",
        ylabel="Learning rate",
        xlim=(1, 10),
        ylim=limits["learning_rate"],
    )
    axes[2].ticklabel_format(axis="y", style="sci", scilimits=(-4, -4))
    for axis in axes:
        axis.set_xticks(range(1, 11))
        axis.grid(alpha=0.25)


def make_normalized_curve(
    experiment_id: str,
    history: list[dict[str, float]],
    limits: dict[str, tuple[float, float]],
) -> None:
    epochs = [int(row["epoch"]) for row in history]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", label="train loss")
    axes[0].plot(epochs, [row["val_loss"] for row in history], marker="o", label="validation loss")
    axes[1].plot(
        epochs, [row["val_accuracy"] for row in history], marker="o", label="validation accuracy"
    )
    axes[1].plot(epochs, [row["val_macro_f1"] for row in history], marker="o", label="macro F1")
    axes[2].plot(
        epochs, [row["learning_rate"] for row in history], marker="o", label="learning rate"
    )
    configure_axes(axes, limits)
    for axis in axes:
        axis.legend()
    figure.suptitle(f"{experiment_id}: normalized axis ranges")
    figure.tight_layout()
    figure.savefig(NORMALIZED_DIR / f"{experiment_id}_normalized.png", dpi=180)
    plt.close(figure)


def make_validation_lr_comparison(
    histories: dict[str, list[dict[str, float]]],
    limits: dict[str, tuple[float, float]],
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for experiment_id, history in histories.items():
        epochs = [int(row["epoch"]) for row in history]
        axes[0].plot(epochs, [row["val_loss"] for row in history], marker="o", label=experiment_id)
        axes[1].plot(
            epochs, [row["val_accuracy"] for row in history], marker="o", label=experiment_id
        )
        axes[2].plot(
            epochs, [row["learning_rate"] for row in history], marker="o", label=experiment_id
        )
    configure_axes(axes, limits)
    axes[0].set_title("Validation loss")
    axes[1].set_title("Validation accuracy")
    axes[2].set_title("Learning rate")
    for axis in axes:
        axis.legend(ncol=1)
    figure.suptitle("ViT-Small: B03 and T01-T04 validation metrics and learning rate")
    figure.tight_layout()
    figure.savefig(VALIDATION_COMPARISON_PATH, dpi=180)
    plt.close(figure)


def make_comparison(histories: dict[str, list[dict[str, float]]]) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    panels = (
        ("val_accuracy", "Validation accuracy", "Accuracy (%)", 100),
        ("val_loss", "Validation loss", "Cross entropy", 1),
        ("train_loss", "Training loss", "Cross entropy", 1),
        ("train_accuracy", "Training accuracy", "Accuracy (%)", 100),
    )
    for axis, (field, title, ylabel, multiplier) in zip(axes.flat, panels, strict=False):
        for experiment_id, history in histories.items():
            epochs = [int(row["epoch"]) for row in history]
            values = [row[field] * multiplier for row in history]
            axis.plot(epochs, values, label=experiment_id)
        axis.set(title=title, xlabel="Epoch", ylabel=ylabel, xlim=(1, 10))
        axis.set_xticks(range(1, 11))
        axis.grid(alpha=0.25)
        axis.legend()
    figure.suptitle("ViT-Small single-factor experiments | seed 42 | 10 epochs")
    figure.tight_layout()
    figure.savefig(COMPARISON_PATH, dpi=180)
    plt.close(figure)


def main() -> None:
    NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)
    histories = {experiment_id: load_history(path) for experiment_id, path in HISTORIES.items()}
    limits = axis_limits(histories)
    for experiment_id, history in histories.items():
        make_normalized_curve(experiment_id, history, limits)
    make_validation_lr_comparison(histories, limits)
    make_comparison(histories)
    print("Shared ranges:")
    for label, (lower, upper) in limits.items():
        print(f"{label}: {lower:.8f} to {upper:.8f}")


if __name__ == "__main__":
    main()
