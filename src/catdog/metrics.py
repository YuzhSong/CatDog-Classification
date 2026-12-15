from __future__ import annotations

import numpy as np


def classification_metrics(targets, predictions) -> dict:
    targets, predictions = np.asarray(targets), np.asarray(predictions)
    matrix = np.zeros((2, 2), dtype=int)
    for target, predicted in zip(targets, predictions, strict=True):
        matrix[int(target), int(predicted)] += 1
    per_class = []
    for label, name in enumerate(("cat", "dog")):
        tp = int(matrix[label, label])
        precision = tp / max(1, int(matrix[:, label].sum()))
        recall = tp / max(1, int(matrix[label].sum()))
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append(
            {
                "class": name,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": int(matrix[label].sum()),
            }
        )
    return {
        "accuracy": float(np.trace(matrix) / matrix.sum()) if matrix.sum() else 0.0,
        "macro_f1": float(np.mean([row["f1"] for row in per_class])),
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
        "sample_count": int(matrix.sum()),
    }


def training_plot(history: list[dict], path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    epochs = [row["epoch"] for row in history]
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="validation")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[1].plot(epochs, [row["val_accuracy"] for row in history], label="accuracy")
    axes[1].plot(epochs, [row["val_macro_f1"] for row in history], label="macro F1")
    axes[1].set(xlabel="Epoch", ylabel="Validation score", ylim=(0, 1))
    axes[2].plot(epochs, [row["learning_rate"] for row in history], label="learning rate")
    if "head_lr" in history[0]:
        axes[2].plot(epochs, [row["head_lr"] for row in history], label="head")
    axes[2].set(xlabel="Epoch", ylabel="Learning rate at epoch start")
    for axis in axes:
        axis.legend()
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
