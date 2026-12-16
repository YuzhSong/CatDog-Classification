"""Illustrate common seed-42 mistakes without any new model inference."""

import argparse
from pathlib import Path

import matplotlib
from phase4_audit import table
from phase5_freeze import ROOT
from torchvision.datasets import CIFAR10

from catdog.io import write_csv

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main(data):
    test = CIFAR10(data, train=False, download=False)
    groups = ("V01", "O02", "T03")
    errors = {}
    for group in groups:
        rows = table(ROOT / "test" / group / "predictions.csv")
        errors[group] = {
            int(r["index"]): max(float(r["p_cat"]), float(r["p_dog"]))
            for r in rows
            if r["target"] != r["prediction"]
        }
    common = sorted(set.intersection(*(set(e) for e in errors.values())))
    examples = []
    for i in common:
        examples.append(
            dict(
                index=i,
                target={3: "cat", 5: "dog"}[test.targets[i]],
                **{g: errors[g][i] for g in groups},
            )
        )
    write_csv(ROOT / "common_errors.csv", examples)
    fig, axes = plt.subplots(2, 4, figsize=(11, 6))
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, examples[:8], strict=False):
        ax.imshow(test[row["index"]][0], interpolation="nearest")
        ax.set_title(
            f"#{row['index']}   true: {row['target']}\n"
            + " / ".join(f"{row[g]:.1%}" for g in groups),
            fontsize=10,
        )
    fig.suptitle("Common errors, seed 42   |   confidence in wrong class: V01 / O02 / T03")
    fig.tight_layout()
    fig.savefig(ROOT / "common_errors.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    main(parser.parse_args().data)
