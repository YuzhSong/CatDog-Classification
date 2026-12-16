"""Verify archived test predictions and export predeclared comparisons without inference."""

import math
import statistics as st

from phase4_audit import BASE, read, require, scores, sha, table
from phase5_freeze import GROUPS, ROOT, SEEDS, freeze
from phase5_test import LOCK, verify_manifest

from catdog.io import write_csv
from catdog.metrics import classification_metrics

KEYS = ["accuracy", "precision", "recall", "macro_f1", "loss", "ece", "brier", "wrong95"]


def collect():
    data = read(ROOT / "MODEL_MANIFEST.json")
    verify_manifest(data)
    require(data == freeze(), "Manifest mismatch")
    expected = set(read(BASE / "B01/split.json")["test"])
    labels = None
    records = []
    for entry in data["entries"]:
        folder = ROOT / "test" / entry["id"]
        m = read(folder / "metrics.json")
        csv = folder / "predictions.csv"
        require(
            m["id"] == entry["id"]
            and m["lock"] == LOCK
            and m["split"] == "test"
            and m["sha256"] == entry["sha256"]
            and sha(csv) == m["predictions_sha256"],
            "Identity mismatch",
        )
        rows = table(csv)
        if labels is None:
            labels = {int(r["index"]): int(r["target"]) for r in rows}
            require(
                set(labels) == expected and sum(labels.values()) == 1000, "Wrong test partition"
            )
        values, cm = scores(rows, labels)
        recomputed = classification_metrics(
            [int(r["target"]) for r in rows], [int(r["prediction"]) for r in rows]
        )
        require(
            cm == m["confusion_matrix"]
            and recomputed["per_class"] == m["per_class"]
            and abs(m["loss"] - values["probability_ce"]) < 1e-5
            and all(math.isclose(m[k], values[k], abs_tol=1e-9) for k in ["accuracy", "macro_f1"]),
            "Score mismatch",
        )
        for key in ("precision", "recall"):
            values[key] = st.mean(x[key] for x in m["per_class"])
        records.append(
            dict(
                group=entry["group"],
                seed=entry["seed"],
                id=entry["id"],
                epoch=entry["epoch"],
                val_accuracy=entry["validation"]["accuracy"],
                loss=m["loss"],
                **values,
                cat_cat=cm[0][0],
                cat_dog=cm[0][1],
                dog_cat=cm[1][0],
                dog_dog=cm[1][1],
            )
        )
    return records, data["pairs"]


def summary(name, rows):
    require([r["seed"] for r in rows] == SEEDS, "Missing or reordered seeds")
    out = {"group": name}
    for key in KEYS:
        vals = [r[key] for r in rows]
        out[key + "_mean"] = st.mean(vals)
        out[key + "_sd"] = st.stdev(vals)
    return out


def report():
    records, pairs = collect()
    groups = {g: [r for r in records if r["group"] == g] for g in GROUPS}
    stats = [summary(g, rows) for g, rows in groups.items()]
    deltas = []
    for a, b in pairs:
        for x, y in zip(groups[a], groups[b], strict=True):
            require(x["seed"] == y["seed"], "Seed mismatch")
            deltas.append(dict(group=a + "-" + b, seed=x["seed"], **{k: x[k] - y[k] for k in KEYS}))
        stats.append(summary(a + "-" + b, deltas[-3:]))
    write_csv(ROOT / "FINAL_COMPARISON.csv", records)
    write_csv(ROOT / "SEED_STABILITY.csv", stats)
    write_csv(ROOT / "PAIRED.csv", deltas)
    plot(groups)


def plot(groups):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, key in zip(axes, ["accuracy", "loss", "wrong95"], strict=True):
        for j, seed in enumerate(SEEDS):
            ax.scatter([rows[j][key] for rows in groups.values()], list(groups), label=str(seed))
        ax.set_title(
            {
                "accuracy": "Test accuracy",
                "loss": "Hard-label CE",
                "wrong95": "Errors at confidence >= 95%",
            }[key]
        )
        ax.grid(alpha=0.2)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(ROOT / "test_scores.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(3, 7, figsize=(15, 7))
    for col, (g, rows) in enumerate(groups.items()):
        for j, row in enumerate(rows):
            ax = axes[j, col]
            cm = [[row["cat_cat"], row["cat_dog"]], [row["dog_cat"], row["dog_dog"]]]
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=1000)
            for a in range(2):
                for b in range(2):
                    ax.text(
                        b,
                        a,
                        str(cm[a][b]),
                        color="white" if a == b else "black",
                        ha="center",
                        va="center",
                    )
            ax.set(
                xticks=[0, 1], yticks=[0, 1], xticklabels=["cat", "dog"], yticklabels=["cat", "dog"]
            )
            if not j:
                ax.set_title(g)
            if not col:
                ax.set_ylabel(str(row["seed"]))
    fig.suptitle("Test confusion matrices   /   actual rows, predicted columns")
    fig.tight_layout()
    fig.savefig(ROOT / "confusion.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    report()
