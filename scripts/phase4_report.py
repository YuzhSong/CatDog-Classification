"""Build validation-only phase 4 tables and figures from the archived evidence."""

import csv
import statistics as stats
from pathlib import Path

from phase4_audit import ARCHIVE, PAIRS, audit, read, reference, require, source, table

from catdog.config import Config, load_config

OUT = ARCHIVE.parent
KEYS = ("accuracy", "macro_f1", "loss", "ece", "brier")


def save(name, rows):
    with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect():
    labels = reference()
    records = {}
    historical = {}
    for prefix, count in zip("BVRT", [3, 4, 4, 4], strict=True):
        for n in range(1, count + 1):
            i = f"{prefix}0{n}"
            folder = source(i)
            c = Config(**read(folder / "result.json")["config"])
            historical[i] = c
            records[i] = audit(folder, c, labels)
    for path in sorted(Path("configs/phase4").glob("*/*.yaml")):
        c = load_config(path)
        i = c.experiment_id
        require(
            i not in records
            and c.plan == "phase4"
            and c.stage == "improvement"
            and c.output_root == "outputs/phase4",
            i + " namespace",
        )
        ref = historical[c.baseline]
        changes = {
            key
            for key, val in c.to_dict().items()
            if val != getattr(ref, key)
            and key
            not in {
                "experiment_id",
                "purpose",
                "stage",
                "owner_role",
                "baseline",
                "hypothesis",
                "changed_factor",
                "plan",
                "output_root",
                "device",
            }
        }
        factors = set(c.changed_factor.split(","))
        if c.seed != ref.seed:
            factors.add("seed")
        require(changes == factors, i + " factors")
        records[i] = audit(ARCHIVE / i, c, labels)
    save("validation", list(records.values()))
    return records


def describe(name, group):
    row = {"id": name}
    for k in KEYS:
        values = [r[k] for r in group]
        row[k + "_mean"] = stats.mean(values)
        row[k + "_sd"] = stats.stdev(values)
    return row


def summaries(records):
    means = []
    deltas = []
    interactions = []
    for j, (base, cand, aug) in enumerate(PAIRS, 1):

        def runs(name):
            return [records[name], records[f"A_{name}_123"], records[f"A_{name}_2026"]]

        a, b = runs(base), runs(cand)
        for x, y in zip(a, b, strict=True):
            require(x["seed"] == y["seed"], "Unpaired seeds")
            deltas.append(
                dict(pair=cand + "-" + base, seed=x["seed"], **{k: y[k] - x[k] for k in KEYS})
            )
        for name, group in [(base, a), (cand, b), (cand + "-" + base, deltas[-3:])]:
            means.append(describe(name, group))
        cells = [[base, cand, aug, f"O0{j}"]]
        if base == "B02":
            for seed in (123, 2026):
                cells.append([f"A_B02_{seed}", f"A_R02_{seed}", f"J_R04_{seed}", f"J_O02_{seed}"])
        for ids in cells:
            require(len({records[i]["seed"] for i in ids}) == 1, "Unpaired factorial cells")
            for k in KEYS:
                x, y, z, w = [records[i][k] for i in ids]
                interactions.append(
                    dict(
                        model=records[base]["model"],
                        seed=records[ids[0]]["seed"],
                        metric=k,
                        baseline=x,
                        candidate=y,
                        jitter=z,
                        combined=w,
                        jitter_on_base=z - x,
                        jitter_on_candidate=w - y,
                        interaction=(w - y) - (z - x),
                    )
                )
    for base, cand, names, controls in [
        ("R02", "O02", ["O02", "J_O02_123", "J_O02_2026"], ["R02", "A_R02_123", "A_R02_2026"]),
        ("B02", "R04", ["R04", "J_R04_123", "J_R04_2026"], ["B02", "A_B02_123", "A_B02_2026"]),
        (
            "V01",
            "C2_V01",
            ["C2_V01", "C2_V01_123", "C2_V01_2026"],
            ["V01", "A_V01_123", "A_V01_2026"],
        ),
    ]:
        group = [records[name] for name in names]
        for x, y in zip(controls, group, strict=True):
            require(records[x]["seed"] == y["seed"], "Unpaired replication")
            deltas.append(
                dict(
                    pair=cand + "-" + base,
                    seed=y["seed"],
                    **{k: y[k] - records[x][k] for k in KEYS},
                )
            )
        for label, items in [(cand, group), (cand + "-" + base, deltas[-3:])]:
            means.append(describe(label, items))
    save("paired", deltas)
    save("stability", means)
    save("interactions", interactions)


def plot(records):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 5, figsize=(13, 0.31 * len(records) + 1.6), sharey=True)
    names = list(records)
    colors = {"vgg11": "#00796B", "resnet18": "#3366AA", "vit_small": "#AC4B19"}
    for ax, key in zip(axes, KEYS, strict=True):
        for n, i in enumerate(names):
            r = records[i]
            ax.scatter(r[key], n, color=colors[r["model"]], s=24)
        ax.set_title(key, fontsize=11)
        ax.grid(alpha=0.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(names)), names, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Validation at best accuracy  /  VGG11 (teal)    ResNet18 (blue)    ViT-S (orange)"
    )
    fig.tight_layout()
    fig.savefig(OUT / "validation.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    for ax, (base, cand, _) in zip(axes, PAIRS, strict=True):
        for seed in [42, 123, 2026]:
            ids = [base, cand] if seed == 42 else [f"A_{i}_{seed}" for i in [base, cand]]
            ax.plot(
                [base, cand],
                [records[i]["accuracy"] * 100 for i in ids],
                marker="o",
                label=str(seed),
            )
        ax.set_title(records[base]["model"])
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[-1].legend(title="Seed", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(OUT / "paired.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    history = table(ARCHIVE / "C1_V01/history.csv")
    for field, label in [("learning_rate", "Backbone"), ("head_lr", "Classifier")]:
        axes[0].plot(
            [int(x["epoch"]) for x in history],
            [float(x[field]) for x in history],
            marker=".",
            label=label,
        )
    axes[0].set_yscale("log")
    axes[0].set_title("VGG11 learning rate at epoch start")
    for name in ["B02", "R02", "D_B02", "D_R02"]:
        folder = ARCHIVE / name if name.startswith("D_") else source(name)
        history = table(folder / "history.csv")
        for ax, field in zip(axes[1:], ["val_accuracy", "val_loss"], strict=True):
            ax.plot(
                [int(x["epoch"]) for x in history],
                [float(x[field]) for x in history],
                label=name,
                marker=".",
            )
            ax.set_title("ResNet18 " + field)
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "schedules.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    items = collect()
    summaries(items)
    plot(items)
