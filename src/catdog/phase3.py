"""Phase-three protocol checks and validation-only comparison; no training."""

from __future__ import annotations

from pathlib import Path

from catdog.config import Config, load_config
from catdog.io import read_json, sha256, write_csv, write_json

ROOT = Path(__file__).resolve().parents[2]
BASELINES = ROOT / "docs/evidence/baseline_seed42"
METADATA = {
    "experiment_id",
    "baseline",
    "purpose",
    "plan",
    "owner_role",
    "hypothesis",
    "changed_factor",
    "output_root",
    "device",
}


def specification():
    specs = {}
    for prefix, model, baseline, owner, factors in (
        (
            "V",
            "vgg11",
            "B01",
            "组员A",
            ("learning_rate", "learning_rate", "augmentation", "weight_decay"),
        ),
        (
            "R",
            "resnet18",
            "B02",
            "组员B",
            ("learning_rate", "learning_rate", "weight_decay", "augmentation"),
        ),
        (
            "T",
            "vit_small",
            "B03",
            "项目负责人",
            ("learning_rate", "learning_rate", "weight_decay", "augmentation"),
        ),
    ):
        for index, factor in enumerate(factors, 1):
            specs[f"{prefix}{index:02}"] = (model, baseline, owner, factor)
    return specs


def validate_phase3(configs: list[Config], complete=True):
    specs = specification()
    ids = [c.experiment_id for c in configs]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate phase3 experiment IDs")
    if complete and set(ids) != set(specs):
        raise ValueError("Phase3 requires exactly V01-V04, R01-R04, T01-T04")
    deltas = []
    for config in configs:
        if config.experiment_id not in specs or config.plan != "phase3":
            raise ValueError("Unknown phase3 ID or mixed experiment plans")
        model, baseline, owner, factor = specs[config.experiment_id]
        if (config.model, config.baseline, config.owner_role, config.changed_factor) != (
            model,
            baseline,
            owner,
            factor,
        ):
            raise ValueError(f"Incorrect model/baseline/owner/factor: {config.experiment_id}")
        if not config.hypothesis.strip() or not config.purpose.strip():
            raise ValueError("Every phase3 run needs a hypothesis and purpose")
        if Path(config.output_root).as_posix() != "outputs/phase3":
            raise ValueError("Phase3 must use outputs/phase3 to isolate historical IDs")
        base = load_config(BASELINES / baseline / "config.yaml")
        changes = {
            k: {"from": base.to_dict()[k], "to": v}
            for k, v in config.to_dict().items()
            if k not in METADATA and v != base.to_dict()[k]
        }
        if set(changes) != {factor}:
            raise ValueError(f"{config.experiment_id}: change only {factor}; found {list(changes)}")
        if factor == "augmentation" and config.augmentation != "color_jitter":
            raise ValueError("Phase3 augmentation is restricted to conservative color_jitter")
        if Path(config.split_file).is_file():
            if (
                sha256(config.split_file)
                != read_json(BASELINES / baseline / "result.json")["split_sha256"]
            ):
                raise ValueError("Phase3 split file differs from the archived Baseline")
        deltas.append(
            {
                "id": config.experiment_id,
                "baseline": baseline,
                "owner_role": owner,
                "changes": changes,
                "hypothesis": config.hypothesis,
            }
        )
    return {"plan": "phase3", "tuning_count": len(configs), "deltas": deltas}


def comparison(output_root="outputs/phase3"):
    from catdog.experiments import collect_results, experiment_configs, summarize

    configs = experiment_configs(ROOT / "configs/phase3")
    validate_phase3(configs)
    expected = {c.experiment_id: c for c in configs}
    results = collect_results(output_root)
    by_id = {}
    for result in results:
        c = Config(**result["config"])
        validate_phase3([c], complete=False)
        base = read_json(BASELINES / c.baseline / "result.json")
        if (
            c.fingerprint != expected[c.experiment_id].fingerprint
            or result["config_fingerprint"] != c.fingerprint
            or result["split_sha256"] != base["split_sha256"]
            or result["epochs_completed"] != 10
            or result["train_samples"] != 8000
            or result["val_samples"] != 2000
        ):
            raise ValueError(f"Run does not match reviewed protocol: {c.experiment_id}")
        if c.experiment_id in by_id:
            raise ValueError("Duplicate completed experiment ID")
        by_id[c.experiment_id] = result
    rows, candidates = [], {}
    for c in configs:
        baseline = read_json(BASELINES / c.baseline / "result.json")
        candidates.setdefault(
            c.model, [(baseline["best_val"]["accuracy"], -baseline["best_val"]["loss"], c.baseline)]
        )
        row = {
            "plan": "phase3",
            "experiment_id": c.experiment_id,
            "model": c.model,
            "owner_role": c.owner_role,
            "baseline": c.baseline,
            "factor": c.changed_factor,
            "hypothesis": c.hypothesis,
            "status": "pending",
            "val_accuracy": "",
            "val_macro_f1": "",
            "val_loss": "",
            "best_epoch": "",
            "accuracy_delta_pp": "",
            "macro_f1_delta": "",
            "loss_delta": "",
        }
        if c.experiment_id in by_id:
            r = by_id[c.experiment_id]
            v, b = r["best_val"], baseline["best_val"]
            row.update(
                status="completed",
                val_accuracy=v["accuracy"],
                val_macro_f1=v["macro_f1"],
                val_loss=v["loss"],
                best_epoch=r["best_epoch"],
                accuracy_delta_pp=100 * (v["accuracy"] - b["accuracy"]),
                macro_f1_delta=v["macro_f1"] - b["macro_f1"],
                loss_delta=v["loss"] - b["loss"],
            )
            candidates[c.model].append((v["accuracy"], -v["loss"], c.experiment_id))
        rows.append(row)
    progress = summarize(output_root)
    progress["planned_tuning_configurations"] = 12
    write_json(Path(output_root) / "progress.json", progress)
    path = Path(output_root)
    write_csv(path / "baseline_comparison.csv", rows)
    selection = {
        "complete": len(by_id) == 12,
        "test_set_used": False,
        "provisional_validation_choices": {m: max(v)[2] for m, v in candidates.items()},
        "criterion": (
            "Validation accuracy, then lower validation loss; baseline retained on exact tie"
        ),
        "completed": len(by_id),
        "planned": 12,
    }
    # Ensure exact ties retain the baseline (first candidate).
    selection["provisional_validation_choices"] = {
        m: max(v, key=lambda x: x[:2])[2] for m, v in candidates.items()
    }
    write_json(path / "phase3_selection.json", selection)
    return selection
