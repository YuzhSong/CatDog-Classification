from argparse import Namespace
from dataclasses import replace

import pytest

from catdog.cli import execute
from catdog.config import Config
from catdog.experiments import check_plan, experiment_configs
from catdog.io import read_json, write_json
from catdog.phase3 import BASELINES, comparison, validate_phase3


def test_phase3_plan_values_and_roles():
    configs = experiment_configs("configs/phase3")
    assert check_plan("configs/phase3")["tuning_count"] == 12
    by_id = {c.experiment_id: c for c in configs}
    for prefix in "VRT":
        assert by_id[prefix + "01"].learning_rate == 3e-5
        assert by_id[prefix + "02"].learning_rate == 3e-4
    assert by_id["V04"].weight_decay == by_id["T03"].weight_decay == 0.05
    assert by_id["R03"].weight_decay == 0
    for identity in ("V03", "R04", "T04"):
        assert by_id[identity].augmentation == "color_jitter"
    assert all(by_id[f"T{i:02}"].owner_role == "组员C" for i in range(1, 5))


def test_yaml_scientific_string_has_actionable_error():
    with pytest.raises(ValueError, match="must be numeric"):
        Config(learning_rate="3e-5").validate()


@pytest.mark.parametrize(
    "override",
    [
        {"seed": 123},
        {"split_seed": 123},
        {"split_file": "other.json"},
        {"epochs": 20},
        {"pretrained": False},
        {"stage": "final"},
        {"train_fraction": 0.1},
        {"batch_size": 16},
        {"weight_decay": 0.05},
        {"baseline": "B03"},
        {"owner_role": "组员B"},
        {"hypothesis": ""},
        {"output_root": "outputs"},
        {"model": "vit_small"},
    ],
)
def test_reject_protocol_drift(override):
    c = next(c for c in experiment_configs("configs/phase3") if c.experiment_id == "V01")
    with pytest.raises(ValueError):
        validate_phase3([replace(c, **override)], complete=False)


def test_duplicate_missing_and_fingerprints():
    configs = experiment_configs("configs/phase3")
    with pytest.raises(ValueError, match="Duplicate"):
        validate_phase3(configs + [configs[0]])
    with pytest.raises(ValueError, match="exactly"):
        validate_phase3(configs[:-1])
    for identity in ("B01", "B02", "B03"):
        r = read_json(BASELINES / identity / "result.json")
        assert Config(**r["config"]).fingerprint == r["config_fingerprint"]


def test_model_batch_dry_run_does_not_train(monkeypatch):
    import catdog.engine

    def forbidden(*args, **kwargs):
        raise AssertionError("Dry run must not train")

    monkeypatch.setattr(catdog.engine, "train", forbidden)
    for prefix in "VRT":
        result = execute(
            Namespace(
                command="suite",
                config_dir="configs/phase3",
                ids=[f"{prefix}{i:02}" for i in range(1, 5)],
                dry_run=True,
            )
        )
        assert len(result) == 4 and all(r["plan"] == "phase3" for r in result)


def test_comparison_pending_deltas_and_baseline_retention(tmp_path):
    report = comparison(tmp_path)
    assert report["completed"] == 0 and not report["complete"]
    assert read_json(tmp_path / "progress.json")["planned_tuning_configurations"] == 12
    assert set(report["provisional_validation_choices"].values()) == {"B01", "B02", "B03"}
    config = next(c for c in experiment_configs("configs/phase3") if c.experiment_id == "V01")
    r = read_json(BASELINES / "B01/result.json")
    r.update(
        experiment_id="V01",
        config=config.to_dict(),
        config_fingerprint=config.fingerprint,
        eligible_for_tuning_count=True,
    )
    r["best_val"]["accuracy"] += 0.01  # Temporary fixture, never a reported real experiment.
    write_json(tmp_path / "V01/seed42/result.json", r)
    report = comparison(tmp_path)
    assert report["completed"] == 1
    assert report["provisional_validation_choices"]["vgg11"] == "V01"
    assert read_json(tmp_path / "progress.json")["planned_tuning_configurations"] == 12
    r["split_sha256"] = "wrong-split"
    write_json(tmp_path / "V01/seed42/result.json", r)
    with pytest.raises(ValueError, match="reviewed protocol"):
        comparison(tmp_path)
