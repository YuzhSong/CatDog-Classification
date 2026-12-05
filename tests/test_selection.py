from dataclasses import replace

import pytest

from catdog.config import load_config
from catdog.experiments import experiment_configs, select_final
from catdog.io import read_json, write_json


def completed_screening(root):
    configs = experiment_configs()
    for i, config in enumerate(configs):
        # Fake metrics exist only inside temporary unit-test fixtures.
        write_json(
            root / config.experiment_id / "seed42/result.json",
            {
                "status": "completed",
                "stage": "screening",
                "synthetic": False,
                "experiment_id": config.experiment_id,
                "model": config.model,
                "config": config.to_dict(),
                "split_sha256": "same-fixed-data-split",
                "best_val": {"accuracy": 0.5 + i / 100, "loss": 1 - i / 100},
                "test_accuracy": 1 - i / 100,
            },
        )
    return configs


def test_final_selection_uses_validation_not_test_and_keeps_split_seed(tmp_path):
    configs = completed_screening(tmp_path / "results")
    destination = tmp_path / "final"
    selected = select_final(tmp_path / "results", destination, epochs=20, seeds=(42, 123, 3407))
    assert len(selected) == 9
    manifest = read_json(destination / "selection.json")
    assert manifest["test_set_used"] is False
    for row in selected:
        config = load_config(row["config"])
        assert config.stage == "final" and config.epochs == 20
        assert config.split_seed == 42 and config.seed == row["seed"]
        expected = [c for c in configs if c.model == config.model][-1]
        assert row["source_experiment"] == expected.experiment_id
        assert config.learning_rate == expected.learning_rate
        assert config.augmentation == expected.augmentation
    with pytest.raises(FileExistsError):
        select_final(tmp_path / "results", destination)


def test_selection_rejects_incomplete_or_incomparable_runs(tmp_path):
    completed_screening(tmp_path)
    missing = tmp_path / "T01/seed42/result.json"
    saved = read_json(missing)
    missing.unlink()
    with pytest.raises(ValueError, match="13-run screening"):
        select_final(tmp_path, tmp_path / "selected")
    write_json(missing, saved)
    config = replace(load_config("configs/experiments/T01_vgg11_learning_rate.yaml"), epochs=11)
    write_json(missing, saved | {"config": config.to_dict()})
    with pytest.raises(ValueError, match="different splits, budgets or seeds"):
        select_final(tmp_path, tmp_path / "selected")
