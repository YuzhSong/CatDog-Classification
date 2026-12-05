from dataclasses import replace
from pathlib import Path

import pytest

from catdog.config import Config, load_config
from catdog.data import make_split, subset_indices, validate_split
from catdog.engine import schedule_factor
from catdog.experiments import check_plan
from catdog.metrics import classification_metrics


def official_targets():
    return [i for i in range(10) for _ in range(5000)], [i for i in range(10) for _ in range(1000)]


def test_official_partition_balance_seed_and_no_leakage():
    train, test = official_targets()
    split = make_split(train, test)
    assert [len(split[name]) for name in ("train", "val", "test")] == [8000, 2000, 2000]
    assert not set(split["train"]) & set(split["val"])
    assert split == make_split(train, test, 42)
    assert split["train"] != make_split(train, test, 123)["train"]
    damaged = split | {"val": split["train"][:2000]}
    with pytest.raises(ValueError):
        validate_split(damaged, train, test, 42)
    bad_mapping = split | {"label_map": {"3": 1, "5": 0}}
    with pytest.raises(ValueError, match="mapping"):
        validate_split(bad_mapping, train, test, 42)


def test_fraction_is_balanced_and_independent_of_training_seed():
    train, test = official_targets()
    split = make_split(train, test)
    subset = subset_indices(split["train"], train, 0.1, 42)
    assert len(subset) == 800
    assert sum(train[i] == 3 for i in subset) == 400
    assert set(subset) <= set(split["train"])
    assert subset == subset_indices(split["train"], train, 0.1, 42)


def test_plan_has_three_baselines_and_ten_single_factor_trials():
    plan = check_plan()
    assert plan["baseline_count"] == 3
    assert plan["tuning_count"] == 10
    assert all(len(row["changes"]) == 1 for row in plan["deltas"])
    assert sum("learning_rate" in row["changes"] for row in plan["deltas"]) == 6
    assert sum("weight_decay" in row["changes"] for row in plan["deltas"]) == 2
    assert sum("augmentation" in row["changes"] for row in plan["deltas"]) == 2


def test_config_rejects_unknown_keys_and_cycles(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("learning_rae: 0.1", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown"):
        load_config(path)
    path.write_text("extends: bad.yaml", encoding="utf-8")
    with pytest.raises(ValueError, match="Circular"):
        load_config(path)
    with pytest.raises(ValueError, match="Synthetic"):
        replace(Config(), synthetic=True).validate()
    assert len(list(Path("configs/experiments").glob("*.yaml"))) == 13


def test_metrics_match_known_confusion_matrix():
    metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert metrics["accuracy"] == 0.75
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert classification_metrics([0, 1], [0, 0])["per_class"][1]["f1"] == 0


def test_step_warmup_and_cosine_schedule():
    assert schedule_factor(0, 100, 0.1, "cosine") == 0.1
    assert schedule_factor(9, 100, 0.1, "cosine") == 1
    assert schedule_factor(10, 100, 0.1, "cosine") == 1
    assert schedule_factor(100, 100, 0.1, "cosine") == 0
    assert schedule_factor(99, 100, 0.1, "constant") == 1
