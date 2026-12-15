from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from catdog.config import Config, load_config
from catdog.engine import epoch_pass, parameter_groups


def test_groups_cover_each_parameter_once_and_preserve_ratio():
    model = nn.Module()
    model.features = nn.Linear(3, 4)
    model.head = nn.Linear(4, 2)
    c = Config(model="vit_small", head_lr=0.0003)
    opt = torch.optim.AdamW(parameter_groups(model, c))
    body, head = opt.param_groups
    assert set(body["params"]) == set(model.features.parameters())
    assert set(head["params"]) == set(model.head.parameters())
    torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 0.2)
    assert head["lr"] == pytest.approx(3 * body["lr"])
    assert replace(c, head_lr=None).fingerprint != c.fingerprint


def test_validation_uses_plain_ce():
    x = torch.tensor([[4.0, -2.0], [-1.0, 1.0]])
    y = torch.tensor([0, 1])
    result = epoch_pass(
        nn.Identity(), [(x, y, torch.arange(2))], "cpu", False, label_smoothing=0.05
    )
    assert result["loss"] == pytest.approx(nn.CrossEntropyLoss()(x, y).item())
    assert Config(label_smoothing=0.05).fingerprint != Config().fingerprint


@pytest.mark.parametrize(
    "kwargs", [{"label_smoothing": 1}, {"head_lr": 0}, {"head_lr": float("nan")}]
)
def test_invalid_strategy(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs).validate()


def test_registered_runs_match_controls():
    plan = [load_config(p) for p in Path("configs/phase4").glob("*/*.yaml")]
    actual = {c.experiment_id: c for c in plan}
    expected = {}
    for seed in (123, 2026):
        for name in ("B01", "V01", "B02", "R02", "B03", "T03"):
            expected[f"A_{name}_{seed}"] = (name, {"seed": seed})
        expected[f"J_R04_{seed}"] = ("R04", {"seed": seed})
        expected[f"J_O02_{seed}"] = ("R02", {"seed": seed, "augmentation": "color_jitter"})
        expected[f"C2_V01_{seed}"] = ("V01", {"seed": seed, "label_smoothing": 0.05})
    for j, name in enumerate(("V01", "R02", "T03"), 1):
        expected[f"O0{j}"] = (name, {"augmentation": "color_jitter"})
    expected["C1_V01"] = ("V01", {"head_lr": 0.0003})
    expected["C2_V01"] = ("V01", {"label_smoothing": 0.05})
    for name in ("B02", "R02"):
        expected[f"D_{name}"] = (name, {"epochs": 20})
    assert len(plan) == len(actual) and actual.keys() == expected.keys()
    for name, (parent, changes) in expected.items():
        directory = "experiments" if parent.startswith("B") else "phase3"
        base = load_config(next(Path("configs", directory).glob(parent + "_*.yaml")))
        run = actual[name]
        assert run.plan == "phase4" and run.baseline == parent and run.stage == "improvement"
        assert run.output_root == "outputs/phase4" and run.device == "cuda"
        assert (
            run.fingerprint
            == replace(
                base,
                experiment_id=name,
                baseline=parent,
                stage="improvement",
                purpose=run.purpose,
                **changes,
            ).fingerprint
        )
        assert run.split_file == base.split_file and run.data_root == base.data_root
