from dataclasses import replace

import pytest
import torch
from torch import nn

import catdog.engine as engine
import catdog.evaluate as evaluation
from catdog.config import Config
from catdog.experiments import select_final, summarize
from catdog.io import read_json


def tiny_model(config, *, load_pretrained=None):
    model = nn.Sequential(
        nn.Conv2d(3, 4, 3),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(0.2),
        nn.Linear(4, 2),
    )
    return model, {
        "mean": [0.5] * 3,
        "std": [0.5] * 3,
        "resize_size": 224,
        "interpolation": "bilinear",
        "image_size": 224,
    }


def smoke_config(root):
    return Config(
        experiment_id="pipeline",
        synthetic=True,
        stage="smoke",
        pretrained=False,
        output_root=str(root),
        epochs=2,
        batch_size=2,
        num_workers=0,
        profile=False,
        optimizer="sgd",
        device="cpu",
        amp=False,
    )


def test_interrupted_run_resumes_exactly_at_epoch_boundary(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr(engine, "build_model", tiny_model)
    uninterrupted = smoke_config(tmp_path / "full")
    result = engine.train(uninterrupted)
    assert result["status"] == "completed" and not result["eligible_for_tuning_count"]
    checkpoint = read_json(tmp_path / "full/pipeline/seed42/result.json")
    assert checkpoint["epochs_completed"] == 2

    interrupted = replace(uninterrupted, output_root=str(tmp_path / "resumed"))
    original_save = engine.save_checkpoint

    def crash_after_epoch_one(path, state):
        original_save(path, state)
        if path.name == "last.pt" and len(state["history"]) == 1:
            raise RuntimeError("simulated process interruption")

    monkeypatch.setattr(engine, "save_checkpoint", crash_after_epoch_one)
    with pytest.raises(RuntimeError, match="simulated"):
        engine.train(interrupted)
    directory = tmp_path / "resumed/pipeline/seed42"
    assert read_json(directory / "failure.json")["resume_available"]
    monkeypatch.setattr(engine, "save_checkpoint", original_save)
    engine.train(interrupted, resume=True)
    assert not (directory / "failure.json").exists()
    full = torch.load(tmp_path / "full/pipeline/seed42/last.pt", weights_only=False)
    resumed = torch.load(directory / "last.pt", weights_only=False)
    for name, value in full["model"].items():
        assert torch.equal(value, resumed["model"][name]), name
    for actual, expected in zip(resumed["history"], full["history"], strict=True):
        assert {k: v for k, v in actual.items() if not k.endswith("seconds")} == {
            k: v for k, v in expected.items() if not k.endswith("seconds")
        }
    assert engine.train(interrupted)["best_val"] == result["best_val"]
    with pytest.raises(ValueError, match="different configuration"):
        engine.train(replace(interrupted, learning_rate=0.01))
    report = summarize(tmp_path / "resumed")
    assert report["completed_tuning_configurations"] == 0
    with pytest.raises(ValueError, match="No completed full-data"):
        select_final(tmp_path / "resumed", tmp_path / "selected")


def test_validation_evaluation_and_test_guard(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr(engine, "build_model", tiny_model)
    monkeypatch.setattr(evaluation, "build_model", tiny_model)
    config = smoke_config(tmp_path)
    engine.train(config)
    checkpoint = tmp_path / "pipeline/seed42/best.pt"
    metrics = evaluation.evaluate(checkpoint)
    assert metrics["sample_count"] == 4
    assert (checkpoint.parent / "eval_val/confusion_matrix.png").exists()
    with pytest.raises(FileExistsError, match="already exists"):
        evaluation.evaluate(checkpoint)
    with pytest.raises(ValueError, match="requires --final-test"):
        evaluation.evaluate(checkpoint, split="test")
    with pytest.raises(ValueError, match="Only a final-stage"):
        evaluation.evaluate(checkpoint, split="test", final_test=True)


def test_test_set_rejects_incomplete_final_training(tmp_path, monkeypatch):
    model, _ = tiny_model(Config())
    config = Config(stage="final", epochs=20)
    monkeypatch.setattr(
        evaluation,
        "load_trained",
        lambda *args: (model, config, {"config_fingerprint": "configuration"}),
    )
    with pytest.raises(ValueError, match="Complete the final training budget"):
        evaluation.evaluate(tmp_path / "best.pt", split="test", final_test=True)
