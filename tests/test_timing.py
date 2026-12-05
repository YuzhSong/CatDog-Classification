import pytest

from catdog.io import write_csv, write_json
from catdog.timing import timing_report


def test_timing_scales_training_only_and_labels_estimate(tmp_path):
    directory = tmp_path / "Q02/seed42"
    write_json(
        directory / "result.json",
        {
            "status": "completed",
            "synthetic": False,
            "model": "resnet18",
            "config": {"train_fraction": 0.1},
            "epochs_completed": 2,
            "training_seconds": 50,
            "train_samples": 800,
            "val_samples": 2000,
            "peak_cuda_bytes": 2 * 1024**3,
        },
    )
    write_csv(
        directory / "history.csv",
        [
            {"train_seconds": 10, "val_seconds": 10},
            {"train_seconds": 10, "val_seconds": 10},
        ],
    )
    report = timing_report(tmp_path)
    row = report["models"][0]
    assert row["estimated_full_data_seconds_per_epoch"] == 115
    assert row["peak_cuda_gib"] == 2
    assert report["estimated_13_screening_hours"] == pytest.approx(115 * 10 * 5 / 3600)
    assert "Estimate only" in report["limitations"]
