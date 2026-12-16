from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import torch
from PIL import Image

from catdog.config import Config
from catdog.data import CLASS_NAMES, get_dataset, loader, prepare_data, split_fingerprint
from catdog.engine import epoch_pass, resolve_device
from catdog.io import read_json, sha256, write_csv, write_json
from catdog.models import build_model, build_transforms


def load_trained(checkpoint_path: str | Path, device="auto", data_root=None, split_file=None):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = Config(**checkpoint["config"]).validate()
    config = replace(config, device=resolve_device(device))
    if data_root:
        config.data_root = str(data_root)
    if split_file:
        config.split_file = str(split_file)
    model, _ = build_model(config, load_pretrained=False)
    model.load_state_dict(checkpoint["model"])
    return model.to(config.device).eval(), config, checkpoint


def benchmark_latency(model, sample, device: str, repeats=10):
    def synchronize():
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)

    with torch.inference_mode():
        for _ in range(3):
            model(sample)
        synchronize()
        started = time.perf_counter()
        for _ in range(repeats):
            model(sample)
        synchronize()
    return (time.perf_counter() - started) * 1000 / repeats


def evaluate(
    checkpoint_path: str | Path,
    split="val",
    final_test=False,
    device="auto",
    data_root=None,
    split_file=None,
    num_workers=0,
):
    if split == "test" and not final_test:
        raise ValueError("Final testing requires --final-test after configuration selection")
    model, config, checkpoint = load_trained(checkpoint_path, device, data_root, split_file)
    config.num_workers = num_workers
    if split == "test" and (
        config.stage != "final" or config.train_fraction != 1 or config.synthetic
    ):
        raise ValueError("Only a final-stage model trained on the full training set can use test")
    if split == "test":
        result_path = Path(checkpoint_path).parent / "result.json"
        if not result_path.exists():
            raise ValueError("Complete the final training budget before testing")
        result = read_json(result_path)
        if (
            result.get("status") != "completed"
            or result.get("epochs_completed") != config.epochs
            or result.get("config_fingerprint") != checkpoint["config_fingerprint"]
            or Path(checkpoint_path).name != "best.pt"
        ):
            raise ValueError("Final testing requires the completed run's best checkpoint")
    if not config.synthetic:
        prepare_data(config)
    if checkpoint["split_sha256"] != split_fingerprint(config):
        raise ValueError("Evaluation split differs from the split saved with the model")
    target = Path(checkpoint_path).resolve().parent / f"eval_{split}"
    if (target / "metrics.json").exists():
        raise FileExistsError(f"Evaluation already exists: {target}")
    transform = build_transforms(config, checkpoint["model_meta"], False)
    dataset = get_dataset(config, split, transform)
    metrics = epoch_pass(
        model,
        loader(dataset, config, False),
        config.device,
        config.amp and config.device.startswith("cuda"),
    )
    prediction_rows = metrics.pop("predictions")
    example = dataset[0][0].unsqueeze(0).to(config.device)
    metrics |= {
        "split": split,
        "experiment_id": config.experiment_id,
        "model": config.model,
        "seed": config.seed,
        "config_fingerprint": checkpoint["config_fingerprint"],
        "checkpoint_sha256": sha256(checkpoint_path),
        "split_sha256": checkpoint["split_sha256"],
        "device": config.device,
        "forward_ms_batch1_fp32": benchmark_latency(model, example, config.device),
        "latency_protocol": (
            "3 warmups + 10 forwards, batch=1, fp32, excludes loading/preprocessing"
        ),
        "synthetic": config.synthetic,
    }
    target.mkdir(parents=True, exist_ok=True)
    write_csv(target / "predictions.csv", prediction_rows)
    errors = [row for row in prediction_rows if row["target"] != row["prediction"]]
    if errors:
        write_csv(target / "errors.csv", errors)
    plot_evaluation(metrics, errors, dataset, target)
    write_json(target / "metrics.json", metrics)
    return metrics


def plot_evaluation(metrics: dict, errors: list[dict], dataset, target: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = metrics["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i][j]), ha="center", va="center")
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted",
        ylabel="True",
        title=f"{metrics['split']} confusion matrix",
    )
    fig.tight_layout()
    fig.savefig(target / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    if errors and hasattr(dataset, "image"):
        # Keep original 32 x 32 pixels visible; do not invent image details.
        chosen = sorted(errors, key=lambda row: max(row["p_cat"], row["p_dog"]), reverse=True)[:16]
        fig, axes = plt.subplots(4, 4, figsize=(10, 10), squeeze=False)
        for axis in axes.flat:
            axis.axis("off")
        for axis, row in zip(axes.flat, chosen, strict=False):
            axis.imshow(dataset.image(row["index"]), interpolation="nearest")
            axis.set_title(
                f"#{row['index']} {CLASS_NAMES[row['target']]} -> {CLASS_NAMES[row['prediction']]}",
                fontsize=9,
            )
        fig.tight_layout()
        fig.savefig(target / "error_gallery.png", dpi=150)
        plt.close(fig)


def predict(checkpoint_path, image_path, device="auto"):
    model, config, checkpoint = load_trained(checkpoint_path, device)
    transform = build_transforms(config, checkpoint["model_meta"], False)
    with Image.open(image_path) as image:
        sample = transform(image.convert("RGB")).unsqueeze(0).to(config.device)
    with torch.inference_mode():
        probabilities = model(sample).float().softmax(1)[0].cpu().tolist()
    category = CLASS_NAMES[max(range(2), key=probabilities.__getitem__)]
    return {
        "prediction": category,
        "predicted_class": category,
        "cat_probability": probabilities[0],
        "dog_probability": probabilities[1],
        "probabilities": dict(zip(CLASS_NAMES, probabilities, strict=True)),
        "checkpoint": str(checkpoint_path),
        "synthetic_training": config.synthetic,
    }
