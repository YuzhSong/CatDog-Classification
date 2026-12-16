from __future__ import annotations

import math
import platform
import random
import time
import traceback
from dataclasses import replace
from importlib.metadata import distributions
from pathlib import Path

import numpy as np
import timm
import torch
import torchvision
import yaml
from torch import nn

from catdog.config import Config
from catdog.data import get_dataset, loader, prepare_data, split_fingerprint
from catdog.io import git_state, read_json, save_checkpoint, write_csv, write_json
from catdog.metrics import classification_metrics, training_plot
from catdog.models import build_model, build_transforms, profile_model


def resolve_device(requested: str) -> str:
    device = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
    if device == "auto":
        device = "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this PyTorch environment")
    return str(torch.device(device))


def seed_everything(seed: int, deterministic: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # VGG adaptive pooling has no deterministic CUDA backward in pinned PyTorch.
    # Use deterministic kernels where available, while reporting unsupported ones.
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def environment(config: Config):
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "timm": timm.__version__,
        "numpy": np.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": config.device,
        "gpu": torch.cuda.get_device_name(config.device)
        if config.device.startswith("cuda")
        else None,
        "git": git_state(),
        "deterministic_algorithms": config.deterministic,
        "deterministic_warn_only": True,
        "packages": {d.metadata["Name"]: d.version for d in distributions()},
    }


def schedule_factor(step: int, total_steps: int, warmup_ratio: float, scheduler: str):
    warmup = int(total_steps * warmup_ratio)
    if step < warmup:
        return (step + 1) / max(1, warmup)
    if scheduler == "constant":
        return 1.0
    progress = (step - warmup) / max(1, total_steps - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def parameter_groups(model, config):
    if config.head_lr is None:
        return model.parameters()
    name = {"vgg11": "classifier.6", "resnet18": "fc", "vit_small": "head"}[config.model]
    head = list(model.get_submodule(name).parameters())
    ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in ids]
    if not head or not backbone:
        raise ValueError("Empty parameter group")
    return [
        {"params": backbone, "name": "backbone", "lr": config.learning_rate},
        {"params": head, "name": name, "lr": config.head_lr},
    ]


def epoch_pass(
    model,
    batches,
    device: str,
    amp: bool,
    optimizer=None,
    scaler=None,
    scheduler=None,
    label_smoothing=0.0,
) -> dict:
    train = optimizer is not None
    model.train(train)
    loss_sum, count = 0.0, 0
    targets, predictions, rows = [], [], []
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing if train else 0.0)
    start = time.perf_counter()
    with torch.set_grad_enabled(train):
        for images, labels, indices in batches:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=torch.device(device).type, enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss; inspect learning rate and AMP stability")
            if train:
                old_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                # An overflow skips the optimizer update; keep the schedule aligned.
                if scaler.get_scale() >= old_scale:
                    scheduler.step()
            loss_sum += loss.item() * len(labels)
            count += len(labels)
            predicted = logits.detach().argmax(1).cpu().tolist()
            true = labels.cpu().tolist()
            targets.extend(true)
            predictions.extend(predicted)
            if not train:
                probabilities = logits.detach().float().softmax(1).cpu().tolist()
                rows.extend(
                    {
                        "index": int(i),
                        "target": int(t),
                        "prediction": int(p),
                        "p_cat": probs[0],
                        "p_dog": probs[1],
                    }
                    for i, t, p, probs in zip(indices, true, predicted, probabilities, strict=True)
                )
    if not count:
        raise ValueError("Empty data loader")
    return classification_metrics(targets, predictions) | {
        "loss": loss_sum / count,
        "seconds": time.perf_counter() - start,
        "predictions": rows,
    }


def capture_rng(generator):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "loader": generator.get_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    generator.set_state(state["loader"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def train(config: Config, resume: bool = False) -> dict:
    config = replace(config, device=resolve_device(config.device)).validate()
    from catdog.queue import gpu_lock

    with gpu_lock(config.device):
        return _guarded_train(config, resume)


def _guarded_train(config: Config, resume: bool = False) -> dict:
    run_dir = Path(config.output_root) / config.experiment_id / f"seed{config.seed}"
    if (run_dir / "result.json").exists():
        result = read_json(run_dir / "result.json")
        if result["config_fingerprint"] != config.fingerprint:
            raise ValueError(f"Completed run has a different configuration: {run_dir}")
        if not config.synthetic:
            prepare_data(config)
        if result["split_sha256"] != split_fingerprint(config):
            raise ValueError("Completed run has a different data split")
        print(f"Skipping completed run: {run_dir}", flush=True)
        return result
    if run_dir.exists() and any(run_dir.iterdir()) and not resume:
        raise FileExistsError(f"Run already exists; use --resume or a new experiment_id: {run_dir}")
    if resume and not (run_dir / "last.pt").exists():
        failure = run_dir / "failure.json"
        if (
            failure.exists()
            and Config(**read_json(failure)["config"]).fingerprint == config.fingerprint
        ):
            # A failed attempt before the first complete epoch can safely restart.
            resume = False
        elif run_dir.exists() and any(run_dir.iterdir()):
            raise FileNotFoundError(f"No matching failed run or checkpoint to resume: {run_dir}")
        else:
            resume = False
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        return _train(config, run_dir, resume)
    except BaseException as error:
        failure = {
            "error": str(error),
            "type": type(error).__name__,
            "traceback": traceback.format_exc(),
            "config": config.to_dict(),
            "resume_available": (run_dir / "last.pt").exists(),
        }
        write_json(run_dir / "failure.json", failure)
        write_json(run_dir / "failures" / f"{time.time_ns()}.json", failure)
        raise


def _train(config: Config, run_dir: Path, resume: bool) -> dict:
    if config.device.startswith("cuda"):
        import os

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_everything(config.seed, config.deterministic)
    if not config.synthetic:
        prepare_data(config)
    split_hash = split_fingerprint(config)
    checkpoint = (
        torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False) if resume else None
    )
    if checkpoint and (
        checkpoint["config_fingerprint"] != config.fingerprint
        or checkpoint["split_sha256"] != split_hash
    ):
        raise ValueError("Cannot resume with a changed configuration or data split")
    model, meta = build_model(config, load_pretrained=False if resume else None)
    if checkpoint:
        meta = checkpoint["model_meta"]
        model.load_state_dict(checkpoint["model"])
        complexity = read_json(run_dir / "model.json")["complexity"]
    else:
        complexity = profile_model(model, config.profile)
    write_json(run_dir / "model.json", {"preprocessing": meta, "complexity": complexity})
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    write_json(run_dir / "environment.json", environment(config))
    if not config.synthetic:
        write_json(run_dir / "split.json", read_json(config.split_file))
    model = model.to(config.device)
    train_data = get_dataset(config, "train", build_transforms(config, meta, True))
    val_data = get_dataset(config, "val", build_transforms(config, meta, False))
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = loader(train_data, config, True, generator)
    val_loader = loader(val_data, config, False)
    parameters = parameter_groups(model, config)
    optimizer = (
        torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
        if config.optimizer == "adamw"
        else torch.optim.SGD(
            parameters,
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    )
    total_steps = config.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: schedule_factor(step, total_steps, config.warmup_ratio, config.scheduler),
    )
    amp = config.amp and config.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history, best_key, best_epoch, best_metrics, prior_seconds = (
        [],
        (-1.0, -float("inf")),
        0,
        {},
        0.0,
    )
    prior_peak = 0
    if checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        history = checkpoint["history"]
        best_key, best_epoch = tuple(checkpoint["best_key"]), checkpoint["best_epoch"]
        best_metrics, prior_seconds = checkpoint["best_metrics"], checkpoint["elapsed_seconds"]
        prior_peak = checkpoint["peak_cuda_bytes"]
        restore_rng(checkpoint["rng"], generator)
    if config.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(config.device)
    started = time.perf_counter()
    for epoch in range(len(history) + 1, config.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        extra = {"head_lr": optimizer.param_groups[1]["lr"]} if config.head_lr else {}
        train_metrics = epoch_pass(
            model,
            train_loader,
            config.device,
            amp,
            optimizer,
            scaler,
            scheduler,
            label_smoothing=config.label_smoothing,
        )
        val_metrics = epoch_pass(model, val_loader, config.device, amp)
        history.append(
            {
                "epoch": epoch,
                "learning_rate": lr,
                **extra,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "seconds": train_metrics["seconds"] + val_metrics["seconds"],
                "train_seconds": train_metrics["seconds"],
                "val_seconds": val_metrics["seconds"],
            }
        )
        key = (val_metrics["accuracy"], -val_metrics["loss"])
        common = {
            "model": model.state_dict(),
            "model_meta": meta,
            "config": config.to_dict(),
            "config_fingerprint": config.fingerprint,
            "split_sha256": split_hash,
            "class_names": ["cat", "dog"],
        }
        if key > best_key:
            best_key, best_epoch = key, epoch
            best_metrics = {
                k: v for k, v in val_metrics.items() if k not in ("predictions", "seconds")
            }
            save_checkpoint(run_dir / "best.pt", common | {"epoch": epoch, "metrics": best_metrics})
            write_csv(run_dir / "best_val_predictions.csv", val_metrics["predictions"])
        elapsed = prior_seconds + time.perf_counter() - started
        peak = max(
            prior_peak,
            torch.cuda.max_memory_allocated(config.device)
            if config.device.startswith("cuda")
            else 0,
        )
        save_checkpoint(
            run_dir / "last.pt",
            common
            | {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "rng": capture_rng(generator),
                "history": history,
                "best_key": best_key,
                "best_epoch": best_epoch,
                "best_metrics": best_metrics,
                "elapsed_seconds": elapsed,
                "peak_cuda_bytes": peak,
            },
        )
        write_csv(run_dir / "history.csv", history)
        print(
            f"{config.experiment_id} epoch {epoch}/{config.epochs}: "
            f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f}",
            flush=True,
        )
    # Reconstruct CSV/plot after resuming a crash just after the final checkpoint.
    write_csv(run_dir / "history.csv", history)
    training_plot(history, run_dir / "curves.png")
    elapsed = prior_seconds + time.perf_counter() - started
    peak = max(
        prior_peak,
        torch.cuda.max_memory_allocated(config.device) if config.device.startswith("cuda") else 0,
    )
    result = {
        "status": "completed",
        "experiment_id": config.experiment_id,
        "model": config.model,
        "seed": config.seed,
        "stage": config.stage,
        "synthetic": config.synthetic,
        "eligible_for_tuning_count": bool(
            config.stage == "screening"
            and not config.synthetic
            and config.train_fraction == 1
            and config.pretrained
            and (config.experiment_id.startswith("T") or config.plan == "phase3")
        ),
        "config": config.to_dict(),
        "config_fingerprint": config.fingerprint,
        "split_sha256": split_hash,
        "best_epoch": best_epoch,
        "best_val": best_metrics,
        "epochs_completed": len(history),
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "training_seconds": elapsed,
        "peak_cuda_bytes": peak,
        "complexity": complexity,
        "checkpoint": str(run_dir / "best.pt"),
    }
    write_json(run_dir / "result.json", result)
    failure = run_dir / "failure.json"
    if failure.exists():
        failure.unlink()
    return result
