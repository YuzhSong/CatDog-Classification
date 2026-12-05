from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from catdog.config import MODELS, Config, load_config  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 cat/dog experiment toolkit")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="Download/verify CIFAR-10 and persist the fixed split"
    )
    prepare.add_argument("--config", default="configs/experiments/B01_vgg11.yaml")
    prepare.add_argument("--download", action="store_true")
    check = commands.add_parser(
        "check", help="Validate the three baselines and ten one-factor changes"
    )
    check.add_argument("--config-dir", default="configs/experiments")
    fit = commands.add_parser("train", help="Train one configuration; validation only")
    fit.add_argument("--config", required=True)
    fit.add_argument("--resume", action="store_true")
    fit.add_argument("--device")
    fit.add_argument("--workers", type=int)
    suite = commands.add_parser(
        "suite", help="Run sequentially, skip completed runs and record failures"
    )
    suite.add_argument("--config-dir", default="configs/experiments")
    suite.add_argument("--ids", nargs="+")
    suite.add_argument("--resume", action="store_true", help="Resume runs with an epoch checkpoint")
    suite.add_argument("--keep-going", action="store_true")
    suite.add_argument(
        "--retries", type=int, default=0, help="Bounded retries per failed experiment"
    )
    suite.add_argument("--device")
    suite.add_argument("--workers", type=int)
    suite.add_argument("--dry-run", action="store_true")
    smoke = commands.add_parser(
        "smoke", help="Offline synthetic pipeline check, excluded from experiments"
    )
    smoke.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    smoke.add_argument("--device", default="cpu")
    smoke.add_argument("--output-root", default="outputs/smoke")
    smoke.add_argument("--resume", action="store_true")
    summary = commands.add_parser(
        "summarize", help="Aggregate completed runs without using test scores"
    )
    summary.add_argument("--output-root", default="outputs")
    phase3 = commands.add_parser(
        "phase3-report", help="Compare phase3 validation runs to Baselines"
    )
    phase3.add_argument("--output-root", default="outputs/phase3")
    timing = commands.add_parser("timings", help="Estimate full-data workload from real short runs")
    timing.add_argument("--output-root", default="outputs/quick")
    select = commands.add_parser(
        "select", help="Write final-run configs selected on validation results"
    )
    select.add_argument("--output-root", default="outputs")
    select.add_argument("--destination", default="configs/final")
    select.add_argument("--epochs", type=int, default=20)
    select.add_argument("--seeds", type=int, nargs="+", default=[42])
    evaluate = commands.add_parser(
        "evaluate", help="Evaluate a checkpoint; test requires final-stage opt-in"
    )
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--split", choices=["val", "test"], default="val")
    evaluate.add_argument("--final-test", action="store_true")
    evaluate.add_argument("--device", default="auto")
    evaluate.add_argument("--data-root")
    evaluate.add_argument("--split-file")
    evaluate.add_argument("--workers", type=int, default=0)
    predict = commands.add_parser("predict", help="Predict cat/dog probabilities for one image")
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--image", required=True)
    predict.add_argument("--device", default="auto")
    args = parser.parse_args()
    try:
        result = execute(args)
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        parser.exit(2, f"Error: {error}\n")
    if result is not None:
        print(json.dumps(result, indent=2, ensure_ascii=False))


def execute(args):
    if args.command == "check":
        from catdog.experiments import check_plan

        return check_plan(args.config_dir)
    if args.command == "prepare":
        from catdog.data import prepare_data

        config = load_config(args.config)
        manifest = prepare_data(config, args.download)
        return {
            "split_file": config.split_file,
            "counts": {s: len(manifest[s]) for s in ("train", "val", "test")},
        }
    if args.command in ("train", "suite", "smoke"):
        from catdog.experiments import experiment_configs, summarize

        if args.command == "train":
            configs = [load_config(args.config)]
        elif args.command == "suite":
            configs = experiment_configs(args.config_dir)
            if any(c.plan == "phase3" for c in configs):
                from catdog.phase3 import validate_phase3

                validate_phase3(configs)
            if args.ids:
                missing = set(args.ids) - {config.experiment_id for config in configs}
                if missing:
                    raise ValueError(f"Unknown experiment IDs: {sorted(missing)}")
                configs = [config for config in configs if config.experiment_id in args.ids]
            if not configs:
                raise ValueError("No experiment configurations found")
            if args.dry_run:
                return [config.to_dict() for config in configs]
        else:
            configs = [
                Config(
                    experiment_id=f"smoke_{name}",
                    model=name,
                    epochs=1,
                    batch_size=2,
                    pretrained=False,
                    optimizer="sgd",
                    momentum=0,
                    num_workers=0,
                    stage="smoke",
                    synthetic=True,
                    profile=False,
                    output_root=args.output_root,
                )
                for name in args.models
            ]
        from catdog.engine import train
        from catdog.queue import run_with_retries

        failures = []
        for config in configs:
            if args.device:
                config = replace(config, device=args.device)
            if getattr(args, "workers", None) is not None:
                config = replace(config, num_workers=args.workers)
            if config.plan == "phase3":
                from catdog.phase3 import validate_phase3

                validate_phase3([config], complete=False)
                from pathlib import Path

                if not Path(config.split_file).is_file():
                    raise FileNotFoundError(
                        "Phase3 requires the existing fixed Baseline split file"
                    )
            try:
                run_with_retries(config, train, getattr(args, "retries", 0), args.resume)
                summarize(config.output_root)
            except Exception as error:
                if not getattr(args, "keep_going", False):
                    raise
                failures.append({"experiment_id": config.experiment_id, "error": str(error)})
                print(f"FAILED {config.experiment_id}: {error}", flush=True)
        if failures:
            raise RuntimeError(f"{len(failures)} experiment(s) failed; see per-run failure.json")
        return {"runs_requested": len(configs), "failed": failures}
    if args.command == "summarize":
        from catdog.experiments import summarize

        return summarize(args.output_root)
    if args.command == "phase3-report":
        from catdog.phase3 import comparison

        return comparison(args.output_root)
    if args.command == "timings":
        from catdog.timing import timing_report

        return timing_report(args.output_root)
    if args.command == "select":
        from catdog.experiments import select_final

        return select_final(args.output_root, args.destination, args.epochs, args.seeds)
    if args.command == "evaluate":
        from catdog.evaluate import evaluate

        return evaluate(
            args.checkpoint,
            args.split,
            args.final_test,
            args.device,
            args.data_root,
            args.split_file,
            args.workers,
        )
    if args.command == "predict":
        from catdog.evaluate import predict

        return predict(args.checkpoint, args.image, args.device)
