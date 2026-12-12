"""Evaluate every validation-selected branch checkpoint on the fixed holdout.

All calibration passes and threshold freezing finish before any test inference.
Training checkpoints/reports remain untouched; the evaluation has its own plan.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import zipfile

from omegaconf import OmegaConf

from scripts.run_holdout import source_digest, validate_protocol
from src.data.dataset import file_digest, read_manifest
from src.data.holdout import write_json
from src.holdout_evaluation import build_report, read_predictions, select_threshold
from src.prediction import run_prediction
from src.runtime import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "lr-0.0003/scratch"


def selected_models(training):
    """Validate training completion and checkpoint selection before opening test scores."""
    plan = json.loads((training / "plan.json").read_text())
    models = []
    for command in plan["commands"]:
        folder = Path(command["directory"])
        stamp = training / "completed" / (command["name"].replace("/", "--") + ".json")
        completion = json.loads(stamp.read_text())
        if completion["argv"] != command["argv"]:
            raise ValueError("Training completion does not match its frozen plan")
        for path, digest in completion["artifacts"].items():
            if file_digest(path) != digest:
                raise ValueError(f"Training artifact changed: {path}")
        summary = json.loads((folder / "summary.json").read_text())
        checkpoint = folder / "best.pt"
        state = load_checkpoint(checkpoint)
        if (
            not summary["complete"]
            or state["task"] != "train"
            or state["epoch"] != summary["best_epoch"]
            or state["best_value"] != summary["best_val_macro_auroc"]
            or state["data_fingerprint"] != summary["data_fingerprint"]
            or state["source_sha256"] != summary["source_sha256"]
            or state["config"]["seed"] != command["seed"]
            or state["config"]["optimizer"]["lr"] != command["lr"]
            or state["config"]["branch"]["recipe"] != command["recipe"]
            or not plan["warmup_epochs"]
            <= state["epoch"]
            < plan["warmup_epochs"] + plan["joint_epochs"]
        ):
            raise ValueError("Checkpoint is not the preselected development model")
        # Reporting code may evolve; image loading, model and inference code must
        # agree byte-for-byte with the code snapshot used for fitting.
        with zipfile.ZipFile(folder / "source.zip") as archive:
            for name in archive.namelist():
                if name.startswith(
                    ("src/model/", "src/models/", "src/data/")
                ) or name in (
                    "src/prediction.py",
                    "src/evaluation.py",
                    "src/runtime.py",
                    "src/training.py",
                ):
                    if (ROOT / name).read_bytes() != archive.read(name):
                        raise ValueError(
                            f"Inference code differs from training: {name}"
                        )
        models.append(
            {
                "name": command["name"],
                "variant": f"lr-{command['lr']:g}/{command['recipe']}",
                "seed": command["seed"],
                "recipe": command["recipe"],
                "lr": command["lr"],
                "source_checkpoint": str(checkpoint.resolve()),
                "checkpoint_sha256": file_digest(checkpoint),
                "selected_epoch": state["epoch"] + 1,
                "selected_val_macro_auroc": state["best_value"],
                "training_source_sha256": state["source_sha256"],
                "data_fingerprint": state["data_fingerprint"],
            }
        )
    if len({m["name"] for m in models}) != len(models):
        raise ValueError("Duplicate models in the training plan")
    if len({m["data_fingerprint"] for m in models}) != 1:
        raise ValueError("Models were trained on different development inventories")
    return models


def freeze_checkpoints(models, output):
    for model in models:
        destination = output / model["name"] / "best.pt"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            temporary = destination.with_suffix(".partial")
            shutil.copyfile(model["source_checkpoint"], temporary)
            temporary.replace(destination)
        if file_digest(destination) != model["checkpoint_sha256"]:
            raise ValueError("Frozen evaluation checkpoint changed")


def verify_completion(stamp, model):
    saved = json.loads(stamp.read_text())
    if saved["checkpoint_sha256"] != model["checkpoint_sha256"]:
        raise ValueError("Evaluation completion belongs to a different checkpoint")
    for path, digest in saved["artifacts"].items():
        if file_digest(path) != digest:
            raise ValueError(f"Evaluation artifact changed: {path}")


def score_models(models, data, output, stage, device):
    for model in models:
        stamp = (
            output
            / "completed"
            / (model["name"].replace("/", "--") + f"--{stage}.json")
        )
        if stamp.exists():
            verify_completion(stamp, model)
            print(f"Already scored {stage}: {model['name']}", flush=True)
            continue
        folder = output / model["name"]
        config = OmegaConf.create(load_checkpoint(folder / "best.pt")["config"])
        config.checkpoint = str(folder / "best.pt")
        config.eval_manifest = str(data / f"{stage}.jsonl")
        config.eval_split = stage
        config.device = device
        config.tracking.experiment = "branch-pretraining-lr-holdout"
        print(f"Scoring {stage}: {model['name']}", flush=True)
        run_prediction(config, folder / stage)
        names = ("config.yaml", "predictions.jsonl", "metrics.json", "run.json")
        write_json(
            stamp,
            {
                "checkpoint_sha256": model["checkpoint_sha256"],
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "artifacts": {
                    str(folder / stage / name): file_digest(folder / stage / name)
                    for name in names
                },
            },
        )


def freeze_thresholds(models, data, output, protocol):
    manifest = read_manifest(data / "calibration.jsonl")
    digests = {}
    for model in models:
        folder = output / model["name"]
        stamp = (
            output
            / "completed"
            / (model["name"].replace("/", "--") + "--calibration.json")
        )
        verify_completion(stamp, model)
        predictions = folder / "calibration/predictions.jsonl"
        result = select_threshold(
            read_predictions(predictions, manifest), target_fpr=0.01
        )
        result.update(
            checkpoint_sha256=model["checkpoint_sha256"],
            calibration_manifest_sha256=protocol["manifests"]["calibration.jsonl"],
            predictions_sha256=file_digest(predictions),
        )
        path = folder / "threshold.json"
        if path.exists() and json.loads(path.read_text()) != result:
            raise ValueError("Frozen threshold changed")
        if not path.exists():
            write_json(path, result)
        digests[model["name"]] = file_digest(path)
    barrier = output / "thresholds-frozen.json"
    if barrier.exists():
        if json.loads(barrier.read_text())["threshold_sha256"] != digests:
            raise ValueError("Frozen threshold inventory changed")
    else:
        if list((output / "completed").glob("*--test.json")) or any(
            (output / m["name"] / "test").exists() for m in models
        ):
            raise ValueError("Test inference started before thresholds were frozen")
        write_json(
            barrier,
            {
                "frozen_at": datetime.now(timezone.utc).isoformat(),
                "threshold_sha256": digests,
            },
        )
    print(f"All {len(models)} thresholds frozen at calibration FPR <= 1%", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training", type=Path, default=ROOT / "outputs/branch-pretraining-lr"
    )
    parser.add_argument(
        "--data", type=Path, default=ROOT / "data/holdout-midjourney-coco"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/branch-pretraining-lr-holdout"
    )
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cuda")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("Bootstrap count must be nonnegative")
    training, data, output = (
        args.training.resolve(),
        args.data.resolve(),
        args.output.resolve(),
    )
    if output == training or output in training.parents:
        parser.error("Use a separate evaluation output directory")
    protocol = validate_protocol(data)
    models = selected_models(training)
    variants = list(dict.fromkeys(m["variant"] for m in models))
    seeds = sorted({m["seed"] for m in models})
    if {(m["variant"], m["seed"]) for m in models} != {
        (v, s) for v in variants for s in seeds
    }:
        raise ValueError("Evaluation requires a complete recipe/LR × seed matrix")
    if BASELINE not in variants:
        raise ValueError("The development-selected comparison baseline is missing")
    plan = {
        "schema_version": 1,
        "models": models,
        "baseline_variant": BASELINE,
        "training_plan_sha256": file_digest(training / "plan.json"),
        "protocol_sha256": file_digest(data / "protocol.json"),
        "manifests": protocol["manifests"],
        "evaluation_source_sha256": source_digest(),
        "target_calibration_fpr": 0.01,
        "bootstrap": args.bootstrap,
        "device": args.device,
        "note": "Previously opened Midjourney/COCO benchmark; follow-up comparison, not a new untouched holdout. No model fitting or test-based checkpoint selection.",
    }
    path = output / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Evaluation plan changed; use a new output directory")
    write_json(path, plan)
    print(
        f"Prepared holdout evaluation for {len(models)} checkpoints: {path}", flush=True
    )
    if not args.execute:
        return
    freeze_checkpoints(models, output)
    score_models(models, data, output, "calibration", args.device)
    freeze_thresholds(models, data, output, protocol)
    score_models(models, data, output, "test", args.device)
    report = build_report(
        output, data, variants, seeds, args.bootstrap, baseline_variant=BASELINE
    )
    report["evaluation_plan_sha256"] = file_digest(path)
    report["baseline_variant"] = BASELINE
    report["limitations"].append(plan["note"])
    write_json(output / "report.json", report)
    with (output / "report.md").open("a") as stream:
        stream.write(
            f"\n- Paired bootstrap reference: `{BASELINE}`, specified from development results before this evaluation.\n- {plan['note']}\n"
        )
    for model in models:
        if file_digest(model["source_checkpoint"]) != model["checkpoint_sha256"]:
            raise ValueError("Original training checkpoint changed during evaluation")
    write_json(
        output / "finished.json",
        {
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "models": len(models),
            "calibration_passes": len(models),
            "test_passes": len(models),
            "training_checkpoints_unchanged": True,
            "report_sha256": file_digest(output / "report.json"),
        },
    )
    print(f"Completed holdout evaluation: {output / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
