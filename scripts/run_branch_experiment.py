"""Prepare/execute the development-only branch-objective × learning-rate matrix."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from scripts.run_holdout import source_digest
from src.branch_training import RECIPES
from src.data.dataset import file_digest
from src.data.holdout import write_json

ROOT = Path(__file__).resolve().parents[1]


def validate_development(data):
    protocol = json.loads((data / "protocol.json").read_text())
    manifest = data / "development.jsonl"
    if protocol.get("schema_version") != 1:
        raise ValueError("Unsupported holdout protocol")
    if file_digest(manifest) != protocol["manifests"]["development.jsonl"]:
        raise ValueError("Frozen development manifest changed")
    records = [
        json.loads(line) for line in manifest.read_text().splitlines() if line.strip()
    ]
    for record in records:
        if (
            record["split"] not in ("train", "val_id")
            or str(record.get("generator_family", "")).lower()
            == str(protocol["heldout_family"]).lower()
            or str(record["source_domain"]).lower().startswith("coco")
        ):
            raise ValueError(
                "Only known-family development training/validation are allowed"
            )
    counts = Counter(record["split"] for record in records)
    if set(counts) != {"train", "val_id"}:
        raise ValueError("Both development splits are required")
    return dict(counts)


def plan_commands(
    data,
    output,
    seeds=(17, 29, 43),
    lrs=(0.001, 0.0003),
    recipes=RECIPES,
    warmup_epochs=20,
    joint_epochs=10,
    device="auto",
    workers=2,
):
    commands = []
    for seed in seeds:
        for lr in lrs:
            for recipe in recipes:
                name = f"seed-{seed}/lr-{lr:g}/{recipe}"
                commands.append(
                    {
                        "name": name,
                        "seed": seed,
                        "lr": lr,
                        "recipe": recipe,
                        "directory": str(output / name),
                        "argv": [
                            sys.executable,
                            "-m",
                            "scripts.train_branches",
                            f"data.manifest={data / 'development.jsonl'}",
                            f"branch.recipe={recipe}",
                            f"branch.warmup_epochs={warmup_epochs}",
                            f"branch.joint_epochs={joint_epochs}",
                            f"epochs={warmup_epochs + joint_epochs}",
                            f"seed={seed}",
                            f"optimizer.lr={lr}",
                            f"device={device}",
                            f"loader.workers={workers}",
                            f"hydra.run.dir={output / name}",
                        ],
                    }
                )
    return commands


def execute_command(command, output):
    stamp = output / "completed" / (command["name"].replace("/", "--") + ".json")
    if stamp.exists():
        saved = json.loads(stamp.read_text())
        if saved["argv"] != command["argv"]:
            raise ValueError("Completed command changed")
        for filename, digest in saved["artifacts"].items():
            if file_digest(filename) != digest:
                raise ValueError(f"Completed artifact changed: {filename}")
        print(f"Already completed: {command['name']}", flush=True)
        return
    log = output / "command-logs" / (command["name"].replace("/", "--") + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"Training {command['name']} — log: {log}", flush=True)
    with log.open("w") as stream:
        subprocess.run(
            command["argv"],
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    directory = Path(command["directory"])
    summary = json.loads((directory / "summary.json").read_text())
    if not summary["complete"]:
        raise ValueError("Training did not complete its fixed budget")
    names = [
        "best.pt",
        "last.pt",
        "config.yaml",
        "summary.json",
        "metrics.jsonl",
        "initialization.json",
        "final-probe.json",
        "warmup-probe.json",
    ]
    if command["recipe"] != "scratch":
        names.append("transition.json")
    write_json(
        stamp,
        {
            "argv": command["argv"],
            "artifacts": {
                str(directory / name): file_digest(directory / name) for name in names
            },
        },
    )


def build_report(commands, output):
    groups = defaultdict(list)
    paired_initializations = {}
    paired_global_warmups = {}
    fingerprints, sources = set(), set()
    runs = []
    for command in commands:
        directory = Path(command["directory"])
        summary = json.loads((directory / "summary.json").read_text())
        if not summary["complete"]:
            raise ValueError(f"Incomplete run: {directory}")
        fingerprints.add(summary["data_fingerprint"])
        sources.add(summary["source_sha256"])
        seed = summary["seed"]
        identity = summary["initialization"]["detector_sha256"]
        if paired_initializations.setdefault(seed, identity) != identity:
            raise ValueError("Initial weights differ within a paired seed")
        if summary["recipe"] != "scratch":
            transition = json.loads((directory / "transition.json").read_text())
            if (
                transition["heads_sha256"]
                != summary["initialization"]["downstream_heads_sha256"]
            ):
                raise ValueError("Warmup heads were not discarded")
            pair = (seed, summary["lr"])
            encoder = transition["global_encoder_sha256"]
            if paired_global_warmups.setdefault(pair, encoder) != encoder:
                raise ValueError(
                    "Global warmup differs between local-objective conditions"
                )
        history = [
            json.loads(line)
            for line in (directory / "metrics.jsonl").read_text().splitlines()
        ]
        selected = next(row for row in history if row["epoch"] == summary["best_epoch"])
        final_probe = json.loads((directory / "final-probe.json").read_text())
        row = {
            "seed": seed,
            "recipe": summary["recipe"],
            "lr": summary["lr"],
            "best_epoch": summary["best_epoch"] + 1,
            "fused_macro_auroc": summary["best_val_macro_auroc"],
            "local_auroc": selected["val/local/auroc"],
            "global_auroc": selected["val/global/auroc"],
            "local_zero_unit_fraction": selected[
                "val/local_projected/zero_unit_fraction"
            ],
            "final_local_encoder_probe_auroc": final_probe["branches"]["local"].get(
                "auroc"
            ),
            "scratch_first_10_macro_auroc": summary[
                "scratch_first_10_best_val_macro_auroc"
            ],
            "training_and_validation_seconds": sum(r["epoch_seconds"] for r in history),
        }
        groups[(row["recipe"], row["lr"])].append(row)
        runs.append(row)
    if len(fingerprints) != 1 or len(sources) != 1:
        raise ValueError("Runs do not share the same data and source snapshot")
    aggregates = []
    for (recipe, lr), rows in groups.items():
        group = {"recipe": recipe, "lr": lr, "seeds": [r["seed"] for r in rows]}
        for metric in (
            "fused_macro_auroc",
            "local_auroc",
            "global_auroc",
            "local_zero_unit_fraction",
            "final_local_encoder_probe_auroc",
        ):
            values = [r[metric] for r in rows if r[metric] is not None]
            group[metric] = (
                {
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "min": min(values),
                }
                if values
                else None
            )
        aggregates.append(group)
    report = {
        "scope": "Development-validation only; no new holdout claim",
        "runs": runs,
        "aggregates": aggregates,
    }
    write_json(output / "report.json", report)
    lines = [
        "# Branch pretraining and learning rate",
        "",
        "Development-validation results; selection uses the last ten joint-training epochs. No calibration or final-test scoring.",
        "",
        "| Recipe | LR | Fused macro AUROC, mean ± seed SD | Worst seed | Local AUROC, mean |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for group in aggregates:
        auc = group["fused_macro_auroc"]
        lines.append(
            f"| {group['recipe']} | {group['lr']:g} | {auc['mean']:.4f} ± {auc['sd']:.4f} | {auc['min']:.4f} | {group['local_auroc']['mean']:.4f} |"
        )
    (output / "report.md").write_text("\n".join(lines) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=ROOT / "data/holdout-midjourney-coco"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/branch-pretraining-lr"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--lrs", type=float, nargs="+", default=[0.001, 0.0003])
    parser.add_argument("--recipes", choices=RECIPES, nargs="+", default=list(RECIPES))
    parser.add_argument("--warmup-epochs", type=int, default=20)
    parser.add_argument("--joint-epochs", type=int, default=10)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--stage", choices=["train", "report", "all"], default="all")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Without this flag, only prepare the immutable plan",
    )
    args = parser.parse_args()
    if (
        min(args.warmup_epochs, args.joint_epochs) < 1
        or args.workers < 0
        or any(lr <= 0 for lr in args.lrs)
    ):
        parser.error("Invalid training budget, workers or learning rate")
    if any(
        len(set(values)) != len(values)
        for values in (args.seeds, args.lrs, args.recipes)
    ):
        parser.error("Duplicate seeds, rates or recipes")
    data, output = args.data.resolve(), args.output.resolve()
    counts = validate_development(data)
    commands = plan_commands(
        data,
        output,
        args.seeds,
        args.lrs,
        args.recipes,
        args.warmup_epochs,
        args.joint_epochs,
        args.device,
        args.workers,
    )
    plan = {
        "schema_version": 1,
        "source_sha256": source_digest(),
        "development_sha256": file_digest(data / "development.jsonl"),
        "protocol_sha256": file_digest(data / "protocol.json"),
        "counts": counts,
        "commands": commands,
        "warmup_epochs": args.warmup_epochs,
        "joint_epochs": args.joint_epochs,
        "scope": "Development only; no calibration/test commands",
    }
    path = output / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Experiment plan changed; choose a new output directory")
    write_json(path, plan)
    print(f"Prepared {len(commands)} runs: {path}", flush=True)
    print(f"Development images: {counts}; no holdout/calibration scoring", flush=True)
    if not args.execute:
        return
    if args.stage in ("train", "all"):
        for command in commands:
            execute_command(command, output)
    if args.stage in ("report", "all"):
        build_report(commands, output)


if __name__ == "__main__":
    main()
