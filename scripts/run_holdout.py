"""Plan or execute the fixed four-model, three-seed holdout experiment."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

from src.data.dataset import file_digest, read_manifest
from src.data.holdout import write_json
from src.holdout_evaluation import build_report, read_predictions, select_threshold

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "baseline": ("baseline", "none"),
    "dual": ("dual_resolution", "none"),
    "reconstruction": ("dual_resolution", "reconstruction"),
    "flow": ("dual_resolution", "flow"),
}


def source_digest():
    digest = hashlib.sha256()
    paths = [
        p
        for folder in ("src", "scripts", "configs")
        for p in (ROOT / folder).rglob("*")
        if p.suffix in (".py", ".yaml")
    ]
    paths += [ROOT / "requirements.txt"]
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def validate_protocol(data):
    protocol = json.loads((data / "protocol.json").read_text())
    if protocol.get("schema_version") != 1:
        raise ValueError("Unsupported holdout protocol")
    for filename, digest in protocol["manifests"].items():
        if file_digest(data / filename) != digest:
            raise ValueError(f"Frozen manifest changed: {filename}")
    records = read_manifest(data / "assignments.jsonl")
    for r in records:
        if r["split"] in ("train", "val_id", "calibration"):
            if r.get("generator_family") == protocol["heldout_family"] or r[
                "source_domain"
            ].startswith("coco"):
                raise ValueError("Held-out source leaked into development/calibration")
        if r["split"] == "calibration" and r["label"]:
            raise ValueError("Calibration must contain real images only")
    return protocol


def plan_commands(data, output, seeds, epochs=10, device="auto", workers=2):
    common = [
        "experiment=holdout",
        "data=holdout_midjourney",
        f"data.manifest={data / 'development.jsonl'}",
        f"epochs={epochs}",
        f"device={device}",
        f"loader.workers={workers}",
    ]
    commands = []
    for seed in seeds:
        base = output / f"seed-{seed}"
        for objective in ("reconstruction", "flow"):
            commands.append(
                dict(
                    stage="train",
                    name=f"seed-{seed}/reference-{objective}",
                    argv=[
                        sys.executable,
                        "-m",
                        "scripts.pretrain",
                        *common,
                        f"seed={seed}",
                        f"spectral={objective}",
                        f"hydra.run.dir={base / ('reference-' + objective)}",
                    ],
                )
            )
        for variant, (model, objective) in VARIANTS.items():
            folder = base / variant
            argv = [
                sys.executable,
                "-m",
                "scripts.train",
                *common,
                f"seed={seed}",
                f"model={model}",
                f"spectral={objective}",
                f"hydra.run.dir={folder}",
            ]
            if objective != "none":
                argv.append(
                    f"pretrained_reference={base / ('reference-' + objective) / 'best.pt'}"
                )
            commands.append(
                dict(stage="train", name=f"seed-{seed}/{variant}", argv=argv)
            )
            for stage, filename, split in (
                ("calibrate", "calibration", "calibration"),
                ("test", "test", "test"),
            ):
                commands.append(
                    dict(
                        stage=stage,
                        name=f"seed-{seed}/{variant}/{stage}",
                        argv=[
                            sys.executable,
                            "-m",
                            "scripts.eval",
                            "experiment=holdout",
                            f"checkpoint={folder / 'best.pt'}",
                            f"eval_manifest={data / (filename + '.jsonl')}",
                            f"eval_split={split}",
                            f"seed={seed}",
                            f"device={device}",
                            f"loader.workers={workers}",
                            f"hydra.run.dir={folder / filename}",
                        ],
                    )
                )
    return sorted(
        commands, key=lambda c: ("train", "calibrate", "test").index(c["stage"])
    )


def execute_command(command, output):
    stamp = output / "completed" / (command["name"].replace("/", "--") + ".json")
    if stamp.exists():
        saved = json.loads(stamp.read_text())
        if saved["argv"] != command["argv"]:
            raise ValueError(
                "Completed command changed; choose a new experiment output"
            )
        for filename, digest in saved["artifacts"].items():
            if not Path(filename).is_file() or file_digest(filename) != digest:
                raise ValueError(f"Completed artifact changed/missing: {filename}")
        print(f"Already completed: {command['name']}", flush=True)
        return
    print(shlex.join(command["argv"]), flush=True)
    log = output / "command-logs" / (command["name"].replace("/", "--") + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        subprocess.run(
            command["argv"],
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    folder = Path(
        next(
            a.split("=", 1)[1]
            for a in command["argv"]
            if a.startswith("hydra.run.dir=")
        )
    )
    names = (
        ("best.pt", "last.pt", "config.yaml")
        if command["stage"] == "train"
        else ("predictions.jsonl", "metrics.json", "config.yaml")
    )
    write_json(
        stamp,
        dict(
            argv=command["argv"],
            artifacts={
                str(folder / name): file_digest(folder / name) for name in names
            },
        ),
    )


def calibrate(data, output, seeds, protocol):
    manifest = read_manifest(data / "calibration.jsonl")
    for seed in seeds:
        for variant in VARIANTS:
            directory = output / f"seed-{seed}" / variant
            rows = read_predictions(
                directory / "calibration/predictions.jsonl", manifest
            )
            result = select_threshold(rows)
            result.update(
                checkpoint_sha256=file_digest(directory / "best.pt"),
                calibration_manifest_sha256=protocol["manifests"]["calibration.jsonl"],
                predictions_sha256=file_digest(
                    directory / "calibration/predictions.jsonl"
                ),
            )
            destination = directory / "threshold.json"
            if destination.exists() and json.loads(destination.read_text()) != result:
                raise ValueError(
                    "Frozen threshold changed; use a new experiment directory"
                )
            write_json(destination, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data/holdout-midjourney-coco")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/holdout-midjourney-coco")
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--stage",
        choices=["train", "calibrate", "test", "report", "all"],
        default="all",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Without this flag, only write/print the concrete run plan",
    )
    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.workers < 0
        or len(set(args.seeds)) != len(args.seeds)
        or args.bootstrap < 0
    ):
        parser.error("Invalid epochs, workers, seeds, or bootstrap count")
    data, output = args.data.resolve(), args.output.resolve()
    protocol = validate_protocol(data)
    commands = plan_commands(
        data, output, args.seeds, args.epochs, args.device, args.workers
    )
    plan = dict(
        source_sha256=source_digest(),
        protocol_sha256=file_digest(data / "protocol.json"),
        commands=commands,
        seeds=args.seeds,
        variants=list(VARIANTS),
        bootstrap=args.bootstrap,
        target_fpr=0.01,
    )
    plan_path = output / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Experiment plan changed; use a new output directory")
    write_json(plan_path, plan)
    if not args.execute:
        for c in commands:
            if args.stage in (c["stage"], "all"):
                print(shlex.join(c["argv"]))
        print(f"Plan saved: {plan_path}")
        return
    for stage in ("train", "calibrate", "test"):
        if args.stage not in (stage, "all"):
            continue
        if stage == "test":
            # Every threshold must be frozen before the first final-test inference.
            calibrate(data, output, args.seeds, protocol)
        for command in commands:
            if command["stage"] == stage:
                execute_command(command, output)
        if stage == "calibrate":
            calibrate(data, output, args.seeds, protocol)
    if args.stage in ("test", "report", "all"):
        build_report(output, data, list(VARIANTS), args.seeds, args.bootstrap)


if __name__ == "__main__":
    main()
