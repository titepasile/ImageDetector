"""Short actual-data preflight for all four recipes and both learning rates.

This uses only small development subsets and is not a quality experiment.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from hydra import compose, initialize_config_dir

from scripts.run_branch_experiment import build_report, validate_development
from src.branch_training import RECIPES, run_branch_experiment
from src.data.holdout import write_json

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=ROOT / "data/holdout-midjourney-coco"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    data, output = args.data.resolve(), args.output.resolve()
    validate_development(data)
    if output.exists():
        raise FileExistsError("Choose a fresh preflight directory")
    buckets = defaultdict(list)
    for line in (data / "development.jsonl").read_text().splitlines():
        record = json.loads(line)
        buckets[(record["split"], record.get("generator_family") or "real")].append(
            record
        )
    selected = []
    for (split, family), records in sorted(buckets.items()):
        count = 12 if family == "real" else 2
        for record in sorted(
            records, key=lambda r: hashlib.sha256(r["sample_id"].encode()).hexdigest()
        )[:count]:
            record = {**record}
            path = Path(record["path"])
            record["path"] = str(
                path if path.is_absolute() else (data / path).resolve()
            )
            selected.append(record)
    output.mkdir(parents=True)
    manifest = output / "development.jsonl"
    manifest.write_text("".join(json.dumps(record) + "\n" for record in selected))
    commands = []
    for lr in (0.001, 0.0003):
        for recipe in RECIPES:
            with initialize_config_dir(
                config_dir=str(ROOT / "configs"), version_base="1.3"
            ):
                config = compose(
                    config_name="branch_experiment",
                    overrides=[
                        f"data.manifest={manifest}",
                        f"device={args.device}",
                        f"branch.recipe={recipe}",
                        f"optimizer.lr={lr}",
                        "branch.warmup_epochs=1",
                        "branch.joint_epochs=1",
                        "epochs=2",
                        "branch.diagnostic_batches=1",
                        "loader.workers=2",
                        "tracking.experiment=branch-pretraining-smoke",
                    ],
                )
            folder = output / f"lr-{lr:g}" / recipe
            run_branch_experiment(config, folder)
            commands.append({"directory": str(folder)})
    report = build_report(commands, output)
    write_json(
        output / "preflight.json",
        {
            "passed": True,
            "runs": len(report["runs"]),
            "device": args.device,
            "samples": len(selected),
            "note": "Execution checks only: scores on these tiny subsets are not experiment findings.",
        },
    )
    print(
        f"Passed all {len(report['runs'])} preflight configurations: {output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
