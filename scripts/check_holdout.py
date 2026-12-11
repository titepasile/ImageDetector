"""Exercise all experiment stages on development samples and synthetic test fixtures.

No actual held-out images or calibration images are scored by this check.
"""

import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from src.data.dataset import read_manifest
from src.data.holdout import COHORTS, write_json, write_manifest


def prepare_smoke(data, output):
    output = Path(output).resolve()
    if (output / "protocol.json").exists():
        raise FileExistsError("Use a fresh smoke output directory")
    buckets = defaultdict(list)
    for r in read_manifest(Path(data) / "development.jsonl"):
        buckets[(r["split"], r.get("generator_family") or "real")].append(r)
    development = []
    for (split, family), rows in sorted(buckets.items()):
        n = 6 if family == "real" else 1
        development += rows[:n]
    fixtures = defaultdict(list)
    for split in ("calibration", *COHORTS):
        for i in range(4):
            identity = f"smoke-{split}-{i}"
            path = output / "images" / f"{identity}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            pixels = np.random.default_rng(1000 + len(fixtures) * 100 + i).integers(
                0, 256, (160, 192, 3), dtype=np.uint8
            )
            Image.fromarray(pixels).save(path)
            label = int(split.startswith("generated"))
            fixtures[split].append(
                dict(
                    path=str(path),
                    sample_id=identity,
                    group_id=identity,
                    label=label,
                    split=split,
                    generator_family=(
                        ("Midjourney" if split == "generated_ood" else "fixture-known")
                        if label
                        else None
                    ),
                    source_domain="synthetic_smoke_fixture",
                )
            )
    files = {
        "development.jsonl": write_manifest(output / "development.jsonl", development)
    }
    for name, rows in fixtures.items():
        files[f"{name}.jsonl"] = write_manifest(output / f"{name}.jsonl", rows)
    assignments = development + [r for rows in fixtures.values() for r in rows]
    files["assignments.jsonl"] = write_manifest(
        output / "assignments.jsonl", assignments
    )
    files["test.jsonl"] = write_manifest(
        output / "test.jsonl",
        [dict(r, split="test") for name in COHORTS for r in fixtures[name]],
    )
    write_json(
        output / "protocol.json",
        dict(
            schema_version=1,
            heldout_family="Midjourney",
            manifests=files,
            limitations=[
                "Pipeline smoke check only: small real development samples, synthetic calibration/test fixtures, one epoch and one seed. No detection-performance claim."
            ],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data/holdout-midjourney-coco")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    prepare_smoke(args.data, output / "data")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_holdout",
            "--data",
            str(output / "data"),
            "--output",
            str(output / "runs"),
            "--seeds",
            "17",
            "--epochs",
            "1",
            "--device",
            "cpu",
            "--workers",
            "0",
            "--bootstrap",
            "20",
            "--execute",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
