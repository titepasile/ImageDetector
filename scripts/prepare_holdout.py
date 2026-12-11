"""Prepare frozen Tiny-GenImage/Midjourney/COCO experiment manifests."""

import argparse
import json
from pathlib import Path

from src.data.holdout import prepare_holdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/tiny-genimage-jpeg96/samples.jsonl")
    )
    parser.add_argument(
        "--original-manifest",
        type=Path,
        default=Path("data/tiny-genimage/samples.jsonl"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/holdout-midjourney-coco")
    )
    parser.add_argument("--coco-cache", type=Path, default=Path("data/coco2017"))
    parser.add_argument("--heldout", default="Midjourney")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--calibration-count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    report = prepare_holdout(**vars(args))
    print(
        json.dumps(
            {
                "counts": report["counts"],
                "duplicate_screen": report["duplicate_screen"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
