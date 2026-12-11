"""Prepare a balanced Q96/4:4:4 Tiny-GenImage variant without changing originals."""

import argparse
import json
from pathlib import Path

from src.data.compression_matched import prepare_matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/tiny-genimage/samples.jsonl")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/tiny-genimage-jpeg96")
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--local-size", type=int, default=128)
    parser.add_argument("--border-trim", type=int, default=2)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare_matched(
                args.manifest, args.output, args.seed, args.local_size, args.border_trim
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
