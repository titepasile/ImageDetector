"""Download and prepare Tiny-GenImage: python -m scripts.prepare_tiny_genimage."""

import argparse
from pathlib import Path

from src.data.tiny_genimage import download_dataset, prepare_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/tiny-genimage"))
    parser.add_argument("--offline", action="store_true", help="Use downloaded shards")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    if not args.offline:
        download_dataset(args.output)
    if not args.download_only:
        prepare_dataset(args.output)


if __name__ == "__main__":
    main()
