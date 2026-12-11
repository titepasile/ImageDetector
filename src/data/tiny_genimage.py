"""Pinned Tiny-GenImage import with original bytes and audited duplicate removal.

Validation takes priority over training for exact pixel duplicates. This preserves
the published validation split where possible, without training on its images.
Near duplicates and related images with different pixels need a separate audit.
"""

from collections import Counter, defaultdict
import hashlib
import io
import json
import os
from pathlib import Path

from PIL import Image

from .dataset import file_digest
from .views import canonical_image

REPO_ID = "TheKernel01/Tiny-GenImage"
REVISION = "89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69"
GENERATORS = [
    "Real",
    "ADM",
    "BigGAN",
    "GLIDE",
    "Midjourney",
    "SD14",
    "SD15",
    "VQDM",
    "Wukong",
]
SPLITS = {"validation": "val_id", "train": "train"}
EXPECTED_ROWS = {"train": 28000, "validation": 7000}
EXTENSIONS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "TIFF": ".tif",
    "BMP": ".bmp",
    "GIF": ".gif",
}


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def download_dataset(root):
    root = Path(root).resolve()
    os.environ.setdefault("HF_HOME", str(root / ".hf-cache"))
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi(token=False).dataset_info(
        REPO_ID, revision=REVISION, files_metadata=True
    )
    files = [
        {
            "path": entry.rfilename,
            "size": entry.size,
            "sha256": entry.lfs.sha256 if entry.lfs else None,
        }
        for entry in info.siblings
        if entry.rfilename.startswith("data/") and entry.rfilename.endswith(".parquet")
    ]
    root.mkdir(parents=True, exist_ok=True)
    write_json(
        root / "download.json",
        {"repo_id": REPO_ID, "revision": info.sha, "files": files},
    )
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=REVISION,
        local_dir=root / "parquet",
        allow_patterns=["README.md", "data/*.parquet"],
        max_workers=2,
        token=False,
    )


def iter_rows(root):
    """Verify all source shards before yielding rows in validation-first order."""
    import pyarrow.parquet as pq

    root = Path(root)
    inventory = json.loads((root / "download.json").read_text())
    if (inventory["repo_id"], inventory["revision"]) != (REPO_ID, REVISION):
        raise ValueError(
            "Download inventory does not match the pinned dataset revision"
        )
    expected = {
        f"data/{split}-{index:05d}-of-{count:05d}.parquet"
        for split, count in (("train", 14), ("validation", 4))
        for index in range(count)
    }
    files = {entry["path"]: entry for entry in inventory["files"]}
    if len(inventory["files"]) != len(expected) or set(files) != expected:
        raise ValueError("Expected all 18 Tiny-GenImage shards")
    paths = []
    for split in SPLITS:
        for name in sorted(n for n in files if n.startswith(f"data/{split}-")):
            entry, path = files[name], root / "parquet" / name
            if path.stat().st_size != entry["size"] or not entry.get("sha256"):
                raise ValueError(f"Incomplete download or missing checksum: {name}")
            if file_digest(path) != entry["sha256"]:
                raise ValueError(f"Source checksum mismatch: {name}")
            paths.append((split, name, path))
    for split, name, path in paths:
        print(f"Preparing {name}", flush=True)
        with pq.ParquetFile(path) as parquet:
            features = json.loads(parquet.schema_arrow.metadata[b"huggingface"])[
                "info"
            ]["features"]
            if (
                features["label"]["names"] != ["real", "fake"]
                or features["generator"]["names"] != GENERATORS
            ):
                raise ValueError(f"Unexpected label mapping in {name}")
            row_index = 0
            for batch in parquet.iter_batches(
                batch_size=32,
                columns=["image", "label", "generator"],
                use_threads=False,
            ):
                for row in batch.to_pylist():
                    yield split, name, row_index, row
                    row_index += 1


def export_rows(rows, root, expected_rows=None):
    """Export bounded batches of embedded images; publish the manifest last.

    Rows must be ordered with validation first. Row coordinates identify source
    records; hashes identify content. Encoded bytes are never re-saved through PIL.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "samples.jsonl.partial"
    excluded_path = root / "excluded.jsonl.partial"
    source_counts, accepted_counts, excluded_counts = Counter(), Counter(), Counter()
    source_generators, accepted_generators = defaultdict(Counter), defaultdict(Counter)
    formats, modes, patch_counts = Counter(), Counter(), defaultdict(Counter)
    seen = {}
    dimensions = []
    with manifest_path.open("w") as manifest, excluded_path.open("w") as excluded:
        for source_split, shard, index, row in rows:
            split = SPLITS[source_split]
            source_counts[source_split] += 1
            label, generator = row["label"], row["generator"]
            if (
                type(label) is not int
                or label not in (0, 1)
                or type(generator) is not int
                or not 0 <= generator < len(GENERATORS)
            ):
                raise ValueError(f"Invalid label at {shard}:{index}")
            family = GENERATORS[generator]
            if (label == 0) != (generator == 0):
                raise ValueError(f"Inconsistent label/generator at {shard}:{index}")
            source_generators[source_split][family] += 1
            sample_id = f"tiny-genimage:{Path(shard).stem}:{index}"
            provenance = {
                "sample_id": sample_id,
                "source_split": source_split,
                "source_shard": shard,
                "source_row": index,
                "source_path": row["image"].get("path"),
            }
            payload = row["image"].get("bytes")
            if not payload:
                raise ValueError(f"Missing embedded image bytes at {shard}:{index}")
            digest = hashlib.sha256(payload).hexdigest()
            try:
                with Image.open(io.BytesIO(payload)) as original:
                    image_format, mode = original.format, original.mode
                    image = canonical_image(original)
                width, height = image.size
                pixel_hash = hashlib.sha256(
                    f"RGB:{width}:{height}:".encode() + image.tobytes()
                ).hexdigest()
                extension = EXTENSIONS[image_format]
            except (
                OSError,
                ValueError,
                KeyError,
                Image.DecompressionBombError,
            ) as error:
                excluded_counts["unreadable_image"] += 1
                excluded.write(
                    json.dumps(
                        {
                            **provenance,
                            "reason": "unreadable_image",
                            "error": str(error),
                        }
                    )
                    + "\n"
                )
                continue
            previous = seen.get(pixel_hash)
            if previous:
                if (previous["label"], previous["generator_family"]) != (
                    label,
                    family if label else None,
                ):
                    raise ValueError(
                        f"Conflicting labels/generators for identical pixels: {sample_id}, {previous['sample_id']}"
                    )
                if split == "val_id" and previous["split"] == "train":
                    raise ValueError("Rows must put validation before training")
                reason = (
                    "duplicate_across_splits"
                    if split != previous["split"]
                    else "duplicate_within_split"
                )
                excluded_counts[reason] += 1
                excluded.write(
                    json.dumps(
                        {
                            **provenance,
                            "reason": reason,
                            "kept_sample_id": previous["sample_id"],
                            "sha256": digest,
                            "pixel_sha256": pixel_hash,
                        }
                    )
                    + "\n"
                )
                continue
            relative = Path("images") / digest[:2] / f"{digest}{extension}"
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or file_digest(target) != digest:
                temporary = target.with_suffix(target.suffix + ".partial")
                temporary.write_bytes(payload)
                temporary.replace(target)
            record = {
                **provenance,
                "path": relative.as_posix(),
                "label": label,
                "split": split,
                "group_id": f"pixels:{pixel_hash}",
                "source_domain": (
                    "tiny-genimage/real" if label == 0 else f"tiny-genimage/{family}"
                ),
                "generator_family": family if label else None,
                "sha256": digest,
                "pixel_sha256": pixel_hash,
                "dataset_id": f"{REPO_ID}@{REVISION}",
                "width": width,
                "height": height,
                "format": image_format,
                "original_mode": mode,
            }
            seen[pixel_hash] = record
            manifest.write(json.dumps(record) + "\n")
            accepted_counts[split] += 1
            accepted_generators[split][family] += 1
            formats[image_format] += 1
            modes[mode] += 1
            patch_counts[split][
                "native_256" if min(width, height) >= 256 else "global_only"
            ] += 1
            dimensions.append((width, height))
    if expected_rows is not None and dict(source_counts) != expected_rows:
        raise ValueError(f"Unexpected source counts: {dict(source_counts)}")
    if not accepted_counts.get("train") or not accepted_counts.get("val_id"):
        raise ValueError("Both train and validation must contain usable images")
    report = {
        "repo_id": REPO_ID,
        "revision": REVISION,
        "source_rows": dict(source_counts),
        "accepted_rows": dict(accepted_counts),
        "excluded_rows": dict(excluded_counts),
        "source_generators": dict(source_generators),
        "accepted_generators": dict(accepted_generators),
        "formats": dict(formats),
        "original_modes": dict(modes),
        "patch_compatibility": dict(patch_counts),
        "dimension_range": {
            "min_width": min(w for w, h in dimensions),
            "max_width": max(w for w, h in dimensions),
            "min_height": min(h for w, h in dimensions),
            "max_height": max(h for w, h in dimensions),
        },
        "deduplication": "Exact canonical RGB pixels; validation takes priority, then first row within each split. Original bytes are preserved. Near duplicates and semantic groups are not resolved.",
        "manifest_sha256": file_digest(manifest_path),
        "test_split": None,
    }
    excluded_path.replace(root / "excluded.jsonl")
    manifest_path.replace(root / "samples.jsonl")
    write_json(root / "import-report.json", report)
    return report


def prepare_dataset(root):
    report = export_rows(iter_rows(root), root, expected_rows=EXPECTED_ROWS)
    print(json.dumps(report, indent=2), flush=True)
    return report
