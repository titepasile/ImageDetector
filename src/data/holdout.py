"""Frozen Midjourney/COCO experiment inventories, preserving source image bytes."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request
import zipfile

import numpy as np
from PIL import Image, __version__ as pillow_version

from .dataset import file_digest, read_manifest
from .views import canonical_image

COCO_BASE = "https://s3.amazonaws.com/images.cocodataset.org"
ANNOTATIONS_SHA256 = "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"
FEATURE_VERSION = "rgb-exif-phash64-dct32-median-v1"
COHORTS = ("real_id", "real_ood", "generated_id", "generated_ood")
SUITES = {
    "id": ("real_id", "generated_id"),
    "generator_ood": ("real_id", "generated_ood"),
    "real_ood": ("real_ood", "generated_id"),
    "both_ood": ("real_ood", "generated_ood"),
}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def rank(identity, seed):
    return hashlib.sha256(f"{seed}:{identity}".encode()).hexdigest()


def download(url, path, offline=False, expected_sha256=None):
    """Cache atomically; network errors abort instead of changing the sample."""
    path = Path(path)
    if not path.exists():
        if offline:
            raise FileNotFoundError(f"Offline cache missing: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=45) as response:
                    with temporary.open("wb") as stream:
                        while chunk := response.read(1024 * 1024):
                            stream.write(chunk)
                if expected_sha256 and file_digest(temporary) != expected_sha256:
                    raise ValueError(f"Download checksum mismatch: {url}")
                temporary.replace(path)
                break
            except (OSError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
    if expected_sha256 and file_digest(path) != expected_sha256:
        raise ValueError(f"Cached checksum mismatch: {path}")
    return path


def coco_annotations(cache, offline=False):
    archive = download(
        f"{COCO_BASE}/annotations/annotations_trainval2017.zip",
        Path(cache) / "annotations_trainval2017.zip",
        offline,
        ANNOTATIONS_SHA256,
    )
    with zipfile.ZipFile(archive) as source:
        return json.loads(source.read("annotations/instances_val2017.json"))


def image_features(path):
    with Image.open(path) as source:
        image = canonical_image(source)
        width, height = image.size
        pixel_hash = hashlib.sha256(
            f"RGB:{width}:{height}:".encode() + image.tobytes()
        ).hexdigest()
        thumb = np.asarray(
            image.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
            dtype=np.float64,
        )
    basis = np.cos(np.pi / 32 * np.arange(8)[:, None] * (np.arange(32) + 0.5))
    low = basis @ thumb @ basis.T
    bits = low > np.median(low)
    phash = int.from_bytes(np.packbits(bits.flatten()).tobytes(), "big")
    return dict(
        width=width, height=height, pixel_sha256=pixel_hash, phash=f"{phash:016x}"
    )


class PerceptualIndex:
    """Exact Hamming-radius-4 lookup via five disjoint hash blocks."""

    def __init__(self):
        self.buckets = defaultdict(list)

    @staticmethod
    def keys(value):
        for offset, width in ((0, 13), (13, 13), (26, 13), (39, 13), (52, 12)):
            yield offset, (value >> offset) & ((1 << width) - 1)

    def matches(self, phash):
        value = int(phash, 16)
        found = {}
        for key in self.keys(value):
            for other, identity in self.buckets[key]:
                distance = (value ^ other).bit_count()
                if distance <= 4:
                    found[identity] = distance
        return found

    def add(self, phash, identity):
        value = int(phash, 16)
        for key in self.keys(value):
            self.buckets[key].append((value, identity))


def scan_features(records, cache_path):
    cache_path = Path(cache_path)
    cached = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if (
        cached.get("version") != FEATURE_VERSION
        or cached.get("pillow") != pillow_version
    ):
        cached = dict(version=FEATURE_VERSION, pillow=pillow_version, images={})
    images = cached["images"]
    missing = {r["sha256"]: r["path"] for r in records if r["sha256"] not in images}
    items = list(missing.items())
    # Decode at most four images concurrently, never the full collection in RAM.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, ((digest, _), features) in enumerate(
            zip(items, pool.map(image_features, [p for _, p in items])), 1
        ):
            images[digest] = features
            if index % 2000 == 0:
                print(f"Duplicate screening: {index}/{len(items)} images", flush=True)
                write_json(cache_path, cached)
    write_json(cache_path, cached)
    return {r["sample_id"]: images[r["sha256"]] for r in records}


def independent_records(records, features):
    """Conservatively quarantine ALL participants in a duplicate candidate pair.

    This avoids claiming that pHash proves identity, and avoids manual decisions
    after seeing model scores. False positives reduce the available population.
    """
    index = PerceptualIndex()
    exact, groups, excluded, pairs = {}, {}, set(), []
    for record in sorted(records, key=lambda r: r["sample_id"]):
        identity = record["sample_id"]
        feature = features[identity]
        matches = index.matches(feature["phash"])
        for mapping, key in (
            (exact, feature["pixel_sha256"]),
            (groups, record["group_id"]),
        ):
            if key in mapping:
                matches[mapping[key]] = None
            mapping[key] = identity
        for other, distance in matches.items():
            excluded.update((identity, other))
            pairs.append(dict(left=other, right=identity, phash_distance=distance))
        index.add(feature["phash"], identity)
    return [r for r in records if r["sample_id"] not in excluded], pairs


def assign_splits(
    records, heldout="Midjourney", count=1000, calibration_count=1000, seed=17
):
    if min(count, calibration_count) < 1:
        raise ValueError("Cohort and calibration counts must be positive")
    families = sorted({r["generator_family"] for r in records if r["label"]})
    if heldout not in families or len(families) < 3:
        raise ValueError("Need the held-out family and at least two training families")
    if any(r["split"] not in ("train", "val_id") for r in records):
        raise ValueError("Expected original Tiny-GenImage train/val_id splits")
    known = [f for f in families if f != heldout]
    rows = sorted(records, key=lambda r: (rank(r["sample_id"], seed), r["sample_id"]))
    development = [
        r
        for r in rows
        if r["split"] == "train" and r.get("generator_family") != heldout
    ]
    real_val = [r for r in rows if r["split"] == "val_id" and not r["label"]]
    ood = [r for r in rows if r.get("generator_family") == heldout]
    if len(real_val) <= count + calibration_count or len(ood) < count:
        raise ValueError("Insufficient independent real validation / held-out images")
    calibration = real_val[:calibration_count]
    real_test = real_val[calibration_count : calibration_count + count]
    development += real_val[calibration_count + count :]
    known_test = []
    for i, family in enumerate(known):
        candidates = [
            r
            for r in rows
            if r["split"] == "val_id" and r.get("generator_family") == family
        ]
        n = count // len(known) + int(i < count % len(known))
        if len(candidates) <= n:
            raise ValueError(f"Insufficient validation images for {family}")
        known_test += candidates[:n]
        development += candidates[n:]
    result = {
        "development": development,
        "calibration": calibration,
        "real_id": real_test,
        "generated_id": known_test,
        "generated_ood": ood[:count],
        "unused_heldout": ood[count:],
    }
    for name, selected in result.items():
        result[name] = [
            dict(r, split=r["split"] if name == "development" else name)
            for r in selected
        ]
    return result


def select_coco(
    annotations, cache, references, reference_features, count, seed, offline=False
):
    index = PerceptualIndex()
    exact = set()
    for r in references:
        feature = reference_features[r["sample_id"]]
        index.add(feature["phash"], r["sample_id"])
        exact.add(feature["pixel_sha256"])
    categories = defaultdict(set)
    for annotation in annotations["annotations"]:
        categories[annotation["image_id"]].add(annotation["category_id"])
    candidates = sorted(
        annotations["images"], key=lambda r: rank(f"coco2017:{r['id']}", seed)
    )
    accepted, rejected = [], []

    def fetch(row):
        filename = row["file_name"]
        if filename != f"{row['id']:012d}.jpg":
            raise ValueError("Unexpected COCO filename")
        path = download(
            f"{COCO_BASE}/val2017/{filename}",
            Path(cache) / "val2017" / filename,
            offline,
        )
        return row, path, image_features(path)

    def batches():
        cursor = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            while cursor < len(candidates) and len(accepted) < count:
                size = min(32, count - len(accepted))
                batch = candidates[cursor : cursor + size]
                cursor += len(batch)
                # map preserves the frozen candidate order despite parallel I/O.
                yield from pool.map(fetch, batch)

    for row, path, feature in batches():
        filename = row["file_name"]
        matches = index.matches(feature["phash"])
        if feature["pixel_sha256"] in exact or matches:
            rejected.append(
                dict(image_id=row["id"], reason="duplicate_candidate", matches=matches)
            )
            continue
        identity = f"coco2017:{row['id']}"
        accepted.append(
            dict(
                path=str(path.resolve()),
                sample_id=identity,
                group_id=identity,
                label=0,
                split="real_ood",
                source_domain="coco2017/val",
                generator_family=None,
                sha256=file_digest(path),
                **feature,
                dataset_id="COCO2017/val2017",
                coco_id=row["id"],
                coco_categories=sorted(categories[row["id"]]),
                license=row["license"],
                flickr_url=row.get("flickr_url"),
                source_url=f"{COCO_BASE}/val2017/{filename}",
                jpeg_history="unknown_prior",
                added_jpeg_passes=0,
            )
        )
        index.add(feature["phash"], identity)
        exact.add(feature["pixel_sha256"])
        if len(accepted) % 100 == 0:
            print(f"COCO holdout: {len(accepted)}/{count}", flush=True)
        if len(accepted) == count:
            break
    if len(accepted) != count:
        raise ValueError("Insufficient eligible COCO images")
    return accepted, rejected


def write_manifest(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".jsonl.partial")
    with temporary.open("w") as stream:
        for r in sorted(records, key=lambda r: r["sample_id"]):
            row = dict(r, path=os.path.relpath(r["path"], path.parent))
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    temporary.replace(path)
    return file_digest(path)


def prepare_holdout(
    manifest,
    original_manifest,
    output,
    coco_cache,
    heldout="Midjourney",
    count=1000,
    calibration_count=1000,
    seed=17,
    offline=False,
):
    output, coco_cache = Path(output).resolve(), Path(coco_cache).resolve()
    if (output / "protocol.json").exists():
        raise FileExistsError("Protocol already frozen; choose a new output directory")
    records, originals = read_manifest(manifest), read_manifest(original_manifest)
    annotations = coco_annotations(coco_cache, offline)
    features = scan_features(
        records + originals, coco_cache / "duplicate-features.json"
    )
    independent, pairs = independent_records(records, features)
    partitions = assign_splits(independent, heldout, count, calibration_count, seed)
    coco, rejected = select_coco(
        annotations, coco_cache, records + originals, features, count, seed, offline
    )
    partitions["real_ood"] = coco
    # Validate disjoint assignments together, not just each external manifest alone.
    assignments = [
        r for name, rows in partitions.items() if name != "unused_heldout" for r in rows
    ]
    write_manifest(output / "assignments.jsonl", assignments)
    read_manifest(output / "assignments.jsonl")
    files = {}
    for name, rows in partitions.items():
        if name == "unused_heldout":
            continue
        files[f"{name}.jsonl"] = write_manifest(output / f"{name}.jsonl", rows)
    # Score each source once. The four suites are formed from these predictions.
    test = [r for name in COHORTS for r in partitions[name]]
    files["test.jsonl"] = write_manifest(
        output / "test.jsonl", [dict(r, cohort=r["split"], split="test") for r in test]
    )
    files["assignments.jsonl"] = file_digest(output / "assignments.jsonl")
    write_json(output / "duplicate-candidates.json", pairs)
    write_json(output / "coco-exclusions.json", rejected)
    write_json(
        output / "unused-heldout.json",
        [r["sample_id"] for r in partitions["unused_heldout"]],
    )
    category_counts = Counter(c for r in coco for c in r["coco_categories"])
    report = dict(
        schema_version=1,
        protocol="midjourney-coco-v1",
        seed=seed,
        heldout_family=heldout,
        cohort_size=count,
        calibration_count=calibration_count,
        source_manifest_sha256=file_digest(manifest),
        original_manifest_sha256=file_digest(original_manifest),
        annotations_sha256=ANNOTATIONS_SHA256,
        manifests=files,
        suites=SUITES,
        counts={
            name: dict(
                Counter(
                    f"{r['split']}/{r.get('generator_family') or 'real'}" for r in rows
                )
            )
            for name, rows in partitions.items()
        },
        duplicate_screen=dict(
            method=FEATURE_VERSION,
            pillow=pillow_version,
            radius=4,
            quarantined=len(records) - len(independent),
            pairs=len(pairs),
            external_excluded=len(rejected),
            reference_images=len(records) + len(originals),
        ),
        coco_category_image_counts={
            c["name"]: category_counts[c["id"]] for c in annotations["categories"]
        },
        coco_licenses=annotations["licenses"],
        limitations=[
            "GenImage images were previously used for shortcut/compatibility diagnostics; this is a newly frozen exploratory benchmark, not a historically untouched test.",
            "pHash candidates are conservatively excluded without claiming verified duplicate identity; undetected crops/semantic relatives may remain.",
            "COCO sampling is a fixed hash-ranked sample with category coverage reported, not equal-category sampling or a camera-original guarantee.",
            "COCO retains its supplied processing history; Tiny-GenImage uses the existing final-codec-matched JPEG96 variant.",
            "One held-out family supports only a limited within-GenImage generalization claim.",
        ],
    )
    # Publish this last: runner refuses partially prepared inventories.
    write_json(output / "protocol.json", report)
    return report
