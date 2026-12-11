"""Build a separate, balanced JPEG-Q96 inventory while preserving source groups.

Protocol adapted from Grommelt et al., Fake or JPEG? (2024), section 4.1:
https://arxiv.org/html/2403.17608v1#S4.SS1
Matching final tables cannot establish or erase earlier JPEG history.
"""

from collections import Counter, defaultdict
import hashlib
import io
import json
import os
from pathlib import Path

from PIL import Image, JpegImagePlugin, __version__ as pillow_version, features

from .dataset import file_digest, read_manifest
from .jpeg import quantization_key, standard_tables
from .tiny_genimage import write_json
from .views import canonical_image


def prepare_matched(manifest, output, seed=17, local_size=128, border_trim=2):
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    if local_size < 32 or border_trim < 0:
        raise ValueError("Invalid local size or border trim")
    if (output / "samples.jsonl").exists():
        raise FileExistsError(
            "Matched manifest already exists; choose a new output directory"
        )
    # This verifies every checksum and rejects split/group leakage before conversion.
    records = read_manifest(manifest)
    tables = standard_tables(96)
    families = sorted({r["generator_family"] for r in records if r["label"]})
    if not families:
        raise ValueError("No generator families in source manifest")
    eligible = defaultdict(lambda: defaultdict(list))
    rejected = Counter()
    for record in records:
        with Image.open(record["path"]) as image:
            if record["label"] == 0:
                if (
                    image.format != "JPEG"
                    or quantization_key(image) != tables
                    or JpegImagePlugin.get_sampling(image) != 0
                ):
                    rejected["real_codec_mismatch"] += 1
                    continue
                if min(image.size) < local_size + 2 * border_trim:
                    rejected["real_too_small_after_trim"] += 1
                    continue
            else:
                # An already-JPEG generated source would add a second known encode.
                if image.format != "PNG":
                    raise ValueError(
                        "Matched preparation requires original generated PNGs"
                    )
                if min(image.size) < local_size:
                    rejected["generated_too_small"] += 1
                    continue
        eligible[record["split"]][record.get("generator_family") or "Real"].append(
            record
        )

    def rank(record):
        return (
            hashlib.sha256(f"{seed}:{record['sample_id']}".encode()).hexdigest(),
            record["sample_id"],
        )

    selected, inventory = [], {}
    for split in sorted({r["split"] for r in records}):
        candidates = eligible[split]
        per_family = min(
            len(candidates["Real"]) // len(families),
            *(len(candidates[f]) for f in families),
        )
        if not per_family:
            raise ValueError(f"Cannot balance all families in split {split}")
        counts = {
            "Real": per_family * len(families),
            **{f: per_family for f in families},
        }
        inventory[split] = {
            "eligible": {f: len(candidates[f]) for f in counts},
            "selected": counts,
            "unused_eligible": {f: len(candidates[f]) - counts[f] for f in counts},
        }
        for family, count in counts.items():
            selected.extend(sorted(candidates[family], key=rank)[:count])

    output.mkdir(parents=True, exist_ok=True)
    temporary_manifest = output / "samples.jsonl.partial"
    seen_pixels, seen_bytes = {}, {}
    new_bytes = 0
    with temporary_manifest.open("w") as stream:
        for index, source in enumerate(selected, 1):
            record = dict(source)
            if source["label"]:
                with Image.open(source["path"]) as original:
                    image = canonical_image(original)
                buffer = io.BytesIO()
                # No resize/crop here. Both arms later decode this same source JPEG.
                image.save(
                    buffer,
                    "JPEG",
                    qtables=[list(t) for t in tables],
                    subsampling=0,
                    progressive=False,
                    optimize=False,
                )
                payload = buffer.getvalue()
                digest = hashlib.sha256(payload).hexdigest()
                path = output / "images" / digest[:2] / f"{digest}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    temporary = path.with_suffix(".jpg.partial")
                    temporary.write_bytes(payload)
                    temporary.replace(path)
                elif file_digest(path) != digest:
                    raise ValueError(
                        f"Existing derived image checksum mismatch: {path}"
                    )
                new_bytes += len(payload)
                added_passes = 1
            else:
                path, digest, added_passes = Path(source["path"]), source["sha256"], 0
            with Image.open(path) as encoded:
                if (
                    quantization_key(encoded) != tables
                    or JpegImagePlugin.get_sampling(encoded) != 0
                ):
                    raise ValueError(
                        "Final JPEG settings do not match the selected real images"
                    )
                image = canonical_image(encoded)
            width, height = image.size
            pixel_hash = hashlib.sha256(
                f"RGB:{width}:{height}:".encode() + image.tobytes()
            ).hexdigest()
            # Recompression can collapse distinct source pixels. Do not silently allow it.
            for seen, key in ((seen_pixels, pixel_hash), (seen_bytes, digest)):
                if key in seen:
                    raise ValueError(
                        f"Derived duplicate: {source['sample_id']}, {seen[key]}"
                    )
                seen[key] = source["sample_id"]
            record.update(
                sample_id=f"{source['sample_id']}:jpeg96",
                path=os.path.relpath(path, output),
                sha256=digest,
                pixel_sha256=pixel_hash,
                width=width,
                height=height,
                format="JPEG",
                original_mode="RGB",
                source_sample_id=source["sample_id"],
                source_sha256=source["sha256"],
                source_pixel_sha256=source.get("pixel_sha256"),
                variant="jpeg96_matched",
                jpeg_quality=96,
                jpeg_subsampling=0,
                added_jpeg_passes=added_passes,
                jpeg_history="unknown_prior",
            )
            # group_id, split, dataset_id, and upstream provenance stay unchanged.
            stream.write(json.dumps(record) + "\n")
            if index % 1000 == 0:
                stream.flush()
                print(f"Prepared {index}/{len(selected)} matched images", flush=True)
    report = {
        "protocol": "jpeg96_matched_v1",
        "source_manifest": str(manifest),
        "source_manifest_sha256": file_digest(manifest),
        "manifest_sha256": file_digest(temporary_manifest),
        "seed": seed,
        "selection": "SHA256(seed:sample_id) order; equal classes and equal generated families within each original split",
        "local_size": local_size,
        "border_trim": border_trim,
        "inventory": inventory,
        "rejected": dict(rejected),
        "images": len(selected),
        "derived_image_bytes": new_bytes,
        "encoding": {
            "quality_table_match": 96,
            "qtables": tables,
            "subsampling": "4:4:4",
            "progressive": False,
            "optimize": False,
            "pillow": pillow_version,
            "libjpeg": features.version_codec("jpg"),
        },
        "real_policy": "Original JPEG bytes referenced unchanged, including metadata",
        "generated_policy": "Canonical RGB, one additional JPEG encode at original resolution before either view; no branch JPEG augmentation",
        "history": "Unknown upstream history for both classes; PNG and Q96 tables do not prove a zero/one-encode origin",
        "grouping": "Original group_id and split preserved across variants; exact derived duplicates fail preparation",
        "source_code_sha256": file_digest(__file__),
        "reference": "https://arxiv.org/html/2403.17608v1#S4.SS1",
    }
    write_json(output / "preparation-report.json", report)
    temporary_manifest.replace(output / "samples.jsonl")
    return report
