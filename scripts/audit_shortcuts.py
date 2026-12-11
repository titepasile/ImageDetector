"""Audit source and model-input nuisance signals without changing dataset pixels.

Run: python -m scripts.audit_shortcuts --manifest data/tiny-genimage/samples.jsonl
Results distinguish header/geometry diagnostics from pixel-accessible features.
Simple classifiers fit only the training split and score the validation split.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, JpegImagePlugin
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
import torch

from src.data.dataset import file_digest
from src.data.views import ImageViews, canonical_image


def jpeg_quality_tables():
    tables = {}
    for quality in range(1, 101):
        stream = io.BytesIO()
        Image.new("RGB", (8, 8)).save(stream, "JPEG", quality=quality)
        with Image.open(io.BytesIO(stream.getvalue())) as image:
            key = tuple(
                tuple(image.quantization[k]) for k in sorted(image.quantization)
            )
        tables.setdefault(key, []).append(quality)
    return tables


def prefix_length(flags):
    return next((i for i, value in enumerate(flags) if not value), len(flags))


def border_features(pixels):
    """Measure edges in [0,255] RGB; thickness capped at 16 native pixels."""
    sides = (
        pixels[:16],
        pixels[-16:][::-1],
        pixels[:, :16].transpose(1, 0, 2),
        pixels[:, -16:][:, ::-1].transpose(1, 0, 2),
    )
    features = {}
    for name, side in zip(("top", "bottom", "left", "right"), sides):
        exact = (side == 0).all(axis=2).mean(axis=1)
        dark = (side <= 8).all(axis=2).mean(axis=1)
        features[f"{name}_zero_depth"] = prefix_length(exact == 1)
        features[f"{name}_dark_depth"] = prefix_length(dark >= 0.995)
        features[f"{name}_dark_fraction"] = float(dark[0])
        features[f"{name}_mean"] = float(side[0].mean())
        features[f"{name}_std"] = float(side[0].std())
    return features


def jpeg_grid_features(patch):
    """Pixel-domain 8-pixel periodicity proxies, not double-JPEG detectors."""
    gray = patch.astype(np.float32).mean(axis=2)
    differences = (np.abs(np.diff(gray, axis=0)), np.abs(np.diff(gray, axis=1)))
    profiles = []
    for axis, difference in enumerate(differences):
        # Include all phases, since a native crop shifts the original JPEG grid.
        profiles.append(
            [
                float(
                    np.take(
                        difference, range(phase, difference.shape[axis], 8), axis=axis
                    ).mean()
                )
                for phase in range(8)
            ]
        )
    result = {}
    for name, profile in zip(("y", "x"), profiles):
        mean = float(np.mean(profile)) + 1e-6
        result[f"{name}_phase_peak_ratio"] = float(max(profile) / mean)
        result[f"{name}_phase_variation"] = float(np.std(profile) / mean)
        result[f"{name}_mean_difference"] = mean
        for i, value in enumerate(profile):
            result[f"{name}_phase_{i}"] = value / mean
    return result


def inspect_record(
    record, root, quality_tables, geometry="shared_square", border_trim=2
):
    path = Path(record["path"])
    if not path.is_absolute():
        path = root / path
    with Image.open(path) as original:
        source_format, source_mode = original.format, original.mode
        metadata = {
            "has_exif": bool(original.info.get("exif")),
            "has_icc": bool(original.info.get("icc_profile")),
            "software": str(original.info.get("Software", ""))[:200],
        }
        if source_format == "JPEG":
            table = tuple(
                tuple(original.quantization[k]) for k in sorted(original.quantization)
            )
            metadata.update(
                jpeg_table_hash=hashlib.sha256(repr(table).encode()).hexdigest(),
                ijg_quality_matches=quality_tables.get(table, []),
                jpeg_subsampling=JpegImagePlugin.get_sampling(original),
                progressive=bool(
                    original.info.get("progressive") or original.info.get("progression")
                ),
            )
        if "A" in original.getbands():
            alpha = np.asarray(original.getchannel("A"))
            metadata["nonopaque_fraction"] = float((alpha != 255).mean())
        image = canonical_image(original)
    pixels = np.asarray(image)
    width, height = image.size
    native_border = border_features(pixels)
    views = ImageViews(128, 128, 1, 17, geometry=geometry, border_trim=border_trim)(
        image, record["sample_id"]
    )
    global_pixels = views["global"].permute(1, 2, 0).numpy()
    padding_color = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    padding_fraction = float((global_pixels == padding_color).all(axis=2).mean())
    global_border = border_features(global_pixels * 255)
    grid = None
    if views["local_mask"][0]:
        x, y, w, h = views["crop_boxes"][0].tolist()
        grid = jpeg_grid_features(pixels[y : y + h, x : x + w])
    resized = (
        max(1, round(width * 128 / max(width, height))),
        max(1, round(height * 128 / max(width, height))),
    )
    expected_padding = (
        1 - resized[0] * resized[1] / (128 * 128) if geometry == "letterbox" else 0
    )
    if padding_fraction != expected_padding:
        raise AssertionError(f"Padding measurement mismatch: {record['sample_id']}")
    return {
        "sample_id": record["sample_id"],
        "split": record["split"],
        "label": record["label"],
        "family": record.get("generator_family") or "Real",
        "width": width,
        "height": height,
        "format": source_format,
        "mode": source_mode,
        "file_bytes": path.stat().st_size,
        "square": width == height,
        "padding_fraction": padding_fraction,
        "resize_scale": 128 / max(views["source_crop_box"][2:].tolist()),
        "source_crop_box": views["source_crop_box"].tolist(),
        "added_jpeg_passes": record.get("added_jpeg_passes", 0),
        "jpeg_history": record.get("jpeg_history", "unknown_prior"),
        "local_valid": bool(views["local_mask"][0]),
        "local_equals_global": bool(
            views["local_mask"][0] and torch.equal(views["local"][0], views["global"])
        ),
        "native_border": native_border,
        "global_border": global_border,
        "jpeg_grid": grid,
        "metadata": metadata,
    }


def metrics(labels, scores):
    return {
        "n": len(labels),
        "auroc": float(roc_auc_score(labels, scores)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, np.asarray(scores) >= 0.5)
        ),
        "accuracy": float(accuracy_score(labels, np.asarray(scores) >= 0.5)),
    }


def classify(rows, feature, valid=lambda r: True):
    train = [r for r in rows if r["split"] == "train" and valid(r)]
    validation = [r for r in rows if r["split"] == "val_id" and valid(r)]
    classifier = DecisionTreeClassifier(
        max_depth=3, min_samples_leaf=25, random_state=17
    )
    classifier.fit([feature(r) for r in train], [r["label"] for r in train])
    scores = classifier.predict_proba([feature(r) for r in validation])[:, 1]
    result = metrics([r["label"] for r in validation], scores)
    result["train_n"] = len(train)
    result["feature_importances"] = classifier.feature_importances_.tolist()
    return result


def summarize(rows):
    summary = {"count": len(rows), "families": {}, "baselines": {}}
    for family in sorted({r["family"] for r in rows}):
        items = [r for r in rows if r["family"] == family]
        summary["families"][family] = {
            "n": len(items),
            "splits": dict(Counter(r["split"] for r in items)),
            "sizes": dict(
                Counter(f"{r['width']}x{r['height']}" for r in items).most_common(12)
            ),
            "formats": dict(Counter(r["format"] for r in items)),
            "modes": dict(Counter(r["mode"] for r in items)),
            "square": sum(r["square"] for r in items),
            "has_padding": sum(r["padding_fraction"] > 0 for r in items),
            "padding_fraction_mean": float(
                np.mean([r["padding_fraction"] for r in items])
            ),
            "local_invalid": sum(not r["local_valid"] for r in items),
            "local_equals_global": sum(r["local_equals_global"] for r in items),
            "nonopaque_images": sum(
                r["metadata"].get("nonopaque_fraction", 0) > 0 for r in items
            ),
            "top_and_left_exact_black": sum(
                r["native_border"]["top_zero_depth"] > 0
                and r["native_border"]["left_zero_depth"] > 0
                for r in items
            ),
            "native_black_depths": dict(
                Counter(
                    str(
                        [
                            r["native_border"][f"{edge}_zero_depth"]
                            for edge in ("top", "bottom", "left", "right")
                        ]
                    )
                    for r in items
                ).most_common(10)
            ),
            "global_top_left_dark_fraction_median": [
                float(
                    np.median(
                        [r["global_border"][f"{edge}_dark_fraction"] for r in items]
                    )
                )
                for edge in ("top", "left")
            ],
            "has_exif": sum(r["metadata"]["has_exif"] for r in items),
            "has_icc": sum(r["metadata"]["has_icc"] for r in items),
            "software": dict(Counter(r["metadata"]["software"] for r in items)),
        }
    validation = [r for r in rows if r["split"] == "val_id"]
    summary["baselines"]["padding_rule_fake_if_no_padding"] = metrics(
        [r["label"] for r in validation],
        [float(r["padding_fraction"] == 0) for r in validation],
    )
    summary["baselines"]["file_format_header_only"] = metrics(
        [r["label"] for r in validation],
        [float(r["format"] == "PNG") for r in validation],
    )
    summary["baselines"]["geometry_metadata_tree"] = classify(
        rows,
        lambda r: [
            r["width"],
            r["height"],
            r["width"] / r["height"],
            r["padding_fraction"],
            r["resize_scale"],
        ],
    )
    border_keys = sorted(rows[0]["global_border"])
    summary["baselines"]["global_border_pixels_tree"] = classify(
        rows, lambda r: [r["global_border"][k] for k in border_keys]
    )
    summary["baselines"]["global_border_pixels_tree"]["features"] = border_keys
    grid_keys = sorted(next(r["jpeg_grid"] for r in rows if r["jpeg_grid"]))
    summary["baselines"]["native_patch_grid_proxies_tree"] = classify(
        rows,
        lambda r: [r["jpeg_grid"][k] for k in grid_keys],
        valid=lambda r: r["local_valid"],
    )
    summary["baselines"]["native_patch_grid_proxies_tree"]["features"] = grid_keys
    summary["baselines"]["native_patch_grid_proxies_tree"][
        "interpretation"
    ] = "8-pixel periodicity/gradient proxies can also reflect texture; this is not a causal JPEG or double-JPEG detector."
    jpeg = [r for r in rows if r["format"] == "JPEG"]
    summary["jpeg"] = {
        "n": len(jpeg),
        "distinct_quantization_tables": len(
            {r["metadata"]["jpeg_table_hash"] for r in jpeg}
        ),
        "subsampling": dict(
            Counter(str(r["metadata"]["jpeg_subsampling"]) for r in jpeg)
        ),
        "ijg_quality_matches": dict(
            Counter(
                str(r["metadata"]["ijg_quality_matches"]) for r in jpeg
            ).most_common(20)
        ),
        "progressive": sum(r["metadata"]["progressive"] for r in jpeg),
        "interpretation": "Header tables describe the final JPEG encode; they do not establish the number of previous encodes. PNG containers do not prove JPEG-free history.",
    }
    summary["method"] = {
        "global_size": 128,
        "local_size": 128,
        "border_depth_cap": 16,
        "near_black_threshold": 8,
        "near_black_row_coverage": 0.995,
        "tree_max_depth": 3,
        "tree_min_samples_leaf": 25,
        "tree_fit_split": "train",
        "tree_score_split": "val_id",
        "caution": "Measures available shortcuts, not reliance of a trained production detector. Validation is used for diagnosis and is not an independent final test.",
    }
    return summary


def adm_border_ablation(records, root, workers):
    """Isolate the border cue among three families with identical source size.

    The ablation replaces the first row/column with adjacent pixels for every image,
    without changing size or resize phase. It is diagnostic, not a training change.
    """
    selected = [
        r for r in records if r.get("generator_family") in {"ADM", "GLIDE", "VQDM"}
    ]

    def edge_deficits(image):
        pixels = np.asarray(image.resize((128, 128), Image.Resampling.BILINEAR)).astype(
            np.float32
        )
        top_inner, left_inner = float(pixels[1:3].mean()), float(pixels[:, 1:3].mean())
        return [
            (top_inner - float(pixels[0].mean())) / (top_inner + 1),
            (left_inner - float(pixels[:, 0].mean())) / (left_inner + 1),
        ]

    def inspect(record):
        path = Path(record["path"])
        with Image.open(path if path.is_absolute() else root / path) as original:
            image = canonical_image(original)
        if image.size != (256, 256):
            raise ValueError("ADM comparison requires matched 256x256 inputs")
        original_features = edge_deficits(image)
        pixels = np.array(image, copy=True)
        pixels[0] = pixels[1]
        pixels[:, 0] = pixels[:, 1]
        ablated_features = edge_deficits(Image.fromarray(pixels))
        cropped_features = {
            margin: edge_deficits(
                image.crop((margin, margin, 256 - margin, 256 - margin))
            )
            for margin in (1, 2, 4, 8, 16)
        }
        return (
            record["split"],
            int(record["generator_family"] == "ADM"),
            original_features,
            ablated_features,
            cropped_features,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(inspect, selected))
    train, val = [[r for r in rows if r[0] == split] for split in ("train", "val_id")]
    labels = [r[1] for r in val]
    classifier = DecisionTreeClassifier(
        max_depth=2, min_samples_leaf=25, random_state=17
    )
    classifier.fit([r[2] for r in train], [r[1] for r in train])
    original_result = metrics(
        labels, classifier.predict_proba([r[2] for r in val])[:, 1]
    )
    ablated_result = metrics(
        labels, classifier.predict_proba([r[3] for r in val])[:, 1]
    )
    crop_results = {
        margin: {
            "clean_train_cropped_val": metrics(
                labels, classifier.predict_proba([r[4][margin] for r in val])[:, 1]
            )
        }
        for margin in (1, 2, 4, 8, 16)
    }
    for margin in (1, 2, 4, 8, 16):
        cropped_classifier = DecisionTreeClassifier(
            max_depth=2, min_samples_leaf=25, random_state=17
        )
        cropped_classifier.fit([r[4][margin] for r in train], [r[1] for r in train])
        crop_results[margin]["cropped_train_cropped_val"] = metrics(
            labels, cropped_classifier.predict_proba([r[4][margin] for r in val])[:, 1]
        )
    classifier.fit([r[3] for r in train], [r[1] for r in train])
    retrained_result = metrics(
        labels, classifier.predict_proba([r[3] for r in val])[:, 1]
    )
    return {
        "task": "ADM vs GLIDE/VQDM; all are square 256x256 inputs resized to 128x128; source codec follows the manifest",
        "train_n": len(train),
        "validation_n": len(val),
        "features": [
            "top-row darkness relative to rows 1:3",
            "left-column darkness relative to columns 1:3",
        ],
        "clean_train_clean_val": original_result,
        "clean_train_ablated_val": ablated_result,
        "ablated_train_ablated_val": retrained_result,
        "uniform_crop_margins": crop_results,
        "crop_ablation": "Crop the same 1, 2, 4, 8, or 16 native pixels from all four sides of every 256x256 image, then resize to 128x128. These matched-size controls do not test BigGAN eligibility.",
        "ablation": "For every image regardless of label, replace first row and column by adjacent pixels, then resize. No dimensions change.",
        "interpretation": "Tests an ADM source-border shortcut in a two-feature classifier, not reliance of the production CNN.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/tiny-genimage/samples.jsonl")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/tiny-genimage-shortcut-audit")
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--adm-ablation", action="store_true")
    parser.add_argument(
        "--geometry", choices=("shared_square", "letterbox"), default="shared_square"
    )
    parser.add_argument("--border-trim", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    torch.set_num_threads(1)
    ImageViews(128, 128, 1, 17, geometry=args.geometry, border_trim=args.border_trim)
    args.output.mkdir(parents=True, exist_ok=True)
    feature_path = args.output / "features.jsonl"
    audit_config = {
        "manifest_sha256": file_digest(args.manifest),
        "geometry": args.geometry,
        "border_trim": args.border_trim,
    }
    config_path = args.output / "audit-config.json"
    if args.summarize_only:
        if json.loads(config_path.read_text()) != audit_config:
            raise ValueError("Cached features have different preprocessing or manifest")
        rows = [json.loads(line) for line in feature_path.open()]
    else:
        if feature_path.exists():
            raise FileExistsError(
                f"Audit exists: {feature_path}; use --summarize-only or a new --output"
            )
        records = [json.loads(line) for line in args.manifest.open()]
        rows = []
        inspect = partial(
            inspect_record,
            root=args.manifest.resolve().parent,
            quality_tables=jpeg_quality_tables(),
            geometry=args.geometry,
            border_trim=args.border_trim,
        )
        temporary = feature_path.with_suffix(".jsonl.partial")
        with ThreadPoolExecutor(max_workers=args.workers) as pool, temporary.open(
            "w"
        ) as stream:
            for index, row in enumerate(pool.map(inspect, records), 1):
                rows.append(row)
                stream.write(json.dumps(row) + "\n")
                if index % 1000 == 0:
                    stream.flush()
                    print(f"Audited {index}/{len(records)}", flush=True)
        temporary.replace(feature_path)
        config_path.write_text(json.dumps(audit_config, indent=2) + "\n")
    summary = summarize(rows)
    summary["method"].update(geometry=args.geometry, border_trim=args.border_trim)
    summary["manifest_sha256"] = file_digest(args.manifest)
    summary["audit_script_sha256"] = file_digest(__file__)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if args.adm_ablation:
        records = [json.loads(line) for line in args.manifest.open()]
        result = adm_border_ablation(
            records, args.manifest.resolve().parent, args.workers
        )
        (args.output / "adm-border-ablation.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
