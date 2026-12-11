from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from scripts.run_holdout import plan_commands, validate_protocol
from src.data.dataset import file_digest
from src.data.holdout import (
    PerceptualIndex,
    assign_splits,
    image_features,
    independent_records,
    write_json,
    write_manifest,
)
from src.holdout_evaluation import (
    group_bootstrap,
    matched_diagnostic,
    operating_metrics,
    read_predictions,
    select_threshold,
)


class HoldoutSplitTests(unittest.TestCase):
    def records(self):
        records = []
        for split in ("train", "val_id"):
            for family in (None, "A", "B", "Midjourney"):
                for i in range(14):
                    identity = f"{split}/{family}/{i}"
                    records.append(
                        dict(
                            sample_id=identity,
                            group_id=identity,
                            label=int(family is not None),
                            generator_family=family,
                            split=split,
                            source_domain=(
                                "tiny-genimage/real" if family is None else family
                            ),
                        )
                    )
        return records

    def test_family_and_source_groups_are_isolated_and_counts_are_fixed(self):
        partitions = assign_splits(self.records(), count=6, calibration_count=5)
        self.assertEqual(
            partitions,
            assign_splits(list(reversed(self.records())), count=6, calibration_count=5),
        )
        seen = set()
        for name, rows in partitions.items():
            ids = {r["group_id"] for r in rows}
            self.assertFalse(seen & ids)
            seen |= ids
            if name in ("development", "calibration"):
                self.assertTrue(
                    all(r["generator_family"] != "Midjourney" for r in rows)
                )
        self.assertEqual(len(partitions["real_id"]), 6)
        self.assertEqual(len(partitions["calibration"]), 5)
        self.assertEqual(
            Counter(r["generator_family"] for r in partitions["generated_id"]),
            {"A": 3, "B": 3},
        )
        self.assertTrue(all(r["label"] == 0 for r in partitions["calibration"]))
        self.assertTrue(
            all(
                r["split"] == r["sample_id"].split("/")[0]
                for r in partitions["development"]
            )
        )
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            assign_splits(self.records(), count=10, calibration_count=5)

    def test_perceptual_index_matches_bruteforce_including_four_bit_changes(self):
        rng = np.random.default_rng(21)
        values = [int.from_bytes(rng.bytes(8), "big") for _ in range(100)]
        values += [
            values[0] ^ sum(1 << p for p in positions)
            for positions in ((1,), (2, 17), (4, 21, 41), (6, 19, 37, 55))
        ]
        index = PerceptualIndex()
        for i, value in enumerate(values):
            phash = f"{value:016x}"
            expected = {
                str(j): (value ^ other).bit_count()
                for j, other in enumerate(values[:i])
                if (value ^ other).bit_count() <= 4
            }
            self.assertEqual(index.matches(phash), expected)
            index.add(phash, str(i))

    def test_pixel_duplicates_with_different_encoding_are_quarantined(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = Image.fromarray(
                np.random.default_rng(6).integers(0, 256, (40, 50, 3), dtype=np.uint8)
            )
            image.save(root / "a.png", compress_level=0)
            image.save(root / "b.png", compress_level=9)
            self.assertNotEqual(
                file_digest(root / "a.png"), file_digest(root / "b.png")
            )
            features = {
                name: image_features(root / f"{name}.png") for name in ("a", "b")
            }
            self.assertEqual(features["a"], features["b"])
            rows = [dict(sample_id=name, group_id=name) for name in features]
            independent, pairs = independent_records(rows, features)
            self.assertFalse(independent)
            self.assertEqual(len(pairs), 1)

    def test_combined_protocol_rejects_cross_manifest_group_leakage_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for i, split in enumerate(("train", "real_ood")):
                path = root / f"{i}.png"
                Image.new("RGB", (16, 16), (i * 100, 0, 0)).save(path)
                rows.append(
                    dict(
                        path=str(path),
                        sample_id=str(i),
                        group_id="same",
                        label=0,
                        split=split,
                        source_domain="fixture",
                    )
                )
            digest = write_manifest(root / "assignments.jsonl", rows)
            write_json(
                root / "protocol.json",
                dict(
                    schema_version=1,
                    heldout_family="Midjourney",
                    manifests={"assignments.jsonl": digest},
                ),
            )
            with self.assertRaisesRegex(ValueError, "leakage"):
                validate_protocol(root)
            (root / "assignments.jsonl").write_text("modified")
            with self.assertRaisesRegex(ValueError, "Frozen manifest"):
                validate_protocol(root)

    def test_plan_has_all_dependencies_and_tests_only_after_calibration(self):
        commands = plan_commands(Path("/data"), Path("/runs"), [17, 29, 43])
        self.assertEqual(
            Counter(c["stage"] for c in commands),
            {"train": 18, "calibrate": 12, "test": 12},
        )
        self.assertEqual(
            [c["stage"] for c in commands],
            ["train"] * 18 + ["calibrate"] * 12 + ["test"] * 12,
        )
        for c in commands[:18]:
            self.assertIn("data.manifest=/data/development.jsonl", c["argv"])
            self.assertFalse(any("test.jsonl" in arg for arg in c["argv"]))
        for seed in (17, 29, 43):
            for objective in ("reconstruction", "flow"):
                reference = next(
                    i
                    for i, c in enumerate(commands)
                    if c["name"] == f"seed-{seed}/reference-{objective}"
                )
                detector = next(
                    i
                    for i, c in enumerate(commands)
                    if c["name"] == f"seed-{seed}/{objective}"
                )
                self.assertLess(reference, detector)
                self.assertIn(
                    f"pretrained_reference=/runs/seed-{seed}/reference-{objective}/best.pt",
                    commands[detector]["argv"],
                )


class HoldoutMetricTests(unittest.TestCase):
    def record(self, i, score, target=0):
        return dict(
            sample_id=str(i),
            group_id=str(i),
            score=score,
            target=target,
            generator_family="A" if target else "real",
            source_domain="fixture",
        )

    def test_threshold_is_conservative_at_ties_and_at_probability_one(self):
        rows = [self.record(i, score) for i, score in enumerate([0.1, 0.2, 0.8, 0.8])]
        result = select_threshold(rows, target_fpr=0.25)
        self.assertGreater(result["threshold"], 0.8)
        self.assertEqual(result["calibration_fpr"], 0)
        rows = [self.record(i, score) for i, score in enumerate([0.1, 0.2, 0.8, 0.9])]
        result = select_threshold(rows, target_fpr=0.25)
        self.assertEqual(result["calibration_fpr"], 0.25)
        result = select_threshold([self.record(0, 1)], target_fpr=0)
        self.assertGreater(result["threshold"], 1)
        self.assertEqual(result["calibration_fpr"], 0)
        with self.assertRaisesRegex(ValueError, "real-only"):
            select_threshold([self.record(0, 0.5, target=1)])
        with self.assertRaisesRegex(ValueError, "independent"):
            select_threshold([self.record(0, 0.1), self.record(0, 0.2)])

    def test_operating_metrics_use_frozen_threshold_instead_of_point_five(self):
        records = [
            self.record(0, 0.6),
            self.record(1, 0.7),
            self.record(2, 0.8, 1),
            self.record(3, 0.9, 1),
        ]
        metrics = operating_metrics(records, 0.75)
        self.assertEqual(
            (metrics["fp"], metrics["tp"], metrics["tn"], metrics["fn"]), (0, 2, 2, 0)
        )
        self.assertEqual(metrics["balanced_accuracy"], 1)
        self.assertEqual(metrics["auroc"], 1)

    def test_paired_bootstrap_identical_models_have_zero_difference(self):
        rows = [self.record(i, i / 10, int(i >= 4)) for i in range(8)]
        runs = {
            (variant, seed): rows
            for variant in ("baseline", "dual")
            for seed in (17, 29)
        }
        result = group_bootstrap(runs, {key: 0.5 for key in runs}, repeats=20)
        for interval in result["paired_difference_vs_baseline_ci95"]["dual"].values():
            self.assertEqual(interval, [0, 0])

    def test_prediction_coverage_and_metadata_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            record = self.record(0, 0.5)
            manifest = [dict(record, label=0)]
            path.write_text(json.dumps(record) + "\n")
            self.assertEqual(read_predictions(path, manifest), [record])
            path.write_text(json.dumps(dict(record, group_id="wrong")) + "\n")
            with self.assertRaisesRegex(ValueError, "metadata"):
                read_predictions(path, manifest)
            path.write_text("")
            with self.assertRaisesRegex(ValueError, "exact frozen cohort"):
                read_predictions(path, manifest)

    def test_matching_reports_missing_support_and_selects_equal_classes(self):
        rows = [
            dict(
                self.record(i, i / 10, int(i >= 3)),
                codec="JPEG",
                jpeg_quality="96",
                jpeg_subsampling="4:4:4",
                native_resolution="512",
            )
            for i in range(5)
        ]
        result = matched_diagnostic(rows, 0.5)
        self.assertEqual(result["samples"], 4)
        self.assertEqual(result["metrics"]["prevalence"], 0.5)
        for row in rows[3:]:
            row["jpeg_quality"] = "75"
        result = matched_diagnostic(rows, 0.5)
        self.assertEqual(result["samples"], 0)
        self.assertIsNone(result["metrics"])


if __name__ == "__main__":
    unittest.main()
