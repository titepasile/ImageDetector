import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
from PIL import Image, JpegImagePlugin
import torch

from src.data.compression_matched import prepare_matched
from src.data.dataset import file_digest, read_manifest
from src.data.jpeg import quantization_key, standard_tables
from src.data.views import ImageViews, image_tensor, view_policy
from src.training import load_reference


class SharedSquareTests(unittest.TestCase):
    def test_both_views_share_square_and_local_pixels_remain_native(self):
        image = Image.fromarray(
            np.random.default_rng(1).integers(0, 256, (180, 300, 3), dtype=np.uint8)
        )
        views = ImageViews(128, 128, 4, 17, geometry="shared_square", border_trim=2)
        result = views(image, "real")
        self.assertEqual(result["source_crop_box"].tolist(), [62, 2, 176, 176])
        square = image.crop((62, 2, 238, 178))
        torch.testing.assert_close(
            result["global"],
            image_tensor(square.resize((128, 128), Image.Resampling.BILINEAR)),
            rtol=0,
            atol=0,
        )
        for local, box in zip(result["local"], result["crop_boxes"]):
            x, y, w, h = box.tolist()
            self.assertTrue(62 <= x <= 238 - w and 2 <= y <= 178 - h)
            torch.testing.assert_close(
                local, image_tensor(image.crop((x, y, x + w, y + h))), rtol=0, atol=0
            )
        padding = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        self.assertFalse((result["global"] == padding).all(dim=0).any())

    def test_dimension_rule_preserves_local_eligibility_and_removes_adm_edge(self):
        views = ImageViews(128, 128, 1, 17, geometry="shared_square", border_trim=2)
        for size in ((128, 128), (131, 200), (132, 180), (127, 250), (256, 256)):
            result = views(Image.new("RGB", size, "white"), str(size))
            self.assertEqual(bool(result["local_mask"][0]), min(size) >= 128)
            expected_side = min(size) - (4 if min(size) >= 132 else 0)
            self.assertEqual(
                result["source_crop_box"][2:].tolist(), [expected_side] * 2
            )
        pixels = np.full((256, 256, 3), 255, dtype=np.uint8)
        pixels[0] = 0
        pixels[:, 0] = 0
        adm = views(Image.fromarray(pixels), "ADM")
        self.assertEqual(adm["source_crop_box"].tolist(), [2, 2, 252, 252])
        self.assertTrue((adm["global"] == 1).all())
        biggan = views(Image.new("RGB", (128, 128), "green"), "BigGAN")
        torch.testing.assert_close(biggan["global"], biggan["local"][0], rtol=0, atol=0)

    def test_training_square_is_reproducible_and_changes_with_epoch(self):
        image = Image.new("RGB", (500, 250))
        views = ImageViews(
            128, 128, 4, 17, training=True, geometry="shared_square", border_trim=2
        )
        first = views(image, "sample")
        for key, value in first.items():
            torch.testing.assert_close(
                value, views(image, "sample")[key], rtol=0, atol=0
            )
        views.epoch = 1
        second = views(image, "sample")
        self.assertFalse(
            torch.equal(first["source_crop_box"], second["source_crop_box"])
        )
        sx, sy, sw, sh = second["source_crop_box"].tolist()
        for x, y, w, h in second["crop_boxes"].tolist():
            self.assertTrue(sx <= x <= sx + sw - w and sy <= y <= sy + sh - h)

    def test_old_checkpoint_policy_keeps_letterboxing(self):
        self.assertEqual(
            view_policy({"local_size": 128}),
            {"geometry": "letterbox", "border_trim": 0},
        )
        views = ImageViews(128, 128, 1, 17, **view_policy({}))
        result = views(Image.new("RGB", (256, 128), "white"), "old")
        padding = torch.tensor([0.485, 0.456, 0.406])
        torch.testing.assert_close(result["global"][:, 0, 0], padding, rtol=0, atol=0)
        self.assertEqual(result["source_crop_box"].tolist(), [0, 0, 256, 128])

    def test_reference_with_other_preprocessing_is_rejected(self):
        config = OmegaConf.create(
            {
                "pretrained_reference": "unused.pt",
                "spectral": {"objective": "flow"},
                "views": {
                    "local_size": 128,
                    "geometry": "shared_square",
                    "border_trim": 2,
                },
            }
        )
        state = {
            "task": "pretrain",
            "data_fingerprint": "same",
            "config": {"spectral": {"objective": "flow"}, "views": {"local_size": 128}},
        }
        with patch("src.training.load_checkpoint", return_value=state):
            with self.assertRaisesRegex(ValueError, "view preprocessing"):
                load_reference(SimpleNamespace(reference=object()), config, "same")


class CompressionMatchedTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.records = []
        for split in ("train", "val_id"):
            for family in ("Real", "A", "B"):
                for index in range(3 if family == "Real" else 2):
                    identity = f"{split}-{family}-{index}"
                    size = 32 if family == "B" else 40
                    pixels = np.random.default_rng(len(self.records)).integers(
                        0, 256, (size, size, 3), dtype=np.uint8
                    )
                    path = (
                        self.root / f"{identity}.{'jpg' if family == 'Real' else 'png'}"
                    )
                    Image.fromarray(pixels).save(path, quality=96, subsampling=0)
                    self.records.append(
                        dict(
                            path=path.name,
                            sample_id=identity,
                            group_id=identity,
                            split=split,
                            label=int(family != "Real"),
                            source_domain="fixture",
                            generator_family=None if family == "Real" else family,
                            sha256=file_digest(path),
                        )
                    )
        self.manifest = self.root / "samples.jsonl"
        self.manifest.write_text("".join(json.dumps(r) + "\n" for r in self.records))

    def test_balanced_matching_preserves_real_bytes_groups_splits_and_provenance(self):
        report = prepare_matched(self.manifest, self.root / "matched", local_size=32)
        records = read_manifest(self.root / "matched/samples.jsonl")
        self.assertEqual(report["images"], 8)
        originals = {r["sample_id"]: r for r in self.records}
        for r in records:
            original = originals[r["source_sample_id"]]
            self.assertEqual(
                (r["group_id"], r["split"]), (original["group_id"], original["split"])
            )
            self.assertEqual(r["source_sha256"], original["sha256"])
            self.assertEqual(r["added_jpeg_passes"], r["label"])
            self.assertEqual(r["jpeg_history"], "unknown_prior")
            with Image.open(r["path"]) as image:
                self.assertEqual(image.format, "JPEG")
                self.assertEqual(quantization_key(image), standard_tables(96))
                self.assertEqual(JpegImagePlugin.get_sampling(image), 0)
                with Image.open(self.root / original["path"]) as source:
                    self.assertEqual(image.size, source.size)
            if not r["label"]:
                self.assertEqual(
                    Path(r["path"]).read_bytes(),
                    (self.root / original["path"]).read_bytes(),
                )
            self.assertEqual(
                file_digest(self.root / original["path"]), original["sha256"]
            )
        prepare_matched(self.manifest, self.root / "second", local_size=32)
        second = read_manifest(self.root / "second/samples.jsonl")
        self.assertEqual(
            [(r["sample_id"], r["sha256"]) for r in records],
            [(r["sample_id"], r["sha256"]) for r in second],
        )
        with self.assertRaises(FileExistsError):
            prepare_matched(self.manifest, self.root / "matched", local_size=32)

    def test_source_tampering_and_group_leakage_fail_before_publishing(self):
        self.records[7]["group_id"] = self.records[0]["group_id"]
        self.manifest.write_text("".join(json.dumps(r) + "\n" for r in self.records))
        with self.assertRaisesRegex(ValueError, "leakage"):
            prepare_matched(self.manifest, self.root / "bad", local_size=32)
        self.assertFalse((self.root / "bad/samples.jsonl").exists())
        (self.root / self.records[0]["path"]).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "checksum"):
            prepare_matched(self.manifest, self.root / "bad", local_size=32)

    def test_codec_and_minimum_size_filters_are_applied_before_balancing(self):
        for split, size, quality, sampling in (
            ("train", 40, 95, 2),
            ("val_id", 32, 96, 0),
        ):
            record = next(
                r for r in self.records if r["split"] == split and not r["label"]
            )
            path = self.root / record["path"]
            Image.new("RGB", (size, size), "red").save(
                path, quality=quality, subsampling=sampling
            )
            record["sha256"] = file_digest(path)
        self.manifest.write_text("".join(json.dumps(r) + "\n" for r in self.records))
        report = prepare_matched(self.manifest, self.root / "filtered", local_size=32)
        self.assertEqual(
            report["rejected"],
            {"real_codec_mismatch": 1, "real_too_small_after_trim": 1},
        )
        self.assertEqual(report["images"], 8)


if __name__ == "__main__":
    unittest.main()
