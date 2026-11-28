import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

from scripts.experiments import merge, subset
from src.data.dataset import augment_image
from src.data.perturb import MEAN_RGB, apply_operation, perturb_manifest
from src.data.views import ImageViews
from src.interpret import analyse, corrupt, select
from src.interpret_layers import analyse_layers
from src.suite import bootstrap, calibrated_summary, threshold_at_fpr, threshold_balanced
from src.training import detection_loss, learning_rate
from tests.test_detection import configuration
from src.model.model import build_model


def noise_image(size=64, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8))


class ModelAndTrainingTests(unittest.TestCase):
    def test_local_only_model_gradients_and_fallback(self):
        cfg = configuration("model=local_only")
        model = build_model(cfg)
        batch = {
            "local": torch.rand(3, 1, 3, 32, 32),
            "local_mask": torch.tensor([[True], [True], [False]]),
            "target": torch.tensor([0, 1, 1]),
            "loss_weight": torch.ones(3),
        }
        output = model(batch)
        self.assertEqual(output["logits"].shape, (3, 2))
        torch.testing.assert_close(output["logits"][2], torch.zeros(2))
        detection_loss(output, batch, cfg.loss).backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_cosine_schedule(self):
        cfg = configuration("optimizer.schedule=cosine", "epochs=4")
        values = [learning_rate(cfg, epoch) for epoch in range(4)]
        self.assertAlmostEqual(values[0], cfg.optimizer.lr)
        self.assertTrue(all(a > b for a, b in zip(values, values[1:])))
        self.assertEqual(learning_rate(configuration(), 3), configuration().optimizer.lr)

    def test_augmentation_is_deterministic(self):
        settings = OmegaConf.create(
            {"probability": 1.0, "blur_sigma": [1.0, 2.0], "jpeg_quality": [30, 40]}
        )
        image = noise_image()
        first = np.asarray(augment_image(image, settings, "17:0:a"))
        second = np.asarray(augment_image(image, settings, "17:0:a"))
        other = np.asarray(augment_image(image, settings, "17:1:a"))
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, other))
        self.assertFalse(np.array_equal(first, np.asarray(image)))


class PerturbationTests(unittest.TestCase):
    def test_operations_keep_size_and_change_pixels(self):
        image = noise_image()
        for operation in (
            "jpeg:50", "resample:0.75", "blur:1", "lowpass:0.125", "highpass:0.125",
            "shuffle:16", "border_gray:8", "border_reflect:8",
        ):
            result = apply_operation(image, operation, "x")
            self.assertEqual(result.size, image.size, operation)
            self.assertFalse(np.array_equal(np.asarray(result), np.asarray(image)), operation)
        self.assertEqual(apply_operation(image, "crop:32", "x").size, (32, 32))
        shuffled = np.asarray(apply_operation(image, "shuffle:16", "x"))
        self.assertEqual(sorted(shuffled.ravel()), sorted(np.asarray(image).ravel()))
        border = np.asarray(apply_operation(image, "border_gray:8", "x"))
        np.testing.assert_array_equal(border[8:-8, 8:-8], np.asarray(image)[8:-8, 8:-8])

    def test_perturb_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lines = []
            for index, label in enumerate((0, 1)):
                noise_image(seed=index).save(root / f"{index}.png")
                record = {"path": f"{index}.png", "label": label, "split": "test_id",
                          "group_id": f"g{index}", "source_domain": "d"}
                if label:
                    record["generator_family"] = "toy"
                lines.append(json.dumps(record))
            (root / "samples.jsonl").write_text("\n".join(lines) + "\n")
            count = perturb_manifest(root / "samples.jsonl", "test_id", root / "out", ["jpeg:75"])
            self.assertEqual(count, 2)
            written = [json.loads(l) for l in (root / "out" / "samples.jsonl").read_text().splitlines()]
            self.assertEqual([r["perturbation"] for r in written], [["jpeg:75"]] * 2)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.records = [
            {"target": t, "score": float(s), "generator_family": "g" if t else "real"}
            for t in (0, 1) for s in rng.normal(0.3 + 0.4 * t, 0.1, 200)
        ]

    def test_thresholds(self):
        threshold = threshold_at_fpr(self.records, 0.05)
        real = np.array([r["score"] for r in self.records if r["target"] == 0])
        self.assertLessEqual((real >= threshold).mean(), 0.05)
        self.assertGreater((real >= threshold).mean(), 0.03)
        self.assertTrue(0.35 < threshold_balanced(self.records) < 0.65)

    def test_bootstrap_and_summary(self):
        low, high = bootstrap(self.records, lambda r: np.mean([x["score"] for x in r]), 200)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)
        summary = calibrated_summary(self.records, self.records, samples=50)
        self.assertLessEqual(summary["auroc_ci"][0], summary["auroc"])
        self.assertLessEqual(summary["val_fpr5_threshold"]["fpr"], 0.05)


class ManifestToolTests(unittest.TestCase):
    def test_subset_and_merge(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("a", "b"):
                (root / name).mkdir()
                lines = []
                for i in range(6):
                    split = "train" if i < 4 else "val_id"
                    for label in (0, 1):
                        record = {"path": f"{i}_{label}.png", "label": label, "split": split,
                                  "group_id": f"{name}{i}{label}", "source_domain": "d",
                                  # Real images 0 and 4 exist in both sources.
                                  "source_member": f"x/{'shared' if i in (0, 4) else name}{i}_{label}.JPEG"}
                        lines.append(json.dumps(record))
                        # Image 1 of "b" has the same bytes as image 1 of "a" under
                        # another name (ImageNet contains such duplicates).
                        owner = "a" if i == 1 else name
                        (root / name / record["path"]).write_bytes(f"{owner}{i}_{label}".encode())
                (root / name / "samples.jsonl").write_text("\n".join(lines) + "\n")
            counts = subset(root / "a" / "samples.jsonl", 2, root / "a" / "small.jsonl")
            self.assertEqual(counts, {0: 2, 1: 2})
            small = (root / "a" / "small.jsonl").read_text().splitlines()
            self.assertEqual(len(small), 8)  # 2+2 train, 2+2 validation
            counts = merge(root / "joint.jsonl", [f"{root / n / 'samples.jsonl'}:4:2" for n in ("a", "b")])
            self.assertEqual(counts["skipped_duplicate_real"], 2)
            self.assertEqual(counts["skipped_duplicate_content"], 2)
            merged = [json.loads(l) for l in (root / "joint.jsonl").read_text().splitlines()]
            self.assertTrue(all(Path(r["path"]).is_absolute() for r in merged))
            real = [Path(r["source_member"]).name for r in merged if r["label"] == 0]
            self.assertEqual(len(real), len(set(real)))
            contents = [Path(r["path"]).read_bytes() for r in merged]
            self.assertEqual(len(contents), len(set(contents)))


class InterpretTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = configuration("model=dual_resolution")
        self.model = build_model(self.cfg).eval()
        self.views = ImageViews(32, 32, 1, 17)

    def test_forward_equals_heads_of_branch_features(self):
        items = [self.views(noise_image(48, seed=s), str(s)) for s in range(3)]
        batch = {k: torch.stack([item[k] for item in items]) for k in items[0]}
        with torch.no_grad():
            direct = self.model(batch)
            split = self.model.heads(*self.model.branch_features(batch))
        for key in ("logits", "global_logits", "local_logits"):
            torch.testing.assert_close(direct[key], split[key], rtol=0, atol=0)

    def test_region_corruptions(self):
        image = noise_image(64)
        original = np.asarray(image)
        inside = np.zeros((64, 64), dtype=bool)
        inside[16:48, 16:48] = True  # centre 32 px crop of a 64 px image
        for region, changed_where in (("centre", inside), ("outside", ~inside)):
            result = np.asarray(corrupt(image, f"blur:2@{region}", self.views, "x"))
            changed = (result != original).any(axis=2)
            self.assertFalse(changed[~changed_where].any(), region)
            self.assertTrue(changed[changed_where].mean() > 0.9, region)
        gray = np.asarray(corrupt(image, "gray@centre", self.views, "x"))
        self.assertTrue((gray[inside] == MEAN_RGB).all())
        with self.assertRaises(ValueError):
            corrupt(image, "blur:1@corner", self.views, "x")

    def test_analyse_patching_identities(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lines = []
            for index in range(8):
                label = index % 2
                noise_image(48, seed=index).save(root / f"{index}.png")
                record = {"path": f"{index}.png", "label": label, "split": "test_id",
                          "group_id": f"g{index}", "source_domain": "d"}
                if label:
                    record["generator_family"] = "toy"
                lines.append(json.dumps(record))
            (root / "samples.jsonl").write_text("\n".join(lines) + "\n")
            records = select(root / "samples.jsonl", "test_id")
            result = analyse(self.model, self.cfg, records, ["blur:1", "blur:1@outside"],
                             batch_size=4, workers=0)
        self.assertEqual(result["images"], {"real": 4, "ai": 4})
        self.assertEqual(set(result["ablation"]), {
            "full", "global_head_only", "local_head_only",
            "zero_global", "zero_local", "mean_global", "mean_local"})
        self.assertEqual(result["swap"]["pairs"], 4)
        outside = result["patching"]["blur:1@outside"]
        # The local crop is untouched, so only the global branch can change ...
        self.assertEqual(outside["feature_change"]["local"], 0.0)
        self.assertGreater(outside["feature_change"]["global"], 0.0)
        # ... and patching the global branch restores the clean run exactly.
        for label in ("real", "ai"):
            self.assertAlmostEqual(outside["recovery"]["global"][label], 1.0, places=4)
            self.assertAlmostEqual(outside["recovery"]["local"][label], 0.0, places=4)
            self.assertAlmostEqual(outside["damage"]["global"][label], 1.0, places=4)
        full = result["patching"]["blur:1"]
        self.assertGreater(full["feature_change"]["local"], 0.0)
        self.assertEqual(full["metrics"]["clean"], result["patching"]["blur:1@outside"]["metrics"]["clean"])

    def test_layer_patching_identities(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lines = []
            for index in range(8):
                label = index % 2
                noise_image(48, seed=index).save(root / f"{index}.png")
                record = {"path": f"{index}.png", "label": label, "split": "test_id",
                          "group_id": f"g{index}", "source_domain": "d"}
                if label:
                    record["generator_family"] = "toy"
                lines.append(json.dumps(record))
            (root / "samples.jsonl").write_text("\n".join(lines) + "\n")
            records = select(root / "samples.jsonl", "test_id")
            result = analyse_layers(self.model, self.cfg, records, "blur:2", grid=2,
                                    top_k=(1, 16), batch_size=4, workers=0)
        patches = result["patches"]
        # Restoring a whole layer restores the whole local branch, at every depth.
        for layer in ("stem", "block1", "block2", "block3", "final"):
            self.assertAlmostEqual(patches[f"full/{layer}"]["pooled"], 1.0, places=4, msg=layer)
        self.assertEqual(sum(k.startswith("channel/stem/") for k in patches), 16)
        self.assertEqual(sum(k.startswith("cell/block2/") for k in patches), 4)
        self.assertIn("path/block3/skip", patches)
        self.assertNotIn("channel/final/0", patches)
        # All 16 channels of the 16-channel stem = the whole layer.
        self.assertAlmostEqual(result["top_k"]["top/stem/16"]["pooled"], 1.0, places=4)
        self.assertEqual(sorted(result["channel_ranking"]["stem"]), list(range(16)))
        for branch in ("local", "global"):
            self.assertGreater(result["divergence"][branch]["stem"]["relative_change"], 0.0)
        self.assertEqual(len(result["divergence"]["local"]["block3"]["per_channel"]), 64)


if __name__ == "__main__":
    unittest.main()
