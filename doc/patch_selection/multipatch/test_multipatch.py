"""Synthetic geometry, selection, pooling and paired-bootstrap regression checks."""

import unittest

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch
from omegaconf import OmegaConf

from doc.patch_selection.holdout.run import choose
from src.model.model import build_model
from .analyze import bootstrap_auc, rates
from .evaluate import grid, select, overlap, assemble, predict, METHODS


class PatchTests(unittest.TestCase):
    def test_previous_selector(self):
        rng = np.random.default_rng(1)
        for side in [128, 134, 160, 252, 319, 508]:
            img = Image.fromarray(
                rng.integers(0, 256, (side + 4, side + 70, 3), dtype=np.uint8)
            )
            source = [33, 2, side, side]
            d = (side - 128) // 2
            center = [33 + d, 2 + d, 128, 128]
            coords, h = grid(img, source, center)
            selected = select(coords, h, "image1")
            count, prev = choose(img, "image1", source, center)
            self.assertEqual(count, len(coords))
            for key, old in (("high", "max_entropy"), ("center", "center")):
                j = selected[key][0]
                self.assertEqual(tuple(coords[j]), prev[old]["xy"])
                self.assertAlmostEqual(h[j], prev[old]["entropy"])
            self.assertTrue(np.all((coords - coords[0]) % 8 == 0))
            self.assertEqual(selected, select(coords, h, "image1"))
            for ids in selected.values():
                self.assertEqual(len(ids), len(set(ids)))
                if side in (128, 134):
                    self.assertEqual(ids, [0])

    def test_overlap_and_spacing(self):
        pts = np.array([[0, 0], [64, 0], [128, 0], [64, 64]])
        np.testing.assert_allclose(overlap(pts)[0], [1, 0.5, 0, 0.25])
        picks = select(pts, np.array([7.0, 6.99, 6.8, 6.6]), "abc")
        self.assertEqual(picks["top_2"], [0, 1])
        self.assertEqual(picks["diverse_2"], [0, 2])
        self.assertEqual(picks["center_high"], [0])
        self.assertEqual(picks["center_best"], [0, 1])
        self.assertEqual(picks["center_best_random"][:2], [0, 1])
        self.assertEqual(len(picks["center_best_random"]), 3)
        self.assertEqual(picks["center_diverse_2"], [0, 1, 2])
        self.assertEqual(len(picks["diverse_8"]), 4)
        for mode in ("diverse", "top", "random"):
            self.assertEqual(picks[mode + "_2"], picks[mode + "_4"][:2])

    def test_equal_entropy_and_fixed_center(self):
        coords = np.array([[0, 0], [0, 32], [0, 128], [0, 256]])
        x = select(coords, np.array([1.0, 7.0, 7.0, 4.0]), "a")
        self.assertEqual(x["center_high"], [0, 1])
        self.assertEqual(x["top_2"], [1, 2])
        self.assertEqual(x["center_top_2"], [0, 1, 2])
        self.assertEqual(x["center_diverse_3"][:3], x["center_diverse_2"])

    def test_mixed_grid_inference(self):
        torch.set_num_threads(1)
        cfg = OmegaConf.create(
            {
                "model": OmegaConf.load("configs/model/dual_resolution.yaml"),
                "spectral": {"objective": "none"},
            }
        )
        model = build_model(cfg, download_weights=False).eval()
        items = []
        for n in (9, 1, 3):
            rng = np.random.default_rng(n)
            coords = np.column_stack((np.arange(n) * 32, np.zeros(n)))
            chosen = select(coords, rng.random(n), str(n))
            w = np.zeros((len(METHODS), n), np.float32)
            for j, key in enumerate(METHODS):
                w[j, chosen[key]] = 1 / len(chosen[key])
            items.append(
                (
                    dict(selected=chosen),
                    torch.rand(3, 128, 128),
                    rng.integers(0, 256, (n, 128, 128, 3), dtype=np.uint8),
                    w,
                )
            )
        mixed = predict(model, assemble(items, "cpu"), True)
        for i, item in enumerate(items):
            alone = predict(model, assemble([item], "cpu"))[0]
            np.testing.assert_allclose(mixed[i], alone, atol=1e-6)
        np.testing.assert_allclose(mixed[1], [mixed[1][0]] * len(METHODS), atol=1e-6)

    def test_resampling_ties_and_varying_thresholds(self):
        rng = np.random.default_rng(5)
        a, b = rng.integers(0, 6, size=(2, 70))
        x, y = rng.integers(0, 70, size=(2, 20, 70))
        w, v = [np.array([np.bincount(i, minlength=70) for i in t]) for t in (x, y)]
        expected = [
            roc_auc_score(np.repeat([0, 1], 70), np.r_[a[i], b[j]])
            for i, j in zip(x, y)
        ]
        np.testing.assert_allclose(bootstrap_auc(a, b, w, v), expected)
        threshold = rng.random(20) * 5
        fixed, redrawn = rates(a, w, 2, threshold)
        np.testing.assert_allclose(fixed, (a[x] >= 2).mean(axis=1))
        np.testing.assert_allclose(redrawn, (a[x] >= threshold[:, None]).mean(axis=1))


if __name__ == "__main__":
    unittest.main()
