"""Checks for masked blending, endpoint replay, selection and score comparisons."""

from types import SimpleNamespace
import unittest
import numpy as np
import torch
from torch import nn
from ..attention.train import predict, Pool
from ..rl.policy import fusion
from .evaluate import blend, choose
from .analyze import changes


class TestResidual(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.model = SimpleNamespace(
            fusion_head=nn.Sequential(
                nn.Linear(256, 32), nn.ReLU(), nn.Linear(32, 2)
            ).eval()
        )
        self.g = torch.randn(4, 128)
        self.local = torch.randn(4, 3, 128)
        self.valid = torch.arange(3)[None, :] < torch.tensor([1, 2, 3, 3])[:, None]
        self.x = torch.randn(4, 3, 262)
        self.head = Pool("attention")
        nn.init.normal_(self.head.score[-1].weight)
        self.w = self.head(self.x, self.valid)

    def mix(self, p):
        return blend(self.model, self.g, self.local, self.valid, self.w, p)

    def test_endpoints(self):
        for p, mod in [(0, None), (1, self.head)]:
            expected = predict(self.model, self.g, self.local, self.valid, self.x, mod)
            torch.testing.assert_close(self.mix(p), expected, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            self.mix(1.1)

    def test_pre_fusion_and_masks(self):
        z, w = self.mix(0.5)
        self.assertTrue((w[~self.valid] == 0).all())
        torch.testing.assert_close(w.sum(1), torch.ones(4))
        self.assertEqual(float(w[0, 0].detach()), 1.0)
        self.assertTrue((w[2:] >= 1 / 6).all() and (w[2:] <= 2 / 3).all())
        means = torch.stack(
            [loc[mask].mean(0) for loc, mask in zip(self.local, self.valid)]
        )
        learned = (self.local * self.w[:, :, None]).sum(1)
        torch.testing.assert_close(z, fusion(self.model, self.g, (means + learned) / 2))
        self.assertFalse(torch.allclose(z, (self.mix(0)[0] + self.mix(1)[0]) / 2))

    def test_selection(self):
        self.assertEqual(choose({0: 0.6, 30: 0.75, 50: 0.77, 90: 0.81, 100: 0.8}), 50)
        self.assertEqual(choose({0: 0.6, 50: 0.8, 100: 0.59}), 0)
        self.assertEqual(choose({0: 0.6, 50: 0.6, 100: 0.6}), 0)

    def test_generated_transitions(self):
        x, y = np.array([0.6, 0.4, 0.005, 0.3, 0.1]), np.array(
            [0.1, 0.6, 0.2, 0.005, 0.6]
        )
        raw = {f"{s}-{k}": v for k, v in [("a", x), ("b", y)] for s in (17, 29, 43)}
        r = changes(raw, dict.fromkeys(raw, 0.5), np.arange(4), "a", "b")
        self.assertEqual(
            r["17"], dict(gained=1, lost=1, new_below=1, recovered_from_below=1)
        )


if __name__ == "__main__":
    unittest.main()
