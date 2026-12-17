"""Pooling invariants and gradient isolation on mixed-size grids."""

from types import SimpleNamespace
import unittest

import torch
from torch import nn
from .features import pack
from .train import inputs, Pool, predict


class TestAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(917)
        torch.set_num_threads(1)
        self.model = SimpleNamespace(
            global_head=nn.Linear(128, 2),
            local_head=nn.Linear(128, 2),
            fusion_head=nn.Linear(256, 2),
        )
        for layer in vars(self.model).values():
            layer.eval().requires_grad_(False)
        self.g = torch.randn(5, 128)
        self.local = torch.randn(5, 3, 128)
        self.valid = torch.arange(3)[None, :] < torch.tensor([1, 2, 3, 3, 3])[:, None]
        self.meta = torch.rand(5, 3, 3)
        self.x = inputs(self.model, self.g, self.local, self.meta)

    def run_head(self, head):
        return predict(self.model, self.g, self.local, self.valid, self.x, head)

    def test_initial_and_masked(self):
        baseline = self.run_head(None)
        for name in ("attention", "content", "static"):
            head = Pool(name)
            z, w = self.run_head(head)
            torch.testing.assert_close(z, baseline[0])
            torch.testing.assert_close(w, baseline[1])
            self.assertTrue((w[~self.valid] == 0).all())
            torch.testing.assert_close(w.sum(1), torch.ones(5))
            self.assertEqual(w[0, 0].item(), 1.0)

    def test_permutation_and_padding(self):
        head = Pool("attention")
        nn.init.normal_(head.score[-1].weight)
        z, w = self.run_head(head)
        ids = [2, 0, 1]
        local = self.local.clone()
        local[~self.valid] = 333
        x = inputs(self.model, self.g, local, self.meta)
        new, weights = predict(
            self.model, self.g, local[:, ids], self.valid[:, ids], x[:, ids], head
        )
        torch.testing.assert_close(new, z)
        torch.testing.assert_close(weights, w[:, ids])

    def test_no_geometry_and_no_size(self):
        head = Pool("content")
        nn.init.normal_(head.score[-1].weight)
        w = head(self.x, self.valid)
        x = inputs(self.model, self.g, self.local, 2 * self.meta)
        torch.testing.assert_close(w, head(x, self.valid))
        cheap = torch.rand(2, 25, 4)
        cheap[1] = cheap[0]
        cheap[1, :, 2:] *= 4
        meta = pack(cheap, torch.tensor([[0, 4, 7], [0, 4, 7]]))
        torch.testing.assert_close(meta[0], meta[1])

    def test_learning_updates_only_attention(self):
        head = Pool("attention")
        before, _ = self.run_head(head)
        opt = torch.optim.AdamW(head.parameters(), lr=0.01)
        before.square().mean().backward()
        opt.step()
        after, w = self.run_head(head)
        self.assertGreater(float((after - before).detach().abs().max()), 1e-5)
        torch.testing.assert_close(before[0], after[0])
        self.assertTrue(
            all(
                p.grad is None
                for layer in vars(self.model).values()
                for p in layer.parameters()
            )
        )


if __name__ == "__main__":
    unittest.main()
