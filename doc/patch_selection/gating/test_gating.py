"""Confirm two-branch fusion, masking and which operations depend on the global input."""

import unittest
from types import SimpleNamespace
import torch
from torch import nn
from ..attention.train import inputs
from .modules import Gate, Query, dispersion, forward, pool
from .channel import ChannelGate
from .evaluate import arguments


class TestPooling(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(472)
        torch.set_num_threads(1)
        self.model = SimpleNamespace(
            global_head=nn.Linear(128, 2),
            local_head=nn.Linear(128, 2),
            fusion_head=nn.Linear(256, 2),
        )
        for layer in vars(self.model).values():
            layer.eval().requires_grad_(False)
        self.g = torch.randn(4, 128)
        self.local = torch.randn(4, 3, 128)
        self.valid = torch.arange(3)[None, :] < torch.tensor([1, 2, 3, 3])[:, None]
        self.x = inputs(self.model, self.g, self.local, torch.zeros(4, 3, 3))
        self.base = torch.randn(4, 3).masked_fill(~self.valid, -torch.inf).softmax(1)

    def variants(self):
        return [
            dict(scale=0.2),
            dict(fraction=0.5),
            *[dict(head=Gate(k)) for k in ("global", "joint", "constant", "spread")],
            *[
                dict(head=cls(flag), fraction=f)
                for cls in (ChannelGate, Query)
                for flag in (False, True)
                for f in (0.5, 1.0)
            ],
        ]

    def test_final_concatenation_and_mask(self):
        calls = []
        hook = self.model.fusion_head.register_forward_pre_hook(
            lambda _, args: calls.append(args[0])
        )
        for spec in self.variants():
            if "head" in spec:
                for p in spec["head"].parameters():
                    nn.init.normal_(p, std=0.2)
            weights, args = arguments(spec, self.x, self.valid, self.base)
            z, w, a = forward(
                self.model, self.g, self.local, self.valid, self.x, weights, **args
            )
            self.assertEqual(len(calls), 1)
            actual = calls.pop()
            self.assertEqual(actual.shape, (4, 256))
            torch.testing.assert_close(actual[:, :128], self.g, rtol=0, atol=0)
            torch.testing.assert_close(
                actual[:, 128:], torch.einsum("ij,ijk->ik", w, self.local)
            )
            self.assertTrue((w[~self.valid] == 0).all())
            torch.testing.assert_close(w.sum(1), torch.ones(4))
            torch.testing.assert_close(w[0], torch.tensor([1.0, 0.0, 0.0]))
            self.assertTrue(((a >= 0) & (a <= 1)).all())
        hook.remove()

    def test_query_and_channel_controls(self):
        x = self.x.clone()
        x[:, :, 128:256] *= -1
        for cls in (Query, ChannelGate):
            for conditioned in (True, False):
                m = cls(conditioned)
                for p in m.parameters():
                    nn.init.normal_(p, std=0.2)
                w = m(self.x, self.valid)
                other = m(x, self.valid)
                self.assertEqual(torch.allclose(w, other), not conditioned)
                order = [1, 2, 0]
                torch.testing.assert_close(
                    m(self.x[:, order], self.valid[:, order]), w[:, order]
                )

    def test_agreement(self):
        self.x[:, :, 256] = torch.tensor(
            [[2, 40, 50], [1, 1, 6], [-1, 0, 1], [-3, 0, 3]]
        )
        s = dispersion(self.x, self.valid)
        self.assertEqual(float(s[1]), 0.0)
        w, a = pool(self.x, self.valid, self.base, scale=1.0)
        self.assertTrue(a[1] > a[2] > a[3])
        torch.testing.assert_close(w[1], self.base[1])

    def test_gradients_reach_only_new_module(self):
        for m in (Gate("global"), Gate("joint"), Query(True), ChannelGate(True)):
            base, spec = arguments(
                dict(head=m, fraction=1.0), self.x, self.valid, self.base
            )
            z, _, _ = forward(
                self.model, self.g, self.local, self.valid, self.x, base, **spec
            )
            z.square().mean().backward()
            self.assertTrue(
                any(
                    p.grad is not None and p.grad.abs().sum() > 0
                    for p in m.parameters()
                )
            )
            self.assertTrue(
                all(
                    p.grad is None
                    for layer in vars(self.model).values()
                    for p in layer.parameters()
                )
            )


if __name__ == "__main__":
    unittest.main()
