"""Checks for action masking, feature isolation, cost accounting and PPO."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from .control import control
from .policy import (
    ActorCritic,
    Strategy,
    STRATEGIES,
    HEURISTICS,
    STOP,
    rollout,
    transitions,
    fusion,
    heuristic,
    ppo_update,
    infer,
)


class TestAgent(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        self.model = SimpleNamespace(
            global_head=nn.Linear(128, 2),
            local_head=nn.Linear(128, 2),
            fusion_head=nn.Linear(256, 2),
        )
        for layer in vars(self.model).values():
            layer.requires_grad_(False).eval()
        self.agent = ActorCritic()
        self.batch = dict(
            g=torch.rand(5, 128),
            local=torch.rand(5, 25, 128),
            valid=torch.arange(25)[None, :] < torch.tensor([1, 2, 3, 9, 25])[:, None],
            cheap=torch.rand(5, 25, 4),
            overlap=torch.rand(5, 25, 25),
            y=torch.tensor([0, 0, 1, 1, 0]),
        )

    def test_available_and_stop(self):
        for name, k in [("ppo3", 3), ("ppo8", 8)]:
            _, actions = infer(self.model, self.batch, name, self.agent)
            self.assertEqual((actions >= 0).sum(1).tolist(), [1, 2, 3, k, k])
            for i, row in enumerate(actions):
                ids = row[row >= 0]
                self.assertEqual(len(ids), len(set(ids.tolist())))
                self.assertTrue(self.batch["valid"][i, ids].all())
                self.assertEqual(ids[0], 0)
        with torch.no_grad():
            self.agent.stop.bias.fill_(100)
        score, order = infer(self.model, self.batch, "adaptive", self.agent)
        self.assertTrue((order[:, 1:] == -1).all())
        torch.testing.assert_close(
            score, fusion(self.model, self.batch["g"], self.batch["local"][:, 0])
        )

    def test_confidence_stopping_and_exhaustion(self):
        score, order = control(self.model, self.batch, 0.0)
        self.assertTrue((order[:, 1:] == -1).all())
        torch.testing.assert_close(
            score, fusion(self.model, self.batch["g"], self.batch["local"][:, 0])
        )
        _, order = control(self.model, self.batch, float("inf"))
        self.assertEqual((order >= 0).sum(1).tolist(), [1, 2, 3, 8, 8])
        self.assertTrue(
            torch.equal(order[:, :3], heuristic(self.batch, "center_diverse_2"))
        )

    def test_no_oracle_access(self):
        # Future unseen embeddings, labels, and costs cannot affect greedy decisions.
        score, order = infer(self.model, self.batch, "ppo3", self.agent)
        other = {
            **self.batch,
            "local": torch.full_like(self.batch["local"], float("nan")),
        }
        del other["y"]
        for i, seq in enumerate(order):
            ids = seq[seq >= 0]
            other["local"][i, ids] = self.batch["local"][i, ids]
        new, seq = infer(self.model, other, "ppo3", self.agent)
        self.assertTrue(torch.equal(seq, order))
        torch.testing.assert_close(new, score)
        # Query callback is used by live inference without any cache.
        del other["local"]
        reads = []

        def query(ids, loc):
            reads.extend(zip(ids.tolist(), loc.tolist()))
            return self.batch["local"][ids, loc]

        other["query"] = query
        live, seq = infer(self.model, other, "ppo3", self.agent)
        torch.testing.assert_close(live, score)
        self.assertEqual(len(reads), int((order >= 0).sum()))
        self.assertEqual(len(set(reads)), len(reads))

    def test_reward_telescopes(self):
        for k in [0.0, 0.02]:
            initial = fusion(self.model, self.batch["g"], self.batch["local"][:, 0])
            final, order, trace = rollout(
                self.model, self.agent, self.batch, Strategy(8, k), train=True
            )

            def bce(z):
                return F.binary_cross_entropy_with_logits(
                    z, self.batch["y"].float(), reduction="none"
                )

            expected = bce(initial) - bce(final) - k * ((order >= 0).sum(1) - 1)
            torch.testing.assert_close(sum(t[-1] for t in trace), expected)
            self.assertTrue(all((x[-1][x[3] == STOP] == 0).all() for x in trace))
            self.assertEqual(
                len(transitions(trace)[0]), sum(int(t[-2].sum()) for t in trace)
            )

    def test_ppo_changes_only_selector(self):
        prev = {name: layer.weight.clone() for name, layer in vars(self.model).items()}
        old = self.agent.rank.weight.detach().clone()
        _, _, trace = rollout(
            self.model, self.agent, self.batch, Strategy(8, 0.005), train=True
        )
        opt = torch.optim.Adam(self.agent.parameters(), lr=0.002)
        ppo_update(self.agent, opt, trace, True)
        self.assertFalse(torch.equal(old, self.agent.rank.weight))
        for name, layer in vars(self.model).items():
            torch.testing.assert_close(prev[name], layer.weight, rtol=0, atol=0)

    def test_distributions_and_heuristics(self):
        for adaptive in (False, True):
            allowed = self.batch["valid"].clone()
            allowed[:, 0] = False
            lp, _ = self.agent(
                torch.rand(5, 270), torch.rand(5, 25, 8), allowed, adaptive
            )
            p = lp.exp()
            torch.testing.assert_close(p.sum(1), torch.ones(5))
            self.assertTrue((p[:, :STOP][~allowed] == 0).all())
            self.assertEqual(p[0, STOP], 1.0)
            if not adaptive:
                self.assertTrue((p[1:, STOP] == 0).all())
        for name in HEURISTICS:
            ids = heuristic(self.batch, name)
            for i, row in enumerate(ids):
                loc = row[row >= 0]
                self.assertEqual(len(loc), len(set(loc.tolist())))
                self.assertTrue(self.batch["valid"][i, loc].all())


if __name__ == "__main__":
    unittest.main()
