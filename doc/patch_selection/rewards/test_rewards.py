"""Small independent checks for the exhaustive search, objectives and rollouts."""

from itertools import combinations
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from src.model.model import ClassificationHead
from ..rl.policy import ActorCritic, fusion, rollout, STOP
from .train import CONFIGS, strategy, utility, reward_trace, cost, midrank, ALPHA
from .oracle import exact, best_prefix
from .analyze import partial
from .diagnostics import area, regroup


class TestRewards(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        torch.set_num_threads(1)
        self.model = SimpleNamespace(
            global_head=nn.Linear(128, 2),
            local_head=nn.Linear(128, 2),
            fusion_head=ClassificationHead(256, 128, 0.25).eval(),
        )
        self.data = dict(
            g=torch.randn(5, 128),
            local=torch.randn(5, 25, 128),
            valid=torch.arange(25)[None, :] < torch.tensor([1, 2, 5, 8, 10])[:, None],
            cheap=torch.rand(5, 25, 4),
            overlap=torch.rand(5, 25, 25),
            y=torch.tensor([0, 1, 0, 1, 0]),
        )
        self.ref = {
            0: torch.linspace(-3, 0, 11),
            1: torch.linspace(0, 3, 11),
            "tau": 0.1,
        }

    @torch.no_grad()
    def test_exact(self):
        z, ids = exact(self.model, self.data)
        for i, n in enumerate(self.data["valid"].sum(1).tolist()):
            sign = int(self.data["y"][i]) * 2 - 1
            for k in range(1, 9):
                sets = torch.tensor(
                    [[0, *p] for p in combinations(range(1, n), min(n, k) - 1)]
                )
                pooled = self.data["local"][i, sets].mean(1)
                ref = fusion(
                    self.model, self.data["g"][i].expand(len(sets), -1), pooled
                )
                torch.testing.assert_close(
                    z[i, k - 1], sign * (sign * ref).max(), rtol=1e-5, atol=2e-6
                )
        best = best_prefix(z, self.data["y"])
        self.assertTrue(
            ((best.diff(dim=1) * (2 * self.data["y"][:, None] - 1)) >= 0).all()
        )

    def test_utility(self):
        torch.testing.assert_close(
            midrank(torch.tensor([1.0, 2.0, 2.0, 4.0]), torch.tensor([0.0, 2.0, 5.0])),
            torch.tensor([0.0, 0.5, 1.0]),
        )
        for k in ("threshold", "rank"):
            x = torch.tensor([-4.0, 4.0])
            self.assertGreater(float(utility(k, x, torch.ones(2), self.ref).diff()), 0)
            self.assertLess(float(utility(k, x, torch.zeros(2), self.ref).diff()), 0)
        self.assertEqual(
            float(utility("threshold", torch.tensor([0.1]), torch.zeros(1), self.ref)),
            -ALPHA / 2,
        )

    def test_partial_auc_weighted_ties(self):
        rng = np.random.default_rng(77)
        a, b = rng.integers(0, 9, (2, 83))
        wa, wb = rng.multinomial(83, np.ones(83) / 83, size=(2, 20))
        ref = [
            roc_auc_score(
                np.repeat([0, 1], 83),
                np.r_[np.repeat(a, u), np.repeat(b, v)],
                max_fpr=0.05,
            )
            for u, v in zip(wa, wb)
        ]
        np.testing.assert_allclose(partial(a, b, wa, wb), ref, atol=1e-12)

    def test_union_and_unread(self):
        xy = np.array([[[0.0, 0], [0.5, 0], [0.5, 0.5]], [[0.0, 0], [1, 0], [0, 0]]])
        np.testing.assert_allclose(
            area(xy, np.array([[True, True, True], [True, True, False]])), [2.0, 2.0]
        )
        order = torch.tensor([[0, -1, -1], [0, 1, -1], [0, 1, 2], [0, 2, 1], [0, 4, 6]])
        result = regroup(self.model, self.data, order)
        single = fusion(self.model, self.data["g"], self.data["local"][:, 0])
        torch.testing.assert_close(result["any_subset"][0], single[0])
        self.assertTrue(
            (
                (result["any_subset"] - result["keep_center"])
                * (2 * self.data["y"] - 1)
                >= -1e-6
            ).all()
        )

    def test_reward_is_terminal_gain_minus_cost(self):
        policy = ActorCritic()
        d = self.data
        for name, cfg in CONFIGS.items():
            if cfg.mode == "bce":
                continue
            z, picks, t = rollout(self.model, policy, d, strategy(name), train=True)
            new = reward_trace(self.model, d, t, cfg, self.ref)
            self.assertTrue(all((row[-1][row[3] == STOP] == 0).all() for row in new))
            z0 = fusion(self.model, d["g"], d["local"][:, 0])
            bonus = utility(cfg.mode, z, d["y"], self.ref) - utility(
                cfg.mode, z0, d["y"], self.ref
            )
            penalty = sum(
                (picks[:, k] >= 0) * cost(cfg, k) for k in range(1, cfg.budget)
            )
            torch.testing.assert_close(sum(row[-1] for row in new), bonus - penalty)
            missing = {**d}
            del missing["y"]
            _, p, _ = rollout(self.model, policy, missing, strategy(name))
            self.assertEqual(p.shape[1], cfg.budget)
            self.assertTrue((p[:, 0] == 0).all())


if __name__ == "__main__":
    unittest.main()
