"""Masked actor-critic, with the same rollouts for cached and live features."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

STOP = 25


@dataclass(frozen=True)
class Strategy:
    budget: int
    cost: float | None = None


STRATEGIES = {
    "ppo3": Strategy(3),
    "ppo8": Strategy(8),
    "adaptive_low": Strategy(8, 0.001),
    "adaptive": Strategy(8, 0.005),
    "adaptive_high": Strategy(8, 0.02),
}
HEURISTICS = ("center", "center_best", "center_top_2", "center_diverse_2", "diverse_8")
METHODS = (*HEURISTICS, *STRATEGIES)


def margin(head, x):
    logits = head(x)
    return logits[:, 1] - logits[:, 0]


def fusion(model, g, local):
    return margin(model.fusion_head, torch.cat([g, local], dim=1))


def observe(model, g, pooled, cheap, valid, seen, common, budget, fused):
    """Inputs exclude labels, future rewards and all unqueried embeddings."""
    allowed = valid & ~seen
    h, texture, x, y = cheap.unbind(2)
    rows = torch.stack(
        [
            (h - 6.5),
            torch.log1p(texture) - 2,
            x,
            y,
            torch.sqrt(x * x + y * y),
            common,
            seen.float(),
            valid.float(),
        ],
        dim=2,
    )
    rows = rows * valid.unsqueeze(-1)
    count = seen.sum(1)
    scalars = torch.stack(
        [
            margin(model.global_head, g) / 5,
            margin(model.local_head, pooled) / 5,
            fused / 5,
            fused.abs() / 5,
            (budget - count) / 7,
            count / 8,
        ],
        dim=1,
    )
    summary = rows.sum(1) / valid.sum(1, keepdim=True)
    obs = torch.cat([g, pooled, scalars, summary], dim=1)
    return obs, rows, allowed


class ActorCritic(nn.Module):
    """Shared candidate scorer, binary stopping decision, and value baseline."""

    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(
            nn.Linear(128 * 2 + 6 + 8, 48), nn.Tanh(), nn.Linear(48, 24)
        )
        self.candidate = nn.Linear(8, 24)
        self.rank = nn.Linear(24, 1, bias=False)
        self.stop = nn.Linear(24, 1)
        self.value = nn.Linear(24, 1)
        nn.init.constant_(self.stop.bias, -1.5)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def forward(self, obs, rows, allowed, adaptive):
        state = self.context(obs)
        hidden = torch.tanh(self.candidate(rows) + state[:, None, :])
        scores = self.rank(hidden).squeeze(-1).masked_fill(~allowed, -1e9)
        logloc = F.log_softmax(scores, dim=1)
        stop = self.stop(torch.tanh(state))
        if not adaptive:
            stop = torch.full_like(stop, -1e9)
        logp = torch.cat([F.logsigmoid(-stop) + logloc, F.logsigmoid(stop)], dim=1)
        # Exhausted grids and terminated episodes can only stop.
        forced = ~allowed.any(1)
        logp = torch.where(forced[:, None], torch.full_like(logp, -1e9), logp)
        logp[:, STOP] = torch.where(forced, 0.0, logp[:, STOP])
        return logp, self.value(torch.tanh(state)).squeeze(-1)


def greedy(logp):
    # Match the hierarchical policy: continue if total continue mass > 0.5.
    return torch.where(logp[:, STOP].exp() >= 0.5, STOP, logp[:, :STOP].argmax(1))


def query(batch, ids, locations):
    if "query" in batch:
        return batch["query"](ids, locations)
    return batch["local"][ids, locations]


@torch.no_grad()
def rollout(model, policy, batch, strategy, train=False):
    """One episode per image. The initial center is mandatory and free."""
    g = batch["g"]
    valid = batch["valid"]
    b = len(g)
    ids = torch.arange(b)
    seen = torch.zeros_like(valid)
    seen[:, 0] = True
    total = query(batch, ids, torch.zeros(b, dtype=torch.long)).clone()
    common = batch["overlap"][:, 0].clone()
    order = torch.full((b, strategy.budget), -1, dtype=torch.long)
    order[:, 0] = 0
    active = valid.sum(1) > 1
    fused = fusion(model, g, total)
    trace = []
    for step in range(1, strategy.budget):
        if not active.any():
            break
        obs, rows, allowed = observe(
            model,
            g,
            total / seen.sum(1, keepdim=True),
            batch["cheap"],
            valid,
            seen,
            common,
            strategy.budget,
            fused,
        )
        allowed = allowed & active[:, None]
        logp, value = policy(obs, rows, allowed, strategy.cost is not None)
        action = torch.multinomial(logp.exp(), 1).squeeze(1) if train else greedy(logp)
        take = active & (action != STOP)
        idx = ids[take]
        loc = action[take]
        if len(idx):
            total[idx] += query(batch, idx, loc)
            seen[idx, loc] = True
            order[idx, step] = loc
            common[idx] = torch.maximum(common[idx], batch["overlap"][idx, loc])
        updated = fusion(model, g, total / seen.sum(1, keepdim=True))
        if train:
            # True labels are only used for training the policy, after the action.
            y = batch["y"].float()
            before = F.binary_cross_entropy_with_logits(fused, y, reduction="none")
            after = F.binary_cross_entropy_with_logits(updated, y, reduction="none")
            reward = (before - after - (strategy.cost or 0)) * take
            trace.append(
                (obs, rows, allowed, action, logp[ids, action], value, active, reward)
            )
        fused = updated
        active = take & (valid & ~seen).any(1)
    return fused, order, trace


def transitions(trace):
    """Undiscounted Monte Carlo returns. Drop forced steps after termination."""
    obs, rows, allowed, actions, logp, values, active, rewards = [
        torch.stack(x) for x in zip(*trace)
    ]
    returns = rewards.flip(0).cumsum(0).flip(0)
    return [x[active] for x in (obs, rows, allowed, actions, logp, values, returns)]


def ppo_update(policy, optimizer, trace, adaptive, repeats=3):
    fields = transitions(trace)
    adv = fields[-1] - fields[-2]
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
    loss_log = []
    for _ in range(repeats):
        for ix in torch.randperm(len(adv)).split(512):
            x, c, avail, a, old, _, returns = [v[ix] for v in fields]
            lp, baseline = policy(x, c, avail, adaptive)
            ratio = (lp.gather(1, a[:, None]).squeeze(1) - old).exp()
            surrogate = torch.minimum(adv[ix] * ratio, adv[ix] * ratio.clamp(0.8, 1.2))
            entropy = -(lp.exp() * lp).sum(1).mean()
            critic = F.mse_loss(baseline, returns)
            loss = -surrogate.mean() + 0.5 * critic - 0.002 * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            loss_log.append((entropy.item(), critic.item()))
    return loss_log


def subset(data, ids, train=False):
    out = {k: data[k][ids] for k in ("g", "valid", "overlap", "cheap", "local")}
    if train:
        out["y"] = data["y"][ids]
    return out


def heuristic(batch, name):
    valid = batch["valid"]
    h = batch["cheap"][:, :, 0]
    seen = torch.zeros_like(valid)
    used = torch.zeros_like(h)
    budget = {
        "center": 1,
        "center_best": 2,
        "center_diverse_2": 3,
        "center_top_2": 3,
        "diverse_8": 8,
    }[name]
    picks = torch.full((len(valid), budget), -1, dtype=torch.long)
    for i in range(budget):
        mask = valid & ~seen
        ids = torch.where(mask.any(1))[0]
        if not len(ids):
            break
        if i == 0 and name != "diverse_8":
            loc = torch.zeros_like(ids)
        else:
            penalize = name == "diverse_8" or (i == 2 and name == "center_diverse_2")
            merit = h - used if penalize else h
            loc = merit.masked_fill(~mask, -torch.inf)[ids].argmax(1)
        picks[ids, i] = loc
        seen[ids, loc] = True
        used[ids] = torch.maximum(used[ids], batch["overlap"][ids, loc])
    return picks


@torch.no_grad()
def infer(model, batch, name, policy=None):
    if name in STRATEGIES:
        return rollout(model, policy, batch, STRATEGIES[name])[:2]
    picks = heuristic(batch, name)
    ids, slots = torch.where(picks >= 0)
    selected = query(batch, ids, picks[ids, slots])
    local = torch.zeros_like(batch["g"]).index_add_(0, ids, selected)
    return fusion(model, batch["g"], local / (picks >= 0).sum(1, keepdim=True)), picks
