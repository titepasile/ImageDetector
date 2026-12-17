"""Weight three fixed locals, leaving the detector's global + local concatenation intact."""

import math

import torch
from torch import nn
from ..rl.policy import fusion

GATES = ("constant", "spread", "global", "joint")
QUERIES = ("query", "cross")


def dispersion(x, valid):
    """Population standard deviation of the available local margins (scaled by 5)."""
    m = x[:, :, 256]
    n = valid.sum(1)
    mean = (m * valid).sum(1) / n
    return (((m - mean[:, None]).square() * valid).sum(1) / n).sqrt()


def summary(x, valid):
    # Layout shared with attention.train.inputs. Global features repeat over slots.
    spread = dispersion(x, valid)
    gm = x[:, 0, 257]
    global_context = torch.cat((x[:, 0, 128:256], gm[:, None], gm.abs()[:, None]), 1)
    local_mean = (valid * x[:, :, 256]).sum(1) / valid.sum(1)
    local_context = torch.stack((local_mean, spread, (gm - local_mean).abs()), 1)
    return spread, global_context, local_context


class Gate(nn.Module):
    """A learned scalar per image, shared by all its patches."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind in ("constant", "spread"):
            self.bias = nn.Parameter(torch.zeros(()))
            if kind == "spread":
                self.slope = nn.Parameter(torch.zeros(()))
        else:
            dim = {"global": 130, "joint": 133}[kind]
            self.network = nn.Sequential(
                nn.Linear(dim, 16), nn.Tanh(), nn.Linear(16, 1)
            )
            nn.init.zeros_(self.network[-1].weight)
            nn.init.zeros_(self.network[-1].bias)

    def forward(self, x, valid):
        if self.kind == "constant":
            a = self.bias.expand(len(x))
        elif self.kind == "spread":
            a = self.bias + self.slope * dispersion(x, valid)
        else:
            _, g, local = summary(x, valid)
            features = g if self.kind == "global" else torch.cat([g, local], 1)
            a = self.network(features).squeeze(1)
        return a.sigmoid()


class Query(nn.Module):
    """One image query, local keys, original projected local values."""

    def __init__(self, conditioned):
        super().__init__()
        self.keys = nn.Linear(128, 32, bias=False)
        self.base = nn.Parameter(torch.zeros(32))
        self.query = nn.Linear(128, 32, bias=False) if conditioned else None
        if conditioned:
            nn.init.zeros_(self.query.weight)

    def forward(self, x, valid):
        q = self.base.expand(len(x), -1)
        if self.query is not None:
            q = q + self.query(x[:, 0, 128:256])
        keys = self.keys(x[:, :, :128])
        logits = (q[:, None] * keys).sum(2) / math.sqrt(keys.shape[-1])
        return logits.masked_fill(~valid, -torch.inf).softmax(1)


def module(kind):
    if kind in QUERIES:
        return Query(kind == "cross")
    return Gate(kind)


def mix(valid, weights, alpha):
    equal = valid.float() / valid.sum(1, keepdim=True)
    return (1 - alpha[:, None]) * equal + alpha[:, None] * weights


def pool(x, valid, content, head=None, fraction=None, scale=None):
    """Content weights are precomputed without gradients. A query replaces that scorer."""
    if isinstance(head, Query):
        weights = head(x, valid)
        alpha = x.new_full((len(x),), fraction if fraction is not None else 1.0)
    else:
        weights = content
        if head is not None:
            alpha = head(x, valid)
        elif scale is not None:
            alpha = scale / (scale + dispersion(x, valid))
        else:
            alpha = x.new_full((len(x),), fraction)
    return mix(valid, weights, alpha), alpha


def forward(model, g, local, valid, x, content, **params):
    weights, alpha = pool(x, valid, content, **params)
    pooled = (weights[:, :, None] * local).sum(1)
    if params.get("fraction") == 0:
        # Preserve the summation order of the original equal-mean detector.
        pooled = local.masked_fill(~valid[:, :, None], 0).sum(1) / valid.sum(
            1, keepdim=True
        )
    return fusion(model, g, pooled), weights, alpha
