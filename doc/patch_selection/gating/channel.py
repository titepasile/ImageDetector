"""Additional control pair. Let the global vector gate channels of the learned local scorer."""

import torch
from torch import nn
from torch.nn import functional as F
from ..attention.train import slice_batch
from ..holdout.run import freeze
from .train import (
    SEEDS,
    OUT,
    HERE,
    EPOCHS,
    BATCH,
    features,
    read,
    detector,
    load,
    now,
    write_json,
    require,
    file_digest,
)
from .modules import forward

RUNS = {
    k + ("" if init == 2026 else f"_{init}"): (k, init)
    for k in ("local", "channel")
    for init in (2026, 2027, 2028)
}


class ChannelGate(nn.Module):
    def __init__(self, conditioned):
        super().__init__()
        self.keys = nn.Linear(128, 32)
        self.base = nn.Parameter(torch.zeros(32))
        self.out = nn.Linear(32, 1, bias=False)
        nn.init.zeros_(self.out.weight)
        self.context = nn.Linear(128, 32, bias=False) if conditioned else None
        if conditioned:
            nn.init.zeros_(self.context.weight)

    def forward(self, x, valid):
        hidden = self.keys(x[:, :, :128]).tanh()
        gate = self.base.expand(len(x), -1)
        if self.context is not None:
            gate = gate + self.context(x[:, 0, 128:256])
        logits = self.out(hidden * gate.sigmoid()[:, None]).squeeze(2)
        return logits.masked_fill(~valid, -torch.inf).softmax(1)


def load_channel(seed, name, info):
    path = OUT / f"{seed}-{name}.pt"
    require(file_digest(path) == info["sha256"], "Channel weights changed")
    head = ChannelGate(RUNS[name][0] == "channel")
    head.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return head.eval().requires_grad_(False)


def fit(seed, name, model, b, y, ids, val):
    mode, init = RUNS[name]
    torch.manual_seed(init)
    head = ChannelGate(mode == "channel")
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    rng = torch.Generator().manual_seed(init)
    best = float("inf")
    losses = []
    path = OUT / f"{seed}-{name}.pt"

    def loss(ii):
        g, local, valid, x = slice_batch(b[:4], ii)
        weights = head(x, valid)
        z = forward(model, g, local, valid, x, weights, fraction=1.0)[0]
        return F.binary_cross_entropy_with_logits(z, y[ii])

    for epoch in range(1, EPOCHS + 1):
        for ii in ids[torch.randperm(len(ids), generator=rng)].split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss(ii).backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            v = loss(val).item()
        losses.append(v)
        if v < best:
            best = v
            chosen = epoch
            torch.save(head.state_dict(), path)
    info = dict(
        epoch=chosen,
        loss=best,
        validation_losses=losses,
        sha256=file_digest(path),
        parameters=sum(p.numel() for p in head.parameters()),
    )
    head = load_channel(seed, name, info)
    require(
        loss(val).item() == best and all(p.grad is None for p in model.parameters()),
        "Channel verification",
    )
    return info


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    spec = dict(
        base=file_digest(OUT / "plan.json"),
        source=file_digest(__file__),
        runs={k: list(v) for k, v in RUNS.items()},
        comparison="Channel vs local-only scorer, both blended at 50%, same training settings as cross-attention",
    )
    freeze(OUT / "channel-plan.json", spec)
    if (OUT / "channels.json").exists():
        return
    d = read("development")
    train = torch.tensor([s == "train" for s in d["split"]])
    ids = torch.where(train & (d["valid"].sum(1) > 1))[0]
    val = torch.where(~train)[0]
    require(len(ids) == 15740 and len(val) == 2329, "Development split")
    result = dict(start=now(), plan=file_digest(OUT / "channel-plan.json"), models={})
    for seed in SEEDS:
        model = detector(seed)
        b = features(model, d, seed)
        result["models"][str(seed)] = {}
        for name in RUNS:
            info = fit(seed, name, model, b, d["y"].float(), ids, val)
            result["models"][str(seed)][name] = info
            print(seed, name, info["epoch"], round(info["loss"], 5), flush=True)
    result["end"] = now()
    write_json(OUT / "channels.json", result)


if __name__ == "__main__":
    main()
