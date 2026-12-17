"""Learn only the three weights. The frozen detector still produces every logit."""

import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score

from ..holdout.run import freeze
from ..rl.policy import margin, fusion
from .features import (
    HERE,
    OUT,
    PLAN,
    SEEDS,
    SELECTION,
    detector,
    read,
    load,
    now,
    write_json,
    require,
    file_digest,
)

EPOCHS = 15
BATCH = 256
# Replicates quantify initialization sensitivity. No ensembling or seed selection.
RUNS = {
    "static": ("static", 2026),
    "content": ("content", 2026),
    "attention": ("attention", 2026),
    "repeat1": ("attention", 2027),
    "repeat2": ("attention", 2028),
}
METHODS = ("equal", *RUNS)


class Pool(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode == "static":
            self.logits = nn.Parameter(torch.zeros(3))
        else:
            # Apply the same function to each patch. Context is shared across the set.
            width = 128 + 128 + 3 + (3 if mode == "attention" else 0)
            self.score = nn.Sequential(
                nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 1, bias=False)
            )
            nn.init.zeros_(self.score[-1].weight)

    def forward(self, x, valid):
        if self.mode == "static":
            logits = self.logits.expand_as(valid)
        else:
            inputs = x if self.mode == "attention" else x[:, :, :-3]
            logits = self.score(inputs).squeeze(-1)
        return logits.masked_fill(~valid, -torch.inf).softmax(1)


@torch.no_grad()
def inputs(model, g, local, meta):
    # No sample, domain, detector seed or target fields.
    lm = margin(model.local_head, local.flatten(0, 1)).reshape(local.shape[:2]) / 5
    gm = margin(model.global_head, g)[:, None].expand_as(lm) / 5
    stats = torch.stack(
        [lm, gm, (lm - gm).abs(), meta[:, :, 0] - 6.5, meta[:, :, 1], meta[:, :, 2]], 2
    )
    return torch.cat([local, g[:, None].expand_as(local), stats], 2)


def predict(model, g, local, valid, x, head):
    if head is None:
        n = valid.sum(1, keepdim=True)
        weights = valid.float() / n
        pooled = local.masked_fill(~valid[:, :, None], 0).sum(1) / n
    else:
        weights = head(x, valid)
        pooled = (local * weights[:, :, None]).sum(1)
    return fusion(model, g, pooled), weights


def batch(model, d, seed):
    g, loc = d[seed]["g"], d[seed]["local"]
    return g, loc, d["valid"], inputs(model, g, loc, d["meta"])


def slice_batch(batch, ids):
    return tuple(a[ids] for a in batch)


@torch.no_grad()
def validate(model, b, y, head):
    z, w = predict(model, *b, head)
    return dict(
        logloss=float(F.binary_cross_entropy_with_logits(z, y)),
        auroc=float(roc_auc_score(y, z)),
        partial_auc=float(roc_auc_score(y, z, max_fpr=0.05)),
        weights=w[b[2].all(1)].mean(0).tolist(),
    )


def load_head(seed, name, info):
    path = OUT / f"{seed}-{name}.pt"
    require(file_digest(path) == info["sha256"], "Changed pooling parameters")
    head = Pool(RUNS[name][0])
    head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return head.eval().requires_grad_(False)


def train(model, b, y, train_ids, val_ids, seed, name):
    mode, init = RUNS[name]
    torch.manual_seed(init)
    head = Pool(mode)
    opt = torch.optim.AdamW(
        head.parameters(), lr=0.01 if mode == "static" else 0.001, weight_decay=0.01
    )
    best = float("inf")
    path = OUT / f"{seed}-{name}.pt"
    history = []
    validation = slice_batch(b, val_ids)
    for epoch in range(1, EPOCHS + 1):
        head.train()
        for ids in train_ids[torch.randperm(len(train_ids))].split(BATCH):
            z, w = predict(model, *slice_batch(b, ids), head)
            loss = F.binary_cross_entropy_with_logits(z, y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        head.eval()
        v = validate(model, validation, y[val_ids], head)
        history.append(v)
        if v["logloss"] < best:
            best = v["logloss"]
            chosen = epoch
            torch.save(head.state_dict(), path)
    info = dict(
        epoch=chosen,
        validation=history[chosen - 1],
        history=history,
        sha256=file_digest(path),
        parameters=sum(p.numel() for p in head.parameters()),
    )
    require(
        validate(model, validation, y[val_ids], load_head(seed, name, info))
        == info["validation"],
        "Checkpoint replay",
    )
    require(
        all(t.grad is None and not t.requires_grad for t in model.parameters())
        and not model.training,
        "Detector gradient",
    )
    return info


def plan():
    return dict(
        detectors=PLAN["checkpoints"],
        selection=SELECTION,
        development=file_digest(OUT / "development.pt"),
        code={p: file_digest(HERE / p) for p in ("features.py", "train.py")},
        runs={name: list(v) for name, v in RUNS.items()},
        objective="BCE on fused margin. Minimum validation BCE, earliest tie.",
        primary="Mean paired AUROC change, attention (2026) minus equal over three detectors on both_ood",
        epochs=EPOCHS,
        batch=BATCH,
        learning_rate=dict(static=0.01, attention=0.001, content=0.001),
        weight_decay=0.01,
        calibration_fpr=0.01,
        bootstrap=1000,
        bootstrap_seed=732,
    )


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    freeze(OUT / "plan.json", plan())
    if (OUT / "frozen.json").exists():
        require(
            load(OUT / "frozen.json")["plan"] == file_digest(OUT / "plan.json"),
            "Different plan",
        )
        return
    d = read("development")
    y = d["y"].float()
    split = torch.tensor([v == "train" for v in d["split"]])
    val = torch.where(~split)[0]
    train_ids = torch.where(split & (d["valid"].sum(1) > 1))[0]
    require(
        len(train_ids) == 15740
        and len(val) == 2329
        and set(d["split"]) == {"train", "val_id"},
        "Unexpected development split",
    )
    manifest = dict(
        plan=file_digest(OUT / "plan.json"),
        start=now(),
        training=len(train_ids),
        validation=len(val),
        heads={},
    )
    for seed in SEEDS:
        model = detector(seed)
        b = batch(model, d, seed)
        info = {
            "equal": dict(validation=validate(model, slice_batch(b, val), y[val], None))
        }
        for name in RUNS:
            info[name] = train(model, b, y, train_ids, val, seed, name)
            print(seed, name, info[name]["epoch"], info[name]["validation"], flush=True)
        manifest["heads"][str(seed)] = info
    manifest["end"] = now()
    write_json(OUT / "frozen.json", manifest)


if __name__ == "__main__":
    main()
