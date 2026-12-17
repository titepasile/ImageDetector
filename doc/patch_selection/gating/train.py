"""Fit gate and query modules on frozen development features, separately per detector."""

from pathlib import Path
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from ..holdout.run import freeze
from ..attention.features import (
    OUT as SOURCE,
    SEEDS,
    read,
    detector,
    now,
    load,
    write_json,
    file_digest,
    require,
)
from ..attention.train import batch, slice_batch, plan as previous_plan
from ..attention.evaluate import heads
from .modules import forward, module, GATES, QUERIES, dispersion

HERE = Path(__file__).resolve().parent
OUT = SOURCE.parent / "patch-gating"
RUNS = {k: (k, 2026) for k in (*GATES, *QUERIES)}
RUNS.update(
    {
        f"{k}_{s}": (k, s)
        for k in ("global", "joint", "cross", "query")
        for s in (2027, 2028)
    }
)
EPOCHS = 15
BATCH = 256


def plan():
    previous = load(SOURCE / "frozen.json")
    require(
        load(SOURCE / "plan.json") == previous_plan()
        and previous["plan"] == file_digest(SOURCE / "plan.json"),
        "Previous training inputs changed",
    )
    return dict(
        seeds=list(SEEDS),
        runs={k: list(v) for k, v in RUNS.items()},
        base=file_digest(SOURCE / "frozen.json"),
        source={k: file_digest(HERE / k) for k in ("train.py", "modules.py")},
        epochs=EPOCHS,
        batch=BATCH,
        optimizer="AdamW, weight decay 0.01, gradient norm cap 1",
        learning_rate="0.01 for constant and spread, 0.001 for networks",
        selection="Minimum validation binary cross entropy, earliest tie. Queries trained without blending.",
        agreement="alpha = median training spread / (median training spread + current spread)",
        comparisons=[
            "agreement vs half",
            "spread vs half",
            "global vs half",
            "joint vs half",
            "cross_half vs half",
            "cross_half vs query_half",
        ],
        primary_metric="Mean standardized partial AUROC to 5% FPR on both_ood",
        safety_metric="Number of generated scores below 0.01",
        bootstrap=1000,
        bootstrap_seed=732,
        calibration_fpr=0.01,
    )


@torch.no_grad()
def features(model, d, seed):
    b = batch(model, d, seed)
    content = heads(seed)["content"](b[3], b[2])
    return (*b, content)


def load_module(seed, name, info):
    file = OUT / f"{seed}-{name}.pt"
    require(file_digest(file) == info["sha256"], "Changed gate or query")
    obj = module(RUNS[name][0])
    obj.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return obj.eval().requires_grad_(False)


@torch.no_grad()
def validate(model, v, y, **params):
    z, w, alpha = forward(model, *v, **params)
    full = v[2].sum(1) > 1
    return dict(
        loss=float(F.binary_cross_entropy_with_logits(z, y)),
        auroc=float(roc_auc_score(y, z)),
        partial_auc=float(roc_auc_score(y, z, max_fpr=0.05)),
        mean_alpha=float(alpha[full].mean()),
        sd_alpha=float(alpha[full].std(unbiased=False)),
        peak_weight=float(w[full].amax(1).mean()),
    )


def train(model, b, y, train_ids, val_ids, seed, name):
    kind, init = RUNS[name]
    torch.manual_seed(init)
    head = module(kind)
    opt = torch.optim.AdamW(
        head.parameters(),
        lr=0.01 if kind in ("constant", "spread") else 0.001,
        weight_decay=0.01,
    )
    best = float("inf")
    file = OUT / f"{seed}-{name}.pt"
    v = slice_batch(b, val_ids)
    history = []
    rng = torch.Generator().manual_seed(init)
    for epoch in range(1, EPOCHS + 1):
        head.train()
        for ids in train_ids[torch.randperm(len(train_ids), generator=rng)].split(
            BATCH
        ):
            z, _, _ = forward(model, *slice_batch(b, ids), head=head)
            loss = F.binary_cross_entropy_with_logits(z, y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        rec = validate(model, v, y[val_ids], head=head.eval())
        history.append(rec)
        if rec["loss"] < best:
            best = rec["loss"]
            chosen = epoch
            torch.save(head.state_dict(), file)
    info = dict(
        epoch=chosen,
        validation=history[chosen - 1],
        sha256=file_digest(file),
        parameters=sum(p.numel() for p in head.parameters()),
    )
    require(
        all(p.grad is None and not p.requires_grad for p in model.parameters())
        and not model.training,
        "Detector gradients",
    )
    require(
        validate(model, v, y[val_ids], head=load_module(seed, name, info))
        == info["validation"],
        "Training replay",
    )
    write_json(OUT / f"{seed}-{name}-history.json", history)
    info["history_sha256"] = file_digest(OUT / f"{seed}-{name}-history.json")
    return info


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True, parents=True)
    freeze(OUT / "plan.json", plan())
    if (OUT / "frozen.json").exists():
        require(
            load(OUT / "frozen.json")["plan"] == file_digest(OUT / "plan.json"),
            "Changed plan",
        )
        return
    d = read("development")
    y = d["y"].float()
    ids = torch.tensor([s == "train" for s in d["split"]])
    val = torch.where(~ids)[0]
    train_ids = torch.where(ids & (d["valid"].sum(1) > 1))[0]
    require(
        len(val) == 2329
        and len(train_ids) == 15740
        and set(d["split"]) == {"train", "val_id"},
        "Unexpected split",
    )
    manifest = dict(
        plan=file_digest(OUT / "plan.json"),
        start=now(),
        training=len(train_ids),
        validation=len(val),
        models={},
    )
    for seed in SEEDS:
        model = detector(seed)
        b = features(model, d, seed)
        scale = float(dispersion(b[3], b[2])[train_ids].median())
        require(scale > 0, "Degenerate agreement scale")
        ref = validate(model, slice_batch(b, val), y[val], scale=scale)
        trunk = dict(scale=scale, agreement=ref, heads={})
        for name in RUNS:
            saved = OUT / f"{seed}-{name}.json"
            if not saved.exists():
                write_json(saved, train(model, b, y, train_ids, val, seed, name))
            info = load(saved)
            load_module(seed, name, info)
            trunk["heads"][name] = info
            r = info["validation"]
            print(
                seed,
                name,
                info["epoch"],
                *[
                    round(r[k], 5)
                    for k in ("loss", "partial_auc", "mean_alpha", "sd_alpha")
                ],
                flush=True,
            )
        manifest["models"][str(seed)] = trunk
    manifest["end"] = now()
    write_json(OUT / "frozen.json", manifest)


if __name__ == "__main__":
    main()
