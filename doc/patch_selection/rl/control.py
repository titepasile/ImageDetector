"""Evaluation-only control: stop a fixed center/entropy sequence at high confidence."""

import torch
from torch.nn import functional as F
from .policy import fusion, query, subset, METHODS, STRATEGIES, infer
from .cache import OUT, write_json, get_cache, load, require, file_digest, detector

RULE = "confidence"
ALL = (*METHODS, RULE)


@torch.no_grad()
def control(model, batch, cutoff):
    g = batch["g"]
    valid = batch["valid"]
    seen = torch.zeros_like(valid)
    total = torch.zeros_like(g)
    h = batch["cheap"][:, :, 0]
    common = torch.zeros_like(h)
    active = valid[:, 0].clone()
    order = torch.full((len(g), 8), -1, dtype=torch.long)
    fused = torch.zeros(len(g))
    for i in range(8):
        if not active.any():
            break
        ids = torch.where(active)[0]
        if i == 0:
            loc = torch.zeros_like(ids)
        else:
            merit = h if i == 1 else h - common
            loc = merit.masked_fill(seen | ~valid, -torch.inf)[ids].argmax(1)
        total[ids] += query(batch, ids, loc)
        seen[ids, loc] = True
        order[ids, i] = loc
        common[ids] = torch.maximum(common[ids], batch["overlap"][ids, loc])
        fused[ids] = fusion(model, g[ids], total[ids] / (i + 1))
        active = active & (fused.abs() < cutoff) & (valid & ~seen).any(1)
    return fused, order


def apply(model, batch, name, policies):
    if name == RULE:
        return control(model, batch, policies[RULE])
    return infer(model, batch, name, policies.get(name))


@torch.no_grad()
def fit():
    # Use the same development criterion and per-patch penalty as the main adaptive agent.
    path = OUT / "confidence.json"
    if path.exists():
        info = load(path)
        require(info["sha256"] == file_digest(__file__), "Confidence rule changed")
        return info["selected"]["cutoff"]
    require(
        not (OUT / "thresholds-frozen.json").exists(), "Cutoff must precede calibration"
    )
    data = get_cache("development")
    ix = torch.tensor([i for i, s in enumerate(data["split"]) if s == "val_id"])
    model = detector()
    batch = subset(data, ix)
    candidates = []
    for t in torch.arange(0, 12.01, 0.25).tolist():
        logits, picks = control(model, batch, t)
        patches = (picks >= 0).sum(1).float().mean().item()
        loss = F.binary_cross_entropy_with_logits(logits, data["y"][ix].float()).item()
        candidates.append(
            dict(
                cutoff=t,
                patches=patches,
                logloss=loss,
                objective=loss + STRATEGIES["adaptive"].cost * (patches - 1),
            )
        )
    selected = min(candidates, key=lambda x: x["objective"])
    write_json(
        path, dict(selected=selected, grid=candidates, sha256=file_digest(__file__))
    )
    return selected["cutoff"]
