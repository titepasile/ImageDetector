"""Branch ablation and activation patching for the dual-resolution detector.

The fusion head sees two vectors: the projected global features (whole image,
resized) and the projected local features (native-pixel crop). Everything here
works on those two vectors, so after one encoder pass per image variant every
ablation or patch only needs the small heads again.

* Ablation: replace one branch's vector with zeros or with its mean over the
  test set, and measure how far detection drops. Zero is out of distribution
  for the head (the features are post-ReLU and rarely all zero); the mean keeps
  the head in its usual input range and removes only the per-image information.
* Activation patching: run a clean and a corrupted version of every image.
  "Denoising" puts one branch's clean vector into the corrupted run and asks how
  much of the clean score comes back (recovery). "Noising" puts the corrupted
  vector into the clean run and asks how much of the damage it causes alone.
  Both branches patched together reproduce the other run exactly.
* Swap patching: pair a real with an AI image and move one branch's vector
  across. This asks which branch carries the class evidence.

Scores are logit differences d = logit(AI) - logit(real); recovery and damage
are ratios of class means, (mean d_patched - mean d_corrupt) / (mean d_clean -
mean d_corrupt), reported per class. They are unstable when the corruption
barely moves the class mean, so the effect size is reported next to them.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch
from torch.utils.data import DataLoader, Dataset

from .data.dataset import read_manifest
from .data.perturb import MEAN_RGB, apply_operation
from .data.views import ImageViews, canonical_image
from .prediction import load_detector

REGIONS = ("all", "centre", "outside")


def local_box(image, views):
    """The evaluation crop of the local branch (the centre crop for one patch)."""
    width, height = image.size
    size = views.local_size
    if views.patches != 1 or min(width, height) < size:
        raise ValueError("Region corruptions need one centre crop that fits the image")
    x, y = (width - size) // 2, (height - size) // 2
    return (x, y, x + size, y + size)


def corrupt(image, corruption, views, seed_text):
    """corruption: 'operation[@region]', operation as in src.data.perturb or 'gray'.

    Regions: 'all' (default), 'centre' (only the local crop, which the global view
    also contains, downscaled) and 'outside' (everything except the local crop, so
    the local branch input stays identical).
    """
    operation, _, region = corruption.partition("@")
    region = region or "all"
    if region not in REGIONS:
        raise ValueError(f"Unknown region {region!r}; use one of {REGIONS}")
    if operation == "gray":
        changed = Image.new("RGB", image.size, MEAN_RGB)
    else:
        changed = apply_operation(image, operation, seed_text)
    if changed.size != image.size:
        raise ValueError(f"{operation} changes the image size")
    if region == "all":
        return changed
    box = local_box(image, views)
    if region == "centre":
        result = image.copy()
        result.paste(changed.crop(box), box[:2])
    else:
        result = changed.copy()
        result.paste(image.crop(box), box[:2])
    return result


class VariantDataset(Dataset):
    def __init__(self, records, views, corruption=None):
        self.records = records
        self.views = views
        self.corruption = corruption

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record["path"]) as original:
            image = canonical_image(original)
        if self.corruption:
            image = corrupt(image, self.corruption, self.views, record["sample_id"])
        item = self.views(image, record["sample_id"])
        item["target"] = record["label"]
        return item


@torch.inference_mode()
def collect(model, records, views, corruption=None, batch_size=64, workers=4):
    """Branch features of every record (optionally corrupted), in record order."""
    loader = DataLoader(
        VariantDataset(records, views, corruption),
        batch_size=batch_size,
        num_workers=workers,
        shuffle=False,
    )
    parts = {"global": [], "local": [], "valid": [], "target": []}
    for batch in loader:
        global_features, local_features, valid = model.branch_features(batch)
        parts["global"].append(global_features)
        parts["local"].append(local_features)
        parts["valid"].append(valid)
        parts["target"].append(batch["target"])
    return {k: torch.cat(v) for k, v in parts.items()}


@torch.inference_mode()
def scores(model, global_features, local_features, valid, head="logits"):
    """Logit difference AI - real of one head for the given branch vectors."""
    logits = model.heads(global_features, local_features, valid)[head]
    return (logits[:, 1] - logits[:, 0]).numpy()


def metrics(d, target):
    target = np.asarray(target)
    real, ai = d[target == 0], d[target == 1]
    threshold = np.quantile(real, 0.95)
    return {
        "auroc": float(roc_auc_score(target, d)),
        "tpr_at_fpr_5": float(np.mean(ai > threshold)),
        "mean_d_real": float(real.mean()),
        "mean_d_ai": float(ai.mean()),
    }


def ratio(numerator, denominator, target):
    """Per-class ratio of mean differences (None if the denominator is ~0)."""
    target = np.asarray(target)
    result = {}
    for name, label in (("real", 0), ("ai", 1)):
        top = float(np.mean(numerator[target == label]))
        bottom = float(np.mean(denominator[target == label]))
        result[name] = top / bottom if abs(bottom) > 1e-6 else None
    return result


def ablation(model, clean):
    g, l, valid, target = clean["global"], clean["local"], clean["valid"], clean["target"]
    conditions = {
        "full": scores(model, g, l, valid),
        "global_head_only": scores(model, g, l, valid, "global_logits"),
        "local_head_only": scores(model, g, l, valid, "local_logits"),
        "zero_global": scores(model, torch.zeros_like(g), l, valid),
        "zero_local": scores(model, g, torch.zeros_like(l), valid),
        "mean_global": scores(model, g.mean(0).expand_as(g), l, valid),
        "mean_local": scores(model, g, l.mean(0).expand_as(l), valid),
    }
    return {name: metrics(d, target) for name, d in conditions.items()}


def patching(model, clean, corrupted):
    if not torch.equal(clean["target"], corrupted["target"]):
        raise ValueError("Clean and corrupted runs must contain the same images")
    target, valid = clean["target"], clean["valid"]
    g, l = clean["global"], clean["local"]
    cg, cl = corrupted["global"], corrupted["local"]
    d_clean = scores(model, g, l, valid)
    d_corrupt = scores(model, cg, cl, valid)
    runs = {
        "clean": d_clean,
        "corrupt": d_corrupt,
        "corrupt_with_clean_global": scores(model, g, cl, valid),
        "corrupt_with_clean_local": scores(model, cg, l, valid),
        "clean_with_corrupt_global": scores(model, cg, l, valid),
        "clean_with_corrupt_local": scores(model, g, cl, valid),
    }
    effect = d_clean - d_corrupt
    t = target.numpy()
    return {
        "metrics": {name: metrics(d, t) for name, d in runs.items()},
        # Mean shift of the score caused by the corruption, per class.
        "effect": {
            name: float(np.mean(-effect[t == label])) for name, label in (("real", 0), ("ai", 1))
        },
        # Feature change of each branch, relative to its typical size.
        "feature_change": {
            "global": float(((cg - g).norm(dim=1) / g.norm(dim=1).clamp_min(1e-6)).mean()),
            "local": float(((cl - l).norm(dim=1) / l.norm(dim=1).clamp_min(1e-6)).mean()),
        },
        "recovery": {
            "global": ratio(runs["corrupt_with_clean_global"] - d_corrupt, effect, t),
            "local": ratio(runs["corrupt_with_clean_local"] - d_corrupt, effect, t),
        },
        "damage": {
            "global": ratio(d_clean - runs["clean_with_corrupt_global"], effect, t),
            "local": ratio(d_clean - runs["clean_with_corrupt_local"], effect, t),
        },
    }


def swap(model, clean, seed=0):
    """Move one branch's vector between paired real and AI images."""
    target = clean["target"].numpy()
    rng = np.random.default_rng(seed)
    real = rng.permutation(np.flatnonzero(target == 0))
    ai = rng.permutation(np.flatnonzero(target == 1))
    n = min(len(real), len(ai))
    real, ai = torch.as_tensor(real[:n]), torch.as_tensor(ai[:n])
    g, l, valid = clean["global"], clean["local"], clean["valid"]
    d_real = scores(model, g[real], l[real], valid[real])
    d_ai = scores(model, g[ai], l[ai], valid[ai])
    gap = float(np.mean(d_ai - d_real))
    both = valid[real] & valid[ai]

    def moved(g_index, l_index):
        return scores(model, g[g_index], l[l_index], both)

    return {
        "pairs": n,
        "mean_d_real": float(d_real.mean()),
        "mean_d_ai": float(d_ai.mean()),
        # Fraction of the real -> AI score gap that one branch's AI vector moves a real image.
        "ai_into_real": {
            "global": float(np.mean(moved(ai, real) - d_real)) / gap,
            "local": float(np.mean(moved(real, ai) - d_real)) / gap,
        },
        # Fraction of the gap that one branch's real vector moves an AI image back.
        "real_into_ai": {
            "global": float(np.mean(d_ai - moved(real, ai))) / gap,
            "local": float(np.mean(d_ai - moved(ai, real))) / gap,
        },
    }


def select(manifest, split, per_class=None, seed=0):
    records = [r for r in read_manifest(manifest) if r["split"] == split]
    if per_class is None:
        return records
    rng = np.random.default_rng(seed)
    chosen = []
    for label in (0, 1):
        subset = [r for r in records if r["label"] == label]
        indices = rng.choice(len(subset), min(per_class, len(subset)), replace=False)
        chosen.extend(subset[i] for i in sorted(indices))
    return chosen


def analyse(model, config, records, corruptions, batch_size=64, workers=4):
    if not hasattr(model, "branch_features"):
        raise ValueError("Branch analysis needs a dual-resolution model")
    model.eval()
    views = ImageViews(
        config.views.global_size, config.views.local_size, config.views.patches, config.seed
    )
    clean = collect(model, records, views, None, batch_size, workers)
    result = {
        "images": {"real": int((clean["target"] == 0).sum()), "ai": int((clean["target"] == 1).sum())},
        "local_coverage": float(clean["valid"].float().mean()),
        "ablation": ablation(model, clean),
        "swap": swap(model, clean),
        "patching": {},
    }
    for corruption in corruptions:
        corrupted = collect(model, records, views, corruption, batch_size, workers)
        result["patching"][corruption] = patching(model, clean, corrupted)
    return result


def analyse_checkpoint(checkpoint, manifest, split, output, corruptions, per_class=None, **loader):
    model, config, _ = load_detector(checkpoint, "cpu")
    result = analyse(model, config, select(manifest, split, per_class), corruptions, **loader)
    result.update(checkpoint=str(checkpoint), manifest=str(manifest), split=split)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    return result
