"""Layer-wise activation patching inside the local encoder of the dual model.

Branch patching (src/interpret.py) showed that the local branch carries most of
the damage caused by blur. This module asks where inside the local encoder.

The encoder is a short pre-activation ResNet: stem convolution, three stages of
residual blocks, a final BatchNorm(+ReLU), global average pooling. Restoring the
complete output of any layer trivially restores everything after it (the image
is the only corrupted input), so the informative experiments restore part of a
layer:

* divergence: how much each layer (and each channel) changes under the
  corruption, relative to its clean size; no patching, shows where the change
  first becomes large, in the local and in the global encoder;
* channels: restore one channel of one layer;
* grid: restore one cell of a grid x grid partition of a layer's feature map;
* paths: restore only the residual (convolution) path or only the skip path of
  the last block of each stage;
* top-k: restore the k channels of a layer that recovered most on their own,
  ranked on one half of each class and evaluated on the other half, so
  the ranking does not inflate its own result.

The global branch is kept corrupted throughout. Recovery is measured against
restoring the whole local branch: 1.0 means the partial patch is as good as a
clean local branch, 0.0 means it changes nothing. As in src/interpret.py it is a
ratio of summed score differences, pooled over both classes and per class.
"""

from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.utils.data import DataLoader

from .data.views import ImageViews
from .interpret import VariantDataset, scores, select
from .prediction import load_detector


def encoder_layers(encoder):
    """Named layer outputs and residual-block paths of a ResidualEncoder."""
    network = getattr(encoder, "network", None)
    if network is None or not hasattr(network, "res_blocks"):
        raise ValueError("Layer patching needs a residual ('resnet') encoder")
    layers = {"stem": network.init_conv}
    paths = {}
    for index, stage in enumerate(network.res_blocks, 1):
        layers[f"block{index}"] = stage
        paths[f"block{index}/residual"] = stage[-1].conv2
        paths[f"block{index}/skip"] = stage[-1].skip
    layers["final"] = network.bn
    return layers, paths


@contextmanager
def capture(modules):
    """Record (a copy of) every module output; ResBlock adds to conv2 in place."""
    store = {}
    handles = [
        module.register_forward_hook(
            lambda _module, _input, output, name=name: store.__setitem__(
                name, output.detach().clone()
            )
        )
        for name, module in modules.items()
    ]
    try:
        yield store
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def patch(module, clean, mask):
    """Replace the module output with the clean activation where mask is True."""
    handle = module.register_forward_hook(
        lambda _module, _input, output: torch.where(mask, clean, output)
    )
    try:
        yield
    finally:
        handle.remove()


def local_vector(model, batch):
    """Projected local features for a batch with exactly one valid crop per image."""
    mask = batch["local_mask"]
    if mask.shape[1] != 1 or not mask.all() or model.reference is not None:
        raise ValueError("Layer patching expects one valid local crop and no reference")
    return model.local_projection(model.local_encoder(batch["local"][:, 0]))


def channel_mask(shape, channels):
    mask = torch.zeros((1, shape[1], 1, 1), dtype=torch.bool)
    mask[0, list(channels)] = True
    return mask


def cell_mask(shape, row, column, grid):
    height, width = shape[2], shape[3]
    mask = torch.zeros((1, 1, height, width), dtype=torch.bool)
    ys = slice(row * height // grid, (row + 1) * height // grid)
    xs = slice(column * width // grid, (column + 1) * width // grid)
    mask[0, 0, ys, xs] = True
    return mask


def variant_list(local_layers, local_paths, shapes, grid):
    """(name, module name, mask) of every partial patch of the first pass."""
    variants = [(f"full/{name}", name, None) for name in local_layers]
    variants += [(f"path/{name}", name, None) for name in local_paths]
    for name in local_layers:
        if name == "final":  # per-channel affine of block3: same channels and cells
            continue
        shape = shapes[name]
        variants += [
            (f"channel/{name}/{c}", name, channel_mask(shape, [c])) for c in range(shape[1])
        ]
        variants += [
            (f"cell/{name}/{r}/{c}", name, cell_mask(shape, r, c, grid))
            for r in range(grid)
            for c in range(grid)
        ]
    return variants


def loaders(records, views, corruption, batch_size, workers):
    def loader(variant):
        return DataLoader(
            VariantDataset(records, views, variant),
            batch_size=batch_size,
            num_workers=workers,
            shuffle=False,
        )

    return zip(loader(None), loader(corruption))


@torch.inference_mode()
def run_pass(model, records, views, corruption, make_variants, batch_size, workers, divergence=None):
    """Score every variant on every image; optionally accumulate layer divergence."""
    local_layers, local_paths = encoder_layers(model.local_encoder)
    global_layers, _ = encoder_layers(model.global_encoder)
    local_modules = {**local_layers, **local_paths}
    out = {"clean": [], "corrupt": [], "local_restored": [], "target": []}
    variants = None
    for clean_batch, corrupt_batch in loaders(records, views, corruption, batch_size, workers):
        with capture(local_modules) as clean_local, capture(global_layers) as clean_global:
            g, l, valid = model.branch_features(clean_batch)
        with capture(local_modules) as corrupt_local, capture(global_layers) as corrupt_global:
            cg, cl, _ = model.branch_features(corrupt_batch)
        if variants is None:
            shapes = {name: value.shape for name, value in clean_local.items()}
            variants = make_variants(local_layers, local_paths, shapes)
            out.update({name: [] for name, _, _ in variants})
        out["clean"].append(scores(model, g, l, valid))
        out["corrupt"].append(scores(model, cg, cl, valid))
        out["local_restored"].append(scores(model, cg, l, valid))
        out["target"].append(clean_batch["target"].numpy())
        for name, module, mask in variants:
            full = torch.ones((1,), dtype=torch.bool) if mask is None else mask
            with patch(local_modules[module], clean_local[module], full):
                patched = local_vector(model, corrupt_batch)
            out[name].append(scores(model, cg, patched, valid))
        if divergence is not None:
            for branch, clean, corrupt in (
                ("local", clean_local, corrupt_local),
                ("global", clean_global, corrupt_global),
            ):
                for name in (global_layers if branch == "global" else local_layers):
                    accumulate(divergence.setdefault(branch, {}).setdefault(name, {}), clean[name], corrupt[name])
    return {name: np.concatenate(values) for name, values in out.items()}


def accumulate(store, clean, corrupt):
    """Sums for the mean relative change per image and per channel."""
    difference = (corrupt - clean).flatten(2)
    clean = clean.flatten(2)
    per_image = difference.flatten(1).norm(dim=1) / clean.flatten(1).norm(dim=1).clamp_min(1e-8)
    per_channel = difference.norm(dim=2) / clean.norm(dim=2).clamp_min(1e-8)
    store["images"] = store.get("images", 0) + len(per_image)
    store["sum"] = store.get("sum", 0.0) + float(per_image.sum())
    store["channel_sum"] = store.get("channel_sum", 0) + per_channel.sum(dim=0).numpy()


def finish_divergence(divergence):
    return {
        branch: {
            name: {
                "relative_change": s["sum"] / s["images"],
                "per_channel": (s["channel_sum"] / s["images"]).tolist(),
            }
            for name, s in layers.items()
        }
        for branch, layers in divergence.items()
    }


def recovery(d, run, index=None):
    """Recovery of d against restoring the whole local branch (pooled and per class)."""
    pick = slice(None) if index is None else index
    target = run["target"][pick]
    corrupt, reference, d = run["corrupt"][pick], run["local_restored"][pick], d[pick]
    result = {}
    for name, keep in (("pooled", np.ones_like(target, bool)), ("real", target == 0), ("ai", target == 1)):
        bottom = float(np.sum(reference[keep] - corrupt[keep]))
        result[name] = float(np.sum(d[keep] - corrupt[keep])) / bottom if abs(bottom) > 1e-6 else None
    result["auroc"] = float(roc_auc_score(target, d))
    return result


def halves(target):
    """Alternate images within each class, so both halves contain both classes."""
    first, second = [], []
    for label in (0, 1):
        positions = np.flatnonzero(target == label)
        first.extend(positions[0::2])
        second.extend(positions[1::2])
    return np.sort(first), np.sort(second)


def analyse_layers(model, config, records, corruption, grid=4, top_k=(1, 2, 4, 8, 16), batch_size=32, workers=4):
    model.eval()
    views = ImageViews(
        config.views.global_size, config.views.local_size, config.views.patches, config.seed
    )
    divergence = {}
    first = run_pass(
        model, records, views, corruption,
        lambda layers, paths, shapes: variant_list(layers, paths, shapes, grid),
        batch_size, workers, divergence,
    )
    names = [n for n in first if n not in ("clean", "corrupt", "local_restored", "target")]
    result = {
        "corruption": corruption,
        "images": {"real": int((first["target"] == 0).sum()), "ai": int((first["target"] == 1).sum())},
        "auroc": {k: float(roc_auc_score(first["target"], first[k])) for k in ("clean", "corrupt", "local_restored")},
        "divergence": finish_divergence(divergence),
        "patches": {name: recovery(first[name], first) for name in names},
    }
    # Top-k channels: rank on one half of each class, evaluate on the other half.
    even, odd = halves(first["target"])
    ranking = {}
    for name in names:
        if name.startswith("channel/"):
            _, layer, channel = name.split("/")
            ranking.setdefault(layer, []).append((recovery(first[name], first, even)["pooled"] or 0.0, int(channel)))
    ranking = {layer: [c for _, c in sorted(values, reverse=True)] for layer, values in ranking.items()}

    def top_variants(layers, paths, shapes):
        return [
            (f"top/{layer}/{k}", layer, channel_mask(shapes[layer], order[:k]))
            for layer, order in ranking.items()
            for k in top_k
            if k <= len(order)
        ]

    second = run_pass(model, records, views, corruption, top_variants, batch_size, workers)
    result["channel_ranking"] = ranking
    result["top_k"] = {
        name: recovery(second[name], second, odd)
        for name in second
        if name.startswith("top/")
    }
    result["top_k_reference"] = {
        "evaluated_on": "second half of each class",
        "corrupt_auroc": float(roc_auc_score(second["target"][odd], second["corrupt"][odd])),
        "local_restored_auroc": float(roc_auc_score(second["target"][odd], second["local_restored"][odd])),
    }
    return result


def analyse_layers_checkpoint(checkpoint, manifest, split, output, corruption, per_class=150, **options):
    model, config, _ = load_detector(checkpoint, "cpu")
    if not hasattr(model, "branch_features"):
        raise ValueError("Layer patching needs a dual-resolution model")
    result = analyse_layers(model, config, select(manifest, split, per_class), corruption, **options)
    result.update(checkpoint=str(checkpoint), manifest=str(manifest), split=split)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    return result
