"""Opt-in CPU inference for the frozen local scorer with residual pooling."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

from src.model.model import build_model
from ..attention.features import SEEDS, SELECTION, VIEW, file_digest, load, require
from ..gating.channel import ChannelGate
from ..residual.evaluate import blend
from ..rl.benchmark import tensors
from ..rl.cache import GRID, canonical_image, grid, overlap, patch_pixels
from ..rl.policy import heuristic, margin
from .evaluate import OUT


@dataclass(frozen=True)
class Candidate:
    model: torch.nn.Module
    head: torch.nn.Module
    seed: int
    fraction: float
    threshold: float


def load_candidate(seed, folder=OUT):
    spec = load(folder / "candidates.json")["bundles"][str(seed)]
    path = folder / f"candidate-{seed}.pt"
    require(file_digest(path) == spec["sha256"], "Candidate checksum mismatch")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    meta = saved["meta"]
    require(
        meta == spec["meta"]
        and meta["seed"] == seed
        and meta["views"] == VIEW
        and meta["selection"] == SELECTION
        and 0 <= meta["learned_fraction"] <= 1
        and 0 <= meta["threshold"] <= 1,
        "Candidate settings mismatch",
    )
    cfg = OmegaConf.create(
        dict(model=saved["model_config"], spectral=dict(objective="none"))
    )
    model = build_model(cfg, download_weights=False)
    model.load_state_dict(saved["model"])
    model.eval().requires_grad_(False).to(memory_format=torch.channels_last)
    head = ChannelGate(False)
    head.load_state_dict(saved["head"])
    return Candidate(
        model,
        head.eval().requires_grad_(False),
        seed,
        meta["learned_fraction"],
        meta["threshold"],
    )


def select(image, views):
    coords, h = grid(
        image, views["source_crop_box"].tolist(), views["crop_boxes"][0].tolist()
    )
    cheap = np.zeros((len(h), 4))
    cheap[:, 0] = h
    order = heuristic(tensors(cheap, overlap(coords)), SELECTION)
    return coords[order[order >= 0].numpy()], order


@torch.inference_mode()
def predict(candidate, path):
    with Image.open(path) as source:
        image = canonical_image(source)
    views = GRID(image, str(path))
    model = candidate.model
    g = model.global_projection(model.global_encoder(views["global"][None]))
    output = dict(path=str(path), seed=candidate.seed, calibrated_probability=False)
    if not views["local_mask"].any():
        # No native patch fits. The local study provides no threshold for this route.
        score = margin(model.global_head, g).sigmoid().item()
        return dict(
            **output,
            branch="global_only",
            score=score,
            threshold=None,
            decision=None,
            patches=[],
        )
    coords, order = select(image, views)
    valid = order >= 0
    pixels = patch_pixels(np.asarray(image), coords)
    patches = torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 255
    local = g.new_zeros(1, 3, g.shape[1])
    local[valid] = model.local_projection(model.local_encoder(patches))
    weights = candidate.head(local, valid)
    z, w = blend(model, g, local, valid, weights, candidate.fraction)
    score = z.sigmoid().item()
    require(np.isfinite(score), "Nonfinite prediction")
    return dict(
        **output,
        branch="fused",
        score=score,
        threshold=candidate.threshold,
        decision="generated" if score >= candidate.threshold else "real",
        learned_fraction=candidate.fraction,
        patches=[
            dict(box_xywh=[int(x), int(y), 128, 128], weight=weight, grid_index=idx)
            for (x, y), weight, idx in zip(
                coords, w[valid].tolist(), order[valid].tolist(), strict=True
            )
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument(
        "--folder",
        type=Path,
        default=OUT,
        help="Directory with candidates.json and the selected .pt bundle",
    )
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    candidate = load_candidate(args.seed, args.folder)
    for path in args.images:
        print(json.dumps(predict(candidate, path), allow_nan=False))


if __name__ == "__main__":
    main()
