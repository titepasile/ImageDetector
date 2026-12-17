"""Cache only the three fixed selections on the original three frozen detectors."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

from src.data.dataset import read_manifest, file_digest
from src.model.model import build_model
from ..rl.cache import (
    DATA,
    GRID,
    VIEW,
    PLAN,
    get_cache,
    canonical_image,
    patch_pixels,
    require,
    write_json,
    load,
    now,
)
from ..rl.policy import heuristic
from ..rl.evaluate import cohorts

HERE = Path(__file__).resolve().parent
OUT = Path("outputs/patch-attention")
SEEDS = (17, 29, 43)
STAGES = {"development": 19382, "calibration": 1000, "test": 4000}
SELECTION = "center_diverse_2"


def detector(seed, device="cpu"):
    item = PLAN["checkpoints"][str(seed)]
    require(file_digest(item["path"]) == item["sha256"], "Detector checksum changed")
    checkpoint = torch.load(item["path"], map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(checkpoint["config"])
    require(
        cfg.seed == seed
        and cfg.views == VIEW
        and cfg.spectral.objective == "none"
        and checkpoint["epoch"] + 1 == item["selected_epoch"],
        "Unexpected detector",
    )
    model = build_model(cfg, download_weights=False)
    model.load_state_dict(checkpoint["model"])
    return (
        model.eval().requires_grad_(False).to(device, memory_format=torch.channels_last)
    )


def pack(cheap, order):
    """Return entropy and normalized coordinates, hiding absolute image size."""
    valid = order >= 0
    x = cheap[torch.arange(len(cheap))[:, None], order.clamp_min(0)]
    xy = x[:, :, 2:] / cheap[:, :, 2:].abs().amax((1, 2), keepdim=True).clamp_min(
        1 / 128
    )
    return torch.cat([x[:, :, :1], xy], 2) * valid[:, :, None]


def prepare(row, offsets, mask):
    with Image.open(row["path"]) as source:
        image = canonical_image(source)
    base = GRID(image, row["sample_id"])
    center = base["crop_boxes"][0, :2].numpy()
    pixels = patch_pixels(np.asarray(image), center + offsets[mask])
    np.testing.assert_allclose(
        pixels[0].transpose(2, 0, 1) / 255, base["local"][0].numpy(), atol=1e-6
    )
    return base["global"], pixels


def read(stage):
    path = OUT / (stage + ".pt")
    meta = load(path.with_suffix(".json"))
    require(
        meta["features"] == file_digest(path)
        and meta["code"] == file_digest(__file__)
        and meta["manifest"] == PLAN["manifests"][stage + ".jsonl"]
        and meta["checkpoints"] == PLAN["checkpoints"],
        "Invalid cache",
    )
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.inference_mode()
def encode(stage, models, device):
    start = now()
    src = get_cache(stage)
    if stage != "development":
        cohorts(stage, src)
    manifest = DATA / (stage + ".jsonl")
    require(
        file_digest(manifest) == PLAN["manifests"][manifest.name], "Unexpected manifest"
    )
    rows = read_manifest(manifest)
    n = len(rows)
    require(
        n == len(set(src["group_id"])) == STAGES[stage]
        and [r["sample_id"] for r in rows] == src["sample_id"]
        and [r["label"] for r in rows] == src["y"].tolist(),
        "Sample mismatch",
    )
    order = heuristic(src, SELECTION)
    valid = order >= 0
    ids = torch.arange(n)[:, None]
    offsets = (src["cheap"][ids, order.clamp_min(0), 2:] * 128).int().numpy()
    mask = valid.numpy()
    d = {
        k: src[k]
        for k in ("y", "sample_id", "group_id", "split", "cohort", "generator_family")
    }
    d.update(valid=valid, order=order, meta=pack(src["cheap"], order))
    d[17] = dict(
        g=src["g"], local=src["local"][ids, order.clamp_min(0)] * valid[:, :, None]
    )
    del src
    for seed in models:
        d[seed] = dict(g=torch.zeros(n, 128), local=torch.zeros(n, 3, 128))
    batch = 32
    with ThreadPoolExecutor(max_workers=4) as pool:

        def submit(i):
            return [
                pool.submit(prepare, rows[j], offsets[j], mask[j])
                for j in range(i, min(n, i + batch))
            ]

        pending = submit(0)
        for i in range(0, n, batch):
            g, local = zip(*(task.result() for task in pending))
            pending = submit(i + batch)
            chunk = slice(i, i + batch)
            glob = torch.stack(g).to(device)
            pixels = (
                torch.from_numpy(np.concatenate(local))
                .to(device)
                .permute(0, 3, 1, 2)
                .float()
                / 255
            )
            for seed, model in models.items():
                out = d[seed]
                out["g"][chunk] = model.global_projection(
                    model.global_encoder(glob)
                ).cpu()
                out["local"][chunk][valid[chunk]] = model.local_projection(
                    model.local_encoder(pixels)
                ).cpu()
            if i % 2048 == 0 or i + batch >= n:
                print(stage, i + len(g), n, flush=True)
    path = OUT / (stage + ".pt")
    tmp = path.with_suffix(".tmp")
    torch.save(d, tmp)
    tmp.replace(path)
    write_json(
        path.with_suffix(".json"),
        dict(
            start=start,
            end=now(),
            n=n,
            features=file_digest(path),
            manifest=file_digest(manifest),
            checkpoints=PLAN["checkpoints"],
            code=file_digest(__file__),
            device=device,
            selection=SELECTION,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=STAGES)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1 if args.device == "cuda" else 4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    models = {seed: detector(seed, args.device) for seed in SEEDS[1:]}
    for stage in args.stages:
        if stage == "test":
            require(
                load(OUT / "thresholds.json")["frozen"]
                == file_digest(OUT / "frozen.json"),
                "Missing calibration",
            )
        if (OUT / (stage + ".json")).exists():
            read(stage)
            continue
        encode(stage, models, args.device)


if __name__ == "__main__":
    main()
