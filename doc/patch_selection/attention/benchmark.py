"""Paired, batch-one CPU replay from JPEG through local and global encoders."""

import json
import time
import numpy as np
import torch
from PIL import Image

from ..rl.cache import DATA, GRID, canonical_image, grid, overlap, patch_pixels
from ..rl.benchmark import tensors
from ..rl.policy import heuristic
from .evaluate import key, heads
from .features import (
    OUT,
    detector,
    read,
    require,
    write_json,
    file_digest,
    pack,
    SEEDS,
    SELECTION,
)
from .train import inputs, predict


@torch.inference_mode()
def live(row, model, head):
    with Image.open(row["path"]) as source:
        image = canonical_image(source)
    views = GRID(image, row["sample_id"])
    coords, h = grid(
        image, views["source_crop_box"].tolist(), views["crop_boxes"][0].tolist()
    )
    cheap = np.zeros((len(h), 4))
    cheap[:, 0] = h
    cheap[:, 2:] = (coords - coords[0]) / 128
    d = tensors(cheap, overlap(coords))
    order = heuristic(d, SELECTION)
    valid = order >= 0
    pixels = patch_pixels(np.asarray(image), coords[order[valid].numpy()])
    patches = torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 255
    g = model.global_projection(model.global_encoder(views["global"][None]))
    local = torch.zeros(1, 3, 128)
    local[valid] = model.local_projection(model.local_encoder(patches))
    x = None if head is None else inputs(model, g, local, pack(d["cheap"], order))
    z, w = predict(model, g, local, valid, x, head)
    return z.sigmoid().item(), w[0].numpy(), order[0]


def main():
    torch.set_num_threads(2)
    d = read("test")
    raw = dict(np.load(OUT / "test-scores.npz"))
    rows = list(map(json.loads, (DATA / "test.jsonl").read_text().splitlines()))
    rng = np.random.default_rng(412)
    chosen = np.stack(
        [
            rng.choice(np.flatnonzero(np.array(d["cohort"]) == c), 50, replace=False)
            for c in ("real_ood", "generated_ood")
        ],
        1,
    ).ravel()
    methods = ("equal", "attention")
    log = {key(i, k): [] for i in SEEDS for k in methods}
    models = {i: detector(i) for i in SEEDS}
    modules = {i: heads(i) for i in SEEDS}
    for j, i in enumerate(chosen):
        row = rows[i]
        require(row["sample_id"] == d["sample_id"][i], "Record mismatch")
        row["path"] = DATA / row["path"]
        for seed in rng.permutation(SEEDS):
            for name in rng.permutation(methods):
                k = key(seed, name)
                start = time.perf_counter()
                s, w, order = live(row, models[seed], modules[seed][name])
                ms = (time.perf_counter() - start) * 1000
                error = abs(s - raw[k][i])
                delta = float(abs(w - raw[k + "-weights"][i]).max())
                require(
                    torch.equal(order, d["order"][i]) and max(delta, error) < 1e-4,
                    "Live replay failed",
                )
                if j >= 4:
                    log[k].append((ms, error, delta))
    summary = {}
    for name in methods:
        ms, e, w = np.concatenate([log[key(i, name)] for i in SEEDS]).T
        summary[name] = dict(
            n=len(ms),
            mean_ms=float(ms.mean()),
            p90_ms=float(np.quantile(ms, 0.9)),
            median_ms=float(np.median(ms)),
            max_score_error=float(e.max()),
            max_weight_error=float(w.max()),
        )
    print(summary)
    write_json(
        OUT / "latency.json",
        dict(
            summary=summary,
            threads=2,
            batch=1,
            warmups=4,
            rng=412,
            holdout="48 COCO and 48 Midjourney per detector",
            scores=file_digest(OUT / "test-scores.npz"),
        ),
    )


if __name__ == "__main__":
    main()
