"""Batch-one latency with lazy local encoding on validation or the combined holdout."""

import argparse
import json
import time

import numpy as np
import torch
from PIL import Image

from .cache import (
    DATA,
    OUT,
    GRID,
    canonical_image,
    detector,
    get_cache,
    require,
    write_json,
    grid,
    overlap,
    patch_pixels,
    cpu_views,
)
from .policy import STRATEGIES, subset
from .control import ALL, apply
from .evaluate import frozen


def tensors(cheap, common):
    n = len(cheap)
    features = torch.zeros(1, 25, 4)
    features[0, :n] = torch.from_numpy(cheap)
    overlaps = torch.zeros(1, 25, 25)
    overlaps[0, :n, :n] = torch.from_numpy(common)
    return dict(cheap=features, overlap=overlaps, valid=torch.arange(25)[None, :] < n)


@torch.inference_mode()
def live(model, policies, record, name):
    if name in STRATEGIES:
        g, rgb, coords, cheap, common = cpu_views(record)
    else:
        with Image.open(record["path"]) as raw:
            image = canonical_image(raw)
        base = GRID(image, record["sample_id"])
        g = base["global"]
        rgb = np.asarray(image)
        if name == "center":
            # Standard detector inference with the native center patch.
            pred = model({k: base[k][None] for k in ("global", "local", "local_mask")})
            return pred["logits"].softmax(1)[0, 1].item(), [0]
        coords, h = grid(
            image, base["source_crop_box"].tolist(), base["crop_boxes"][0].tolist()
        )
        cheap = np.zeros((len(coords), 4))
        cheap[:, 0] = h
        common = overlap(coords)
    reads = []

    def encode(ids, loc):
        reads.extend(loc.tolist())
        pixels = patch_pixels(rgb, coords[loc.numpy()])
        patches = torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 255
        return model.local_projection(model.local_encoder(patches))

    batch = tensors(cheap, common)
    batch.update(g=model.global_projection(model.global_encoder(g[None])), query=encode)
    score, order = apply(model, batch, name, policies)
    require(
        [a for a in order[0].tolist() if a >= 0] == reads,
        "Unexpected local encoder queries",
    )
    return score.sigmoid().item(), reads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true")
    holdout = parser.parse_args().holdout
    torch.set_num_threads(2)
    model = detector()
    policies = frozen()
    stage = "test" if holdout else "development"
    cache = get_cache(stage)
    records = list(map(json.loads, (DATA / f"{stage}.jsonl").read_text().splitlines()))
    rng = np.random.default_rng(412)
    val = [
        i
        for i, k in enumerate(cache["split"])
        if k == "val_id" and int(cache["valid"][i].sum()) == 25
    ]
    if holdout:
        parts = [
            rng.choice(
                np.flatnonzero(np.array(cache["cohort"]) == c), 50, replace=False
            )
            for c in ("real_ood", "generated_ood")
        ]
        chosen = np.stack(parts, axis=1).ravel()
        scope = "48 COCO and 48 Midjourney images"
    else:
        chosen = rng.choice(val, 100, replace=False)
        scope = "96 validation images with 25 valid locations"
    log = {m: dict(ms=[], counts=[], error=[], same_actions=[]) for m in ALL}
    for j, i in enumerate(chosen):
        row = records[i]
        require(row["sample_id"] == cache["sample_id"][i], "Sample mismatch")
        row["path"] = DATA / row["path"]
        for name in rng.permutation(ALL):
            start = time.perf_counter()
            score, actions = live(model, policies, row, name)
            elapsed = (time.perf_counter() - start) * 1000
            if j < 4:
                continue
            expected, picks = apply(
                model, subset(cache, torch.tensor([i])), name, policies
            )
            target = [a for a in picks[0].tolist() if a >= 0]
            log[name]["ms"].append(elapsed)
            log[name]["counts"].append(len(actions))
            log[name]["error"].append(abs(score - expected.sigmoid().item()))
            log[name]["same_actions"].append(actions == target)
        if (j + 1) % 25 == 0:
            print(j + 1, "of", len(chosen), flush=True)
    results = {}
    for name, item in log.items():
        results[name] = dict(
            n=len(item["ms"]),
            median_ms=float(np.median(item["ms"])),
            mean_ms=float(np.mean(item["ms"])),
            p90_ms=float(np.percentile(item["ms"], 90)),
            mean_crops=float(np.mean(item["counts"])),
            action_matches=sum(item["same_actions"]),
            max_score_error=max(item["error"]),
        )
        print(name, results[name], flush=True)
    write_json(
        OUT / ("holdout-latency.json" if holdout else "latency.json"),
        dict(
            methods=results,
            threads=2,
            batch=1,
            device="cpu",
            seed=412,
            warmups=4,
            scope=scope
            + ", randomized method order. Includes JPEG read, views, candidate statistics as needed, policy, local encodings on demand and fusion.",
        ),
    )


if __name__ == "__main__":
    main()
