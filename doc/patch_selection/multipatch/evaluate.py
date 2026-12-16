"""Frozen multipatch comparison. Run as a module from the repository root."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
import time
import zipfile

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

from doc.patch_selection.holdout.run import (
    DATA,
    TRAIN,
    SEEDS,
    VIEW,
    freeze,
    load,
    now,
)
from src.data.dataset import file_digest, read_manifest
from src.data.holdout import write_json
from src.data.views import ImageViews, canonical_image
from src.holdout_evaluation import select_threshold
from src.model.model import build_model

HERE = Path(__file__).resolve().parent
OUT = Path("outputs/patch-diversity-holdout")
REFERENCE = HERE.parent / "holdout"
COUNTS = (2, 3, 4, 8)
PENALTY = 1.0
METHODS = (
    "center",
    "high",
    "center_high",
    *(f"{strategy}_{n}" for n in COUNTS for strategy in ("top", "diverse", "random")),
    "center_best",
    "center_best_random",
    "center_top_2",
    "center_diverse_2",
    "center_diverse_3",
    "all",
)
BATCH = 6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def grid(image, source, center):
    """The original validation grid, ordered by distance to center for ties."""
    sx, sy, sw, sh = source
    x, y, w, h = center
    require(
        sw == sh and w == h == 128 and x - sx == y - sy == (sw - w) // 2,
        "Unexpected view",
    )
    extent = (x - sx) // 8
    offsets = {8 * round(i * extent / 2) for i in range(-2, 3)}
    coords = sorted(
        ((x + dx, y + dy) for dx, dy in product(offsets, repeat=2)),
        key=lambda p: ((p[0] - x) ** 2 + (p[1] - y) ** 2, p),
    )
    luma = np.asarray(image.convert("L"))
    scores = []
    for px, py in coords:
        require(sx <= px <= sx + sw - w and sy <= py <= sy + sh - h, "Outside source")
        counts = np.bincount(luma[py : py + h, px : px + w].ravel(), minlength=256)
        p = counts[counts > 0] / (w * h)
        scores.append(float(-p @ np.log2(p)))
    return np.asarray(coords), np.asarray(scores)


def overlap(coords):
    """Intersection as a fraction of either 128x128 patch."""
    delta = np.abs(coords[:, None, :] - coords[None, :, :])
    return np.maximum(128 - delta, 0).prod(axis=2) / 128**2


def select(coords, entropy, sample_id):
    n = len(coords)
    intersections = overlap(coords)

    def greedy(initial, limit):
        picked = list(initial)
        while len(picked) < min(n, limit):
            merit = entropy - PENALTY * intersections[:, picked].max(axis=1)
            merit[picked] = -np.inf
            picked.append(int(np.argmax(merit)))
        return picked

    top = np.argsort(-entropy, kind="stable").tolist()
    high = top[0]
    diverse = greedy([high], max(COUNTS))
    # A single nested permutation for all random budgets, shared across seeds.
    seed = int(sha256(("multi-v1:" + sample_id).encode()).hexdigest()[:16], 16)
    perm = np.random.default_rng(seed).permutation(n).tolist()
    centered = [0] + [j for j in top if j != 0]
    pair = centered[:2]
    # Keep the same first two patches for all three centered triples.
    spaced = greedy(pair, 4)
    chosen = {
        "center": [0],
        "high": [high],
        "center_high": list(dict.fromkeys([0, high])),
        "center_best": pair,
        "center_best_random": pair + [j for j in perm if j not in pair][:1],
        "center_top_2": centered[:3],
        "center_diverse_2": spaced[:3],
        "center_diverse_3": spaced[:4],
        "all": list(range(n)),
    }
    for k in COUNTS:
        chosen[f"top_{k}"] = top[:k]
        chosen[f"diverse_{k}"] = diverse[:k]
        chosen[f"random_{k}"] = perm[:k]
    return {k: chosen[k] for k in METHODS}


def process(record, views):
    with Image.open(record["path"]) as raw:
        image = canonical_image(raw)
    base = views(image, record["sample_id"])
    source = base["source_crop_box"].tolist()
    box = base["crop_boxes"][0].tolist()
    coords, entropy = grid(image, source, box)
    chosen = select(coords, entropy, record["sample_id"])
    rgb = np.asarray(image)
    patches = np.stack([rgb[y : y + 128, x : x + 128] for x, y in coords])
    require(
        torch.equal(
            torch.from_numpy(patches[0]).permute(2, 0, 1).float() / 255,
            base["local"][0],
        ),
        "Center pixels differ",
    )
    selection = np.zeros((len(METHODS), len(coords)), np.float32)
    for i, ids in enumerate(chosen.values()):
        require(
            len(ids) == len(set(ids)) and len(ids) > 0, "Repeated or empty selection"
        )
        selection[i, ids] = 1 / len(ids)
    row = dict(
        sample_id=record["sample_id"],
        group_id=record["group_id"],
        target=record["label"],
        generator_family=record.get("generator_family") or "real",
        cohort=record.get("cohort", "calibration"),
        source=source,
        coords=coords.tolist(),
        entropy=entropy.tolist(),
        selected=chosen,
        scores={},
    )
    return row, base["global"], patches, selection


def assemble(items, device):
    rows, g, p, w = zip(*items)
    images = torch.stack(g).to(device)
    local = (
        torch.from_numpy(np.concatenate(p)).to(device).permute(0, 3, 1, 2).float() / 255
    )
    # A block diagonal weight matrix keeps images with different grid sizes separate.
    weights = torch.block_diag(*(torch.from_numpy(x) for x in w)).to(device)
    return rows, images, local, weights


@torch.inference_mode()
def predict(model, batch, verify=False):
    rows, g, pixels, weights = batch
    glob = model.global_projection(model.global_encoder(g))
    # Encode each unique patch once, then mean-pool the projected features.
    projected = torch.cat(
        [model.local_projection(model.local_encoder(part)) for part in pixels.split(48)]
    )
    pooled = (weights @ projected).reshape(len(rows), len(METHODS), -1)
    logits = model.fusion_head(
        torch.cat([glob[:, None, :].expand_as(pooled), pooled], dim=2)
    )
    aux = model.local_head(pooled)
    if verify:
        # Compare every policy with the detector's regular forward on one image.
        for j, key in enumerate(METHODS):
            ids = rows[0]["selected"][key]
            ref = model(
                {
                    "global": g[:1],
                    "local": pixels[ids].unsqueeze(0),
                    "local_mask": torch.ones(
                        1, len(ids), dtype=torch.bool, device=g.device
                    ),
                }
            )
            for name, values in (("logits", logits), ("local_logits", aux)):
                torch.testing.assert_close(
                    ref[name][0], values[0, j], atol=1e-4, rtol=1e-4
                )
    scores = torch.stack([logits.softmax(-1)[..., 1], aux.softmax(-1)[..., 1]], dim=-1)
    require(scores.isfinite().all().item(), "Invalid score")
    return scores.cpu().tolist()


def prepare(device):
    prev = load(REFERENCE / "plan.json")
    require(
        file_digest(DATA / "protocol.json") == prev["protocol_sha256"],
        "Protocol changed",
    )
    for name, digest in prev["manifests"].items():
        require(file_digest(DATA / name) == digest, "Manifest changed")
    models = {}
    for seed in SEEDS:
        entry = prev["checkpoints"][str(seed)]
        path = TRAIN / f"seed-{seed}/lr-0.0003/scratch/best.pt"
        require(file_digest(path) == entry["sha256"], "Checkpoint changed")
        with zipfile.ZipFile(path.with_name("source.zip")) as z:
            for name in z.namelist():
                if name.startswith(("src/data/", "src/model/", "src/models/")):
                    require(Path(name).read_bytes() == z.read(name), "Source changed")
        state = torch.load(path, map_location="cpu", weights_only=False)
        cfg = OmegaConf.create(state["config"])
        require(
            cfg.seed == seed
            and cfg.views == VIEW
            and cfg.spectral.objective == "none"
            and state["epoch"] + 1 == entry["selected_epoch"],
            "Unexpected checkpoint",
        )
        model = build_model(cfg, download_weights=False)
        model.load_state_dict(state["model"])
        models[seed] = (
            model.eval()
            .requires_grad_(False)
            .to(device, memory_format=torch.channels_last)
        )
    plan = {
        k: prev[k]
        for k in (
            "protocol_sha256",
            "manifests",
            "checkpoints",
            "seeds",
            "views",
            "target_fpr",
            "primary_suite",
            "primary_metric",
            "bootstrap",
            "bootstrap_seed",
        )
    }
    plan.update(
        code_sha256=file_digest(__file__),
        device=device,
        methods=list(METHODS),
        baseline="center_high",
        penalty_bits=PENALTY,
        selection="Prior 5x5 native grid. Greedy entropy minus maximum pairwise intersection fraction times penalty_bits. No duplicate locations.",
        pooling="Average projected features of available distinct crops before fusion.",
        primary_contrasts=[
            ["top_2", "center_high"],
            ["diverse_2", "top_2"],
            ["center_best_random", "center_best"],
            ["diverse_3", "diverse_2"],
            ["diverse_4", "diverse_3"],
            ["diverse_8", "diverse_4"],
        ],
        random="One hash-seeded permutation per sample reused across seeds and budgets.",
        secondary="All remaining comparisons are exploratory. Original center thresholds are a secondary sensitivity check.",
    )
    freeze(OUT / "plan.json", plan)
    return models, plan


def thresholds(plan):
    path = OUT / "calibration.jsonl"
    require(
        file_digest(path) == load(OUT / "calibration-complete.json")["sha256"],
        "Calibration changed",
    )
    rows = list(map(json.loads, path.read_text().splitlines()))
    require(len(rows) == 1000, "Incomplete calibration")
    return {
        str(s): {
            k: select_threshold(
                [
                    dict(
                        target=r["target"],
                        group_id=r["group_id"],
                        score=r["scores"][str(s)][k][0],
                    )
                    for r in rows
                ],
                plan["target_fpr"],
            )
            for k in METHODS
        }
        for s in SEEDS
    }


def stage(name, models, plan):
    path = OUT / f"{name}.jsonl"
    stamp = OUT / f"{name}-complete.json"
    gate = OUT / "thresholds-frozen.json"
    if name == "test":
        require(load(gate)["thresholds"] == thresholds(plan), "Unverified thresholds")
    if stamp.exists():
        require(file_digest(path) == load(stamp)["sha256"], "Stage changed")
        return
    require(name == "test" or not gate.exists(), "Calibration is frozen")
    records = read_manifest(DATA / f"{name}.jsonl")
    require(
        len(records)
        == len({r["group_id"] for r in records})
        == {"calibration": 1000, "test": 4000}[name],
        "Invalid cohort",
    )
    if name == "test":
        require(
            not {r["group_id"] for r in records}.intersection(
                json.loads(line)["group_id"]
                for line in (OUT / "calibration.jsonl").read_text().splitlines()
            ),
            "Cohort overlap",
        )
    views = ImageViews(**VIEW, seed=17, training=False)
    started = now()
    tick = time.monotonic()
    tmp = path.with_suffix(".partial")
    print(name, started, flush=True)
    with tmp.open("w") as f, ThreadPoolExecutor(max_workers=3) as pool:

        def submit(i):
            return [pool.submit(process, r, views) for r in records[i : i + BATCH]]

        pending = submit(0)
        for i in range(0, len(records), BATCH):
            items = [future.result() for future in pending]
            pending = submit(i + BATCH)
            batch = assemble(items, plan["device"])
            for s, model in models.items():
                for r, scores in zip(
                    batch[0], predict(model, batch, i == 0), strict=True
                ):
                    r["scores"][str(s)] = dict(zip(METHODS, scores, strict=True))
            for r in batch[0]:
                f.write(json.dumps(r) + "\n")
            if i % 300 == 0 or i + len(items) == len(records):
                f.flush()
                print(
                    f"{name} {i+len(items)}/{len(records)} ({time.monotonic()-tick:.1f}s)",
                    flush=True,
                )
    tmp.replace(path)
    write_json(
        stamp,
        dict(
            start=started,
            completed=now(),
            sha256=file_digest(path),
            samples=len(records),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    device = parser.parse_args().device
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if device == "cuda":
        print(torch.cuda.get_device_name(0), flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    models, plan = prepare(device)
    stage("calibration", models, plan)
    gate = OUT / "thresholds-frozen.json"
    require(
        gate.exists() or not list(OUT.glob("test.*")),
        "Test artifacts predate calibration",
    )
    settings = thresholds(plan)
    freeze(
        gate,
        dict(
            plan_sha256=file_digest(OUT / "plan.json"),
            calibration_sha256=file_digest(OUT / "calibration.jsonl"),
            thresholds=settings,
            frozen_at=load(gate)["frozen_at"] if gate.exists() else now(),
        ),
    )
    print(
        "Frozen",
        len(SEEDS) * len(METHODS),
        "thresholds",
        load(gate)["frozen_at"],
        flush=True,
    )
    stage("test", models, plan)
    for entry in plan["checkpoints"].values():
        require(
            file_digest(entry["path"]) == entry["sha256"], "Training checkpoint changed"
        )
    require(
        load(OUT / "calibration-complete.json")["completed"]
        <= load(gate)["frozen_at"]
        <= load(OUT / "test-complete.json")["start"],
        "Stage order",
    )
    print("Inference verified", flush=True)


if __name__ == "__main__":
    main()
