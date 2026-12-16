"""Evaluate frozen detectors on the existing Midjourney/COCO cohorts.
From repository root: PYTHONPATH=. .venv/bin/python outputs/patch-selection-holdout/run.py
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

from src.data.dataset import file_digest, read_manifest
from src.data.holdout import SUITES, write_json
from src.data.jpeg import image_codec, resolution_stratum
from src.data.views import ImageViews, canonical_image, image_tensor
from src.holdout_evaluation import select_threshold
from src.model.model import build_model

OUT = Path("outputs/patch-selection-holdout")
DATA = Path("data/holdout-midjourney-coco")
TRAIN = Path("outputs/branch-pretraining-lr")
PREVIOUS = Path("doc/branch_holdout_results")
SEEDS = (17, 29, 43)
SINGLE = ("center", "max_entropy", "min_entropy", "random")
METHODS = SINGLE + ("center_max", "center_random")
VIEW = dict(
    global_size=128, local_size=128, patches=1, geometry="shared_square", border_trim=2
)
BATCH = 6


def now():
    return datetime.now(timezone.utc).isoformat()


def load(path):
    return json.loads(path.read_text())


def freeze(path, obj):
    if path.exists():
        if load(path) != obj:
            raise ValueError(f"Different frozen inputs or settings at {path}")
    else:
        write_json(path, obj)


def prepare():
    prior = load(PREVIOUS / "plan.json")
    assert file_digest(DATA / "protocol.json") == prior["protocol_sha256"]
    protocol = load(DATA / "protocol.json")
    for name, h in prior["manifests"].items():
        assert file_digest(DATA / name) == h == protocol["manifests"][name]
    assert protocol["suites"] == {k: list(v) for k, v in SUITES.items()}
    info = {
        r["seed"]: r for r in prior["models"] if r["variant"] == "lr-0.0003/scratch"
    }
    assert set(info) == set(SEEDS)
    models, checkpoints = {}, {}
    for seed in SEEDS:
        spec = info[seed]
        folder = TRAIN / spec["name"]
        src = folder / "best.pt"
        assert file_digest(src) == spec["checkpoint_sha256"]
        with zipfile.ZipFile(folder / "source.zip") as archive:
            for name in archive.namelist():
                if name.startswith(("src/model/", "src/models/", "src/data/")):
                    assert Path(name).read_bytes() == archive.read(name), name
        dst = OUT / f"seed-{seed}.pt"
        if not dst.exists():
            shutil.copyfile(src, dst)
        assert file_digest(dst) == spec["checkpoint_sha256"]
        state = torch.load(dst, map_location="cpu", weights_only=False)
        cfg = OmegaConf.create(state["config"])
        assert cfg.seed == seed and cfg.views == VIEW and cfg.optimizer.lr == 0.0003
        assert cfg.branch.recipe == "scratch" and cfg.spectral.objective == "none"
        assert state["best_value"] == spec["selected_val_macro_auroc"]
        assert state["epoch"] + 1 == spec["selected_epoch"]
        assert state["data_fingerprint"] == spec["data_fingerprint"]
        model = build_model(cfg, download_weights=False)
        model.load_state_dict(state["model"])
        assert model.reference is None
        models[seed] = (
            model.eval().requires_grad_(False).to(memory_format=torch.channels_last)
        )
        checkpoints[str(seed)] = {
            "path": str(src),
            "sha256": file_digest(dst),
            "selected_epoch": spec["selected_epoch"],
        }
    plan = dict(
        checkpoints=checkpoints,
        code_sha256=file_digest(Path(__file__)),
        protocol_sha256=prior["protocol_sha256"],
        manifests=prior["manifests"],
        methods=list(METHODS),
        seeds=list(SEEDS),
        views=VIEW,
        device="cpu",
        target_fpr=0.01,
        bootstrap=1000,
        bootstrap_seed=71,
        baseline="center",
        primary_suite="both_ood",
        primary_metric="fused AUROC",
        selection="5x5 center-aligned grid in the shared square, 8px offsets. Grayscale Shannon entropy. Ties prefer center. Random location from validation sample-ID hash rule.",
        pooling="Equal mean of projected local features, once per distinct patch. Single global view.",
        secondary="Original center thresholds for all policies. Random single and center+random controls.",
    )
    freeze(OUT / "plan.json", plan)
    return models, plan


def choose(image, sample_id, source, center):
    sx, sy, sw, sh = source
    x, y, w, h = center
    assert sw == sh and w == h == 128 and x - sx == y - sy == (sw - w) // 2
    max_step = (x - sx) // 8
    offsets = {8 * round(i * max_step / 2) for i in range(-2, 3)}
    coords = sorted(
        ((x + dx, y + dy) for dx, dy in product(offsets, repeat=2)),
        key=lambda p: ((p[0] - x) ** 2 + (p[1] - y) ** 2, p),
    )
    assert coords[0] == (x, y)
    luma = np.asarray(image.convert("L"), dtype=np.int16)
    entropy = []
    for px, py in coords:
        assert sx <= px <= sx + sw - w and sy <= py <= sy + sh - h
        z = luma[py : py + h, px : px + w]
        counts = np.bincount(z.ravel(), minlength=256)
        p = counts[counts > 0] / z.size
        entropy.append(float(-p @ np.log2(p)))
    rng = np.random.default_rng(
        int(sha256(("patch-v1:" + sample_id).encode()).hexdigest()[:16], 16)
    )
    ids = [
        0,
        int(np.argmax(entropy)),
        int(np.argmin(entropy)),
        int(rng.integers(len(coords))),
    ]
    return len(coords), {
        k: dict(xy=coords[i], entropy=entropy[i]) for k, i in zip(SINGLE, ids)
    }


def batch_for(records, views):
    meta, globals_, patches, indices = [], [], [], []
    for r in records:
        with Image.open(r["path"]) as raw:
            codec = image_codec(raw)
            image = canonical_image(raw)
        base = views(image, r["sample_id"])
        assert base["local_mask"].tolist() == [True]
        source = base["source_crop_box"].tolist()
        center = base["crop_boxes"][0].tolist()
        n, choices = choose(image, r["sample_id"], source, center)
        lookup = {}
        for k in SINGLE:
            xy = choices[k]["xy"]
            if xy not in lookup:
                lookup[xy] = len(patches)
                x, y = xy
                patches.append(image_tensor(image.crop((x, y, x + 128, y + 128))))
        ids = [lookup[choices[k]["xy"]] for k in SINGLE]
        assert torch.equal(patches[ids[0]], base["local"][0])
        indices.append(ids)
        globals_.append(base["global"])
        meta.append(
            dict(
                sample_id=r["sample_id"],
                group_id=r["group_id"],
                source_domain=r["source_domain"],
                generator_family=r.get("generator_family") or "real",
                target=r["label"],
                cohort=r.get("cohort", "calibration"),
                **codec,
                native_resolution=resolution_stratum(*image.size),
                source=source,
                candidates=n,
                choices=choices,
                scores={},
            )
        )
    return (
        meta,
        torch.stack(globals_).contiguous(memory_format=torch.channels_last),
        torch.stack(patches).contiguous(memory_format=torch.channels_last),
        torch.tensor(indices),
    )


@torch.inference_mode()
def infer(model, g, patches, ids, verify):
    # This is DualResolutionDetector.forward with reuse of identical encodings.
    glob = model.global_projection(model.global_encoder(g))
    local = model.local_projection(model.local_encoder(patches))[ids]
    pooled = torch.stack(
        [
            local[:, 0],
            local[:, 1],
            local[:, 2],
            local[:, 3],
            (local[:, 0] + local[:, 1]) / 2,
            (local[:, 0] + local[:, 3]) / 2,
        ],
        dim=1,
    )
    combo = torch.cat([glob[:, None, :].expand_as(pooled), pooled], dim=2)
    logits = model.fusion_head(combo)
    local_logits = model.local_head(pooled)
    if verify:
        for k, cols in enumerate(([0], [1], [2], [3], [0, 1], [0, 3])):
            # Also exercise a masked duplicate for images having no second location.
            selected = ids[:, cols]
            mask = torch.ones_like(selected, dtype=torch.bool)
            if len(cols) == 2:
                mask[:, 1] = selected[:, 0] != selected[:, 1]
            ref = model({"global": g, "local": patches[selected], "local_mask": mask})
            for key, actual in (("logits", logits), ("local_logits", local_logits)):
                torch.testing.assert_close(actual[:, k], ref[key], atol=1e-4, rtol=1e-4)
    scores = torch.stack(
        [logits.softmax(-1)[..., 1], local_logits.softmax(-1)[..., 1]], dim=-1
    )
    assert scores.isfinite().all()
    return scores.tolist()


def run_stage(stage, models, plan):
    gate = OUT / "thresholds-frozen.json"
    if stage == "test":
        assert gate.is_file() and load(gate)["thresholds"] == thresholds(plan)
    path = OUT / f"{stage}.jsonl"
    stamp = OUT / f"{stage}-complete.json"
    if stamp.exists():
        assert load(stamp)["sha256"] == file_digest(path)
        return
    assert stage == "test" or not gate.exists()
    started = now()
    records = read_manifest(DATA / f"{stage}.jsonl")
    assert (
        len(records)
        == len({r["group_id"] for r in records})
        == {"test": 4000, "calibration": 1000}[stage]
    )
    if stage == "test":
        assert not {r["group_id"] for r in records}.intersection(
            r["group_id"]
            for r in map(
                json.loads, (OUT / "calibration.jsonl").read_text().splitlines()
            )
        )
    views = ImageViews(**VIEW, seed=17, training=False)
    tick = time.monotonic()
    tmp = path.with_suffix(".partial")
    print(stage, started, flush=True)
    with tmp.open("w") as f, ThreadPoolExecutor(max_workers=3) as pool:
        for i in range(0, len(records), BATCH):
            rows, g, patches, ids = batch_for(records[i : i + BATCH], views)
            tasks = {
                s: pool.submit(infer, m, g, patches, ids, i == 0)
                for s, m in models.items()
            }
            for seed, task in tasks.items():
                for row, scores in zip(rows, task.result()):
                    row["scores"][str(seed)] = dict(zip(METHODS, scores))
            for row in rows:
                f.write(json.dumps(row) + "\n")
            if i % 300 == 0 or i + len(rows) == len(records):
                f.flush()
                print(
                    f"{stage} {i+len(rows)}/{len(records)} ({time.monotonic()-tick:.1f}s)",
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


def thresholds(plan):
    path = OUT / "calibration.jsonl"
    assert file_digest(path) == load(OUT / "calibration-complete.json")["sha256"]
    rows = list(map(json.loads, path.read_text().splitlines()))
    assert len(rows) == 1000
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


def main():
    if not __debug__:
        raise RuntimeError("Checks require Python without -O")
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    models, plan = prepare()
    run_stage("calibration", models, plan)
    gate = OUT / "thresholds-frozen.json"
    if not gate.exists():
        assert not (OUT / "test.partial").exists() and not (OUT / "test.jsonl").exists()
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
    run_stage("test", models, plan)
    for seed, r in plan["checkpoints"].items():
        assert (
            file_digest(r["path"])
            == r["sha256"]
            == file_digest(OUT / f"seed-{seed}.pt")
        )
    assert (
        load(OUT / "calibration-complete.json")["completed"]
        <= load(gate)["frozen_at"]
        <= load(OUT / "test-complete.json")["start"]
    )
    print("Inference and checkpoint verification complete.", flush=True)


if __name__ == "__main__":
    main()
