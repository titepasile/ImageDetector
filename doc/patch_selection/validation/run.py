"""One-crop inference experiment on the development validation split only.

Run from the repository root with
PYTHONPATH=. .venv/bin/python outputs/patch-selection-validation/run.py
"""

from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch
from torch.utils.data import DataLoader
from src.data.views import ImageViews, canonical_image, image_tensor, view_policy
from src.model.model import build_model

OUT = Path(__file__).resolve().parent
ROOT = Path("outputs/branch-pretraining-lr")
MANIFEST = Path("data/holdout-midjourney-coco/development.jsonl")
SEEDS = (17, 29, 43)
POLICIES = (
    "center",
    "random",
    "max_entropy",
    "min_entropy",
    "max_texture",
    "min_texture",
)
HEADS = ("global", "local", "fused")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def choose(image, sample_id, source, center):
    """Choose locations independently of all labels, predictions and model seeds."""
    sx, sy, sw, sh = source
    x, y, w, h = center
    assert sw == sh and w == h == 128 and x - sx == y - sy == (sw - w) // 2
    # Up to 5 positions per axis, moving by multiples of 8 for JPEG alignment.
    max_step = (x - sx) // 8
    offsets = {8 * round(i * max_step / 2) for i in range(-2, 3)}
    coords = sorted(
        ((x + dx, y + dy) for dx, dy in product(offsets, repeat=2)),
        key=lambda p: ((p[0] - x) ** 2 + (p[1] - y) ** 2, p),
    )
    assert coords[0] == (x, y)
    luma = np.asarray(image.convert("L"), dtype=np.int16)
    entropy, texture = [], []
    for px, py in coords:
        assert sx <= px <= sx + sw - w and sy <= py <= sy + sh - h
        z = luma[py : py + h, px : px + w]
        counts = np.bincount(z.ravel(), minlength=256)
        p = counts[counts > 0] / z.size
        entropy.append(float(-p @ np.log2(p)))
        texture.append(
            float(
                (np.abs(np.diff(z, axis=0)).mean() + np.abs(np.diff(z, axis=1)).mean())
                / 2
            )
        )
    rng = np.random.default_rng(
        int(sha256(("patch-v1:" + sample_id).encode()).hexdigest()[:16], 16)
    )
    selected = [
        0,
        int(rng.integers(len(coords))),
        int(np.argmax(entropy)),
        int(np.argmin(entropy)),
        int(np.argmax(texture)),
        int(np.argmin(texture)),
    ]
    info = {
        key: {"xy": coords[j], "entropy": entropy[j], "texture": texture[j]}
        for key, j in zip(POLICIES, selected)
    }
    return len(coords), info


class Validation:
    def __init__(self, cfg):
        self.rows = [
            r
            for r in map(json.loads, MANIFEST.read_text().splitlines())
            if r["split"] == cfg.data.val_split
        ]
        assert cfg.data.val_split == "val_id"
        assert len(self.rows) == len({r["sample_id"] for r in self.rows})
        self.views = ImageViews(
            cfg.views.global_size,
            cfg.views.local_size,
            cfg.views.patches,
            cfg.seed,
            training=False,
            **view_policy(cfg.views),
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        path = MANIFEST.parent / r["path"]
        assert digest(path) == r["sha256"]
        with Image.open(path) as raw:
            image = canonical_image(raw)
        base = self.views(image, r["sample_id"])
        assert base["local_mask"].tolist() == [True]
        source = base["source_crop_box"].tolist()
        center = base["crop_boxes"][0].tolist()
        n, info = choose(image, r["sample_id"], source, center)
        patches = {}
        for policy in POLICIES:
            xy = info[policy]["xy"]
            if xy not in patches:
                x, y = xy
                patches[xy] = image_tensor(image.crop((x, y, x + 128, y + 128)))
        assert torch.equal(patches[tuple(center[:2])], base["local"][0])
        meta = {k: r[k] for k in ("sample_id", "group_id", "label", "generator_family")}
        meta.update(source=source, candidates=n, choices=info)
        return meta, base["global"], patches


def collate(items):
    out, globals_, locals_, indices = [], [], [], []
    for meta, whole, patches in items:
        lookup = {}
        for xy, patch in patches.items():
            lookup[xy] = len(locals_)
            globals_.append(whole)
            locals_.append(patch)
        out.append(meta)
        indices.append([lookup[meta["choices"][k]["xy"]] for k in POLICIES])
    return out, torch.stack(globals_), torch.stack(locals_), torch.tensor(indices)


@torch.inference_mode()
def run():
    start = time.monotonic()
    torch.set_num_threads(6)
    models, manifest = {}, {"manifest_sha256": digest(MANIFEST), "checkpoints": {}}
    cfg = None
    for seed in SEEDS:
        path = ROOT / f"seed-{seed}/lr-0.0003/scratch/best.pt"
        state = torch.load(path, map_location="cpu", weights_only=False)
        current = OmegaConf.create(state["config"])
        assert (current.seed, current.optimizer.lr, current.branch.recipe) == (
            seed,
            0.0003,
            "scratch",
        )
        assert current.views.patches == 1 and current.views.geometry == "shared_square"
        assert cfg is None or (cfg.views == current.views and cfg.data == current.data)
        cfg = current
        model = build_model(cfg, download_weights=False)
        model.load_state_dict(state["model"])
        models[seed] = (
            model.eval().requires_grad_(False).to(memory_format=torch.channels_last)
        )
        manifest["checkpoints"][seed] = {
            "path": str(path),
            "sha256": digest(path),
            "epoch": state["epoch"],
        }
    dataset = Validation(cfg)
    loader = DataLoader(dataset, batch_size=8, collate_fn=collate, num_workers=0)
    manifest.update(
        policies=POLICIES,
        heads=HEADS,
        views=OmegaConf.to_container(cfg.views),
        n=len(dataset),
        split=cfg.data.val_split,
        seeds=SEEDS,
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(manifest, flush=True)
    n, scored = 0, 0
    with (OUT / "predictions.jsonl").open("w") as stream:
        for meta, g, local, indices in loader:
            batch = {
                "global": g.contiguous(memory_format=torch.channels_last),
                "local": local.unsqueeze(1),
                "local_mask": torch.ones((len(local), 1), dtype=torch.bool),
            }
            for seed, model in models.items():
                out = model(batch)
                scores = torch.stack(
                    [
                        out[k].softmax(1)[:, 1]
                        for k in ("global_logits", "local_logits", "logits")
                    ],
                    dim=1,
                )[indices]
                assert (scores[:, :, 0] - scores[:, :1, 0]).abs().max() < 1e-5
                for row, values in zip(meta, scores.tolist()):
                    row.setdefault("scores", {})[seed] = dict(zip(POLICIES, values))
            for row in meta:
                stream.write(json.dumps(row) + "\n")
            scored += len(local)
            n += len(meta)
            if n % 240 == 0 or n == len(dataset) or n == 8:
                stream.flush()
                print(
                    f"{n}/{len(dataset)} images, {scored} distinct crops per seed, "
                    f"{time.monotonic() - start:.1f}s",
                    flush=True,
                )
    for record in manifest["checkpoints"].values():
        assert digest(Path(record["path"])) == record["sha256"]


if __name__ == "__main__":
    run()
