"""One-time cache of frozen projected features for the adaptive patch experiment."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf

from doc.patch_selection.multipatch.evaluate import grid, overlap, require
from doc.patch_selection.holdout.run import DATA, VIEW, load, now
from src.data.dataset import read_manifest, file_digest
from src.data.holdout import write_json
from src.data.views import ImageViews, canonical_image
from src.model.model import build_model

HERE = Path(__file__).resolve().parent
OUT = Path("outputs/patch-rl-seed17")
REFERENCE = HERE.parent / "multipatch"
PLAN = load(REFERENCE / "plan.json")
ENTRY = PLAN["checkpoints"]["17"]
SLOTS = 25
GRID = ImageViews(**VIEW, training=False, seed=17)


def detector(device="cpu"):
    require(file_digest(ENTRY["path"]) == ENTRY["sha256"], "Changed checkpoint")
    state = torch.load(ENTRY["path"], map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(state["config"])
    require(
        cfg.seed == 17
        and cfg.views == VIEW
        and cfg.spectral.objective == "none"
        and state["epoch"] + 1 == ENTRY["selected_epoch"],
        "Unexpected detector",
    )
    model = build_model(cfg, download_weights=False)
    model.load_state_dict(state["model"])
    return (
        model.eval().requires_grad_(False).to(device, memory_format=torch.channels_last)
    )


def cpu_views(record):
    with Image.open(record["path"]) as raw:
        image = canonical_image(raw)
    base = GRID(image, record["sample_id"])
    source = base["source_crop_box"].tolist()
    center = base["crop_boxes"][0].tolist()
    coords, h = grid(image, source, center)
    rgb = np.asarray(image)
    gray = np.asarray(image.convert("L"), dtype=np.int16)
    texture = []
    for x, y in coords:
        z = gray[y : y + 128, x : x + 128]
        texture.append(
            (np.abs(np.diff(z, axis=0)).mean() + np.abs(np.diff(z, axis=1)).mean()) / 2
        )
    # Proxies are available up front. No local network is called here.
    features = np.column_stack((h, texture, (coords - coords[0]) / 128))
    return base["global"], rgb, coords, features, overlap(coords)


def patch_pixels(rgb, coords):
    return np.stack([rgb[y : y + 128, x : x + 128] for x, y in coords])


def prepare_row(record):
    g, rgb, coords, features, common = cpu_views(record)
    return g, patch_pixels(rgb, coords), features, common


def cache_path(stage):
    return OUT / f"{stage}.pt"


def get_cache(stage):
    path = cache_path(stage)
    meta = load(path.with_suffix(".json"))
    require(
        meta["checkpoint"] == ENTRY["sha256"]
        and meta["features_sha256"] == file_digest(path)
        and meta["code_sha256"] == file_digest(__file__)
        and meta["manifest_sha256"] == PLAN["manifests"][stage + ".jsonl"],
        "Cache provenance mismatch",
    )
    return torch.load(path, map_location="cpu", weights_only=True)


def check_gate():
    gate = load(OUT / "thresholds-frozen.json")
    require(
        gate["policy_manifest"] == file_digest(OUT / "policies.json")
        and gate["calibration_sha256"] == file_digest(OUT / "calibration-results.json")
        and gate["checkpoint"] == ENTRY["sha256"],
        "Invalid evaluation barrier",
    )


@torch.inference_mode()
def encode(model, records, device):
    n = len(records)
    features = dict(
        g=torch.zeros(n, 128),
        local=torch.zeros(n, SLOTS, 128),
        cheap=torch.zeros(n, SLOTS, 4),
        overlap=torch.zeros(n, SLOTS, SLOTS),
        valid=torch.zeros(n, SLOTS, dtype=torch.bool),
        y=torch.tensor([r["label"] for r in records], dtype=torch.long),
    )
    for key in ("sample_id", "group_id", "split", "generator_family", "cohort"):
        features[key] = [r.get(key) for r in records]
    batch = 12
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=3) as pool:

        def submit(i):
            return [pool.submit(prepare_row, r) for r in records[i : i + batch]]

        pending = submit(0)
        for i in range(0, n, batch):
            items = [p.result() for p in pending]
            pending = submit(i + batch)
            g, patches, cheap, common = zip(*items)
            images = torch.stack(g).to(device)
            pixels = (
                torch.from_numpy(np.concatenate(patches))
                .to(device)
                .permute(0, 3, 1, 2)
                .float()
                / 255
            )
            glob = model.global_projection(model.global_encoder(images))
            local = torch.cat(
                [
                    model.local_projection(model.local_encoder(a))
                    for a in pixels.split(48)
                ]
            )
            if i == 0:
                for k in (1, 3, 8):
                    count = min(k, len(patches[0]))
                    sample = model(
                        {
                            "global": images[:1],
                            "local": pixels[:count].unsqueeze(0),
                            "local_mask": torch.ones(
                                1, count, dtype=torch.bool, device=device
                            ),
                        }
                    )
                    logits = model.fusion_head(
                        torch.cat(
                            [glob[:1], local[:count].mean(0, keepdim=True)], dim=1
                        )
                    )
                    torch.testing.assert_close(
                        logits, sample["logits"], atol=1e-4, rtol=1e-4
                    )
            features["g"][i : i + len(items)] = glob.cpu()
            vectors = local.cpu().split([len(p) for p in patches])
            for j, (v, c, o) in enumerate(zip(vectors, cheap, common), i):
                k = len(v)
                features["local"][j, :k] = v
                features["cheap"][j, :k] = torch.from_numpy(c)
                features["overlap"][j, :k, :k] = torch.from_numpy(o)
                features["valid"][j, :k] = True
            if i % 1200 == 0 or i + len(items) == n:
                print(
                    f"{i+len(items)}/{n} images ({time.monotonic()-start:.1f}s)",
                    flush=True,
                )
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stages", nargs="+", choices=["development", "calibration", "test"]
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    model = detector(args.device)
    for stage in args.stages:
        if stage == "test":
            check_gate()
        path = cache_path(stage)
        if path.with_suffix(".json").exists():
            get_cache(stage)
            print(stage, "already verified", flush=True)
            continue
        started = now()
        manifest = DATA / f"{stage}.jsonl"
        require(
            file_digest(manifest) == PLAN["manifests"][manifest.name],
            "Manifest changed",
        )
        records = read_manifest(manifest)
        require(
            len(records)
            == len({r["group_id"] for r in records})
            == {"development": 19382, "calibration": 1000, "test": 4000}[stage],
            "Unexpected cohort",
        )
        print(stage, started, flush=True)
        features = encode(model, records, args.device)
        tmp = path.with_suffix(".partial")
        torch.save(features, tmp)
        tmp.replace(path)
        write_json(
            path.with_suffix(".json"),
            dict(
                start=started,
                end=now(),
                checkpoint=ENTRY["sha256"],
                manifest_sha256=file_digest(manifest),
                code_sha256=file_digest(__file__),
                features_sha256=file_digest(path),
                images=len(records),
                device=args.device,
            ),
        )
    require(file_digest(ENTRY["path"]) == ENTRY["sha256"], "Checkpoint modified")


if __name__ == "__main__":
    main()
