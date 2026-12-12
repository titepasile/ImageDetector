"""Short development-only replay: initialization vs training randomness.

No production checkpoint or holdout artifact is modified. No test images are read.
"""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from omegaconf import OmegaConf
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score

from src.data.dataset import DetectionDataset
from src.data.views import ImageViews, view_policy
from src.model.model import build_model
from src.runtime import move_batch, seed_everything
from src.training import detection_loss, make_loader

OUT = ROOT / "outputs/holdout-instability"
OUT.mkdir(parents=True, exist_ok=True)
RUN = ROOT / "outputs/holdout-midjourney-coco"
CASES = [
    ("init17_random17", 17, 17, 0.001, False),
    ("init17_random29", 17, 29, 0.001, False),
    ("init29_random17", 29, 17, 0.001, False),
    ("init29_random29", 29, 29, 0.001, False),
    ("init43_random43", 43, 43, 0.001, False),
    ("init29_random29_leaky", 29, 29, 0.001, True),
    ("init29_random29_lr3e4", 29, 29, 0.0003, False),
]


def write_json(path, obj):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(obj, indent=2) + "\n")
    temporary.replace(path)


def sampled(rows, per_family, real_count):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row.get("generator_family") or "real"].append(row)
    result = []
    for family, bucket in sorted(buckets.items()):
        bucket = sorted(
            bucket, key=lambda r: hashlib.sha256(r["sample_id"].encode()).hexdigest()
        )
        result += bucket[: real_count if family == "real" else per_family]
    return result


@torch.inference_mode()
def evaluate_probe(model, loader, device, full=False):
    model.eval()
    outputs = defaultdict(list)
    local_pre, local_post = [], []
    handles = [
        model.local_projection[1].register_forward_hook(
            lambda m, i, o: local_pre.append(o.detach().cpu())
        ),
        model.local_projection[2].register_forward_hook(
            lambda m, i, o: local_post.append(o.detach().cpu())
        ),
    ]
    labels = []
    for batch in loader:
        prediction = model(move_batch(batch, device))
        for key in ["logits", "global_logits", "local_logits"]:
            outputs[key].append(prediction[key].detach().cpu())
        labels += batch["target"].tolist()
    for handle in handles:
        handle.remove()
    pre = torch.cat(local_pre)
    post = torch.cat(local_post)
    result = {
        "no_positive_preactivation_fraction": float(
            (pre.max(0).values <= 0).float().mean()
        ),
        "zero_local_unit_fraction": float(
            (post.abs().max(0).values < 1e-10).float().mean()
        ),
        "local_feature_std": float(post.std(0, unbiased=False).mean()),
    }
    for key, values in outputs.items():
        scores = torch.cat(values).softmax(1)[:, 1].numpy()
        result[key + "_auroc"] = float(roc_auc_score(labels, scores))
    model.train()
    return result


def gradient_norm(module):
    values = [
        p.grad.detach().square().sum()
        for p in module.parameters()
        if p.grad is not None
    ]
    return float(torch.stack(values).sum().sqrt()) if values else 0.0


def main():
    cfg = OmegaConf.load(RUN / "seed-17/dual/config.yaml")
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.loader.workers = 2
    inventory = json.loads((RUN / "seed-17/dual/inventory.json").read_text())
    assert all(
        r.get("generator_family") != "Midjourney"
        and not r["source_domain"].startswith("coco")
        for rows in inventory.values()
        for r in rows
    )
    probe_rows = sampled(inventory["train"], 32, 192)
    val_rows = inventory["val_id"]
    probe_dataset = DetectionDataset(
        probe_rows,
        ImageViews(
            cfg.views.global_size,
            cfg.views.local_size,
            1,
            17,
            training=False,
            **view_policy(cfg.views)
        ),
    )
    val_dataset = DetectionDataset(
        val_rows,
        ImageViews(
            cfg.views.global_size,
            cfg.views.local_size,
            1,
            17,
            training=False,
            **view_policy(cfg.views)
        ),
    )
    device = torch.device(cfg.device)
    report = {
        "steps": 256,
        "training_images_per_case": 4096,
        "fixed_training_probe_images": len(probe_rows),
        "validation_images": len(val_rows),
        "notes": [
            "Post-hoc development-only diagnostic, not a tuned or final experiment.",
            "Initialization seed sets weights; randomness seed sets crops, ordering, and dropout.",
            "256 steps are less than one original training epoch and cannot establish long-run recovery.",
        ],
        "cases": {},
    }
    for name, initial_seed, randomness_seed, lr, leaky in CASES:
        print("Starting", name, flush=True)
        seed_everything(initial_seed, True, 1)
        model = build_model(cfg, download_weights=False).to(device)
        if leaky:
            model.local_projection[2] = nn.LeakyReLU(0.1)
        cfg.seed = randomness_seed
        seed_everything(randomness_seed, True, 1)
        train = DetectionDataset(
            inventory["train"],
            ImageViews(
                cfg.views.global_size,
                cfg.views.local_size,
                1,
                randomness_seed,
                training=True,
                **view_policy(cfg.views)
            ),
        )
        train_loader = make_loader(train, cfg, epoch=0, training=True)
        probe_loader = make_loader(probe_dataset, cfg)
        val_loader = make_loader(val_dataset, cfg)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=cfg.optimizer.weight_decay
        )
        result = {
            "initialization_seed": initial_seed,
            "randomness_seed": randomness_seed,
            "learning_rate": lr,
            "local_projection_activation": "LeakyReLU(0.1)" if leaky else "ReLU",
            "probes": {"0": evaluate_probe(model, probe_loader, device)},
            "gradients": [],
        }
        losses = []
        started = time.monotonic()
        model.train()
        for step, batch in enumerate(train_loader, 1):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            output = model(batch)
            loss = detection_loss(output, batch, cfg.loss)
            assert torch.isfinite(loss)
            loss.backward()
            if step <= 4 or step % 16 == 0:
                result["gradients"].append(
                    {
                        "step": step,
                        "global_encoder_norm": gradient_norm(model.global_encoder),
                        "local_encoder_norm": gradient_norm(model.local_encoder),
                        "local_projection_norm": gradient_norm(model.local_projection),
                    }
                )
            norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.optimizer.clip_grad)
            optimizer.step()
            losses.append(float(loss.detach()))
            if step in [16, 64, 128, 256]:
                result["probes"][str(step)] = evaluate_probe(
                    model, probe_loader, device
                )
                result["probes"][str(step)]["recent_train_loss"] = float(
                    np.mean(losses[-16:])
                )
                print(name, step, result["probes"][str(step)], flush=True)
            if step == 256:
                break
        result["validation"] = evaluate_probe(model, val_loader, device)
        result["seconds"] = time.monotonic() - started
        report["cases"][name] = result
        write_json(OUT / "replay.json", report)
        print("Finished", name, result["validation"], flush=True)
        del model, optimizer, train_loader
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
