"""Read-only frozen-feature probes and gradient diagnostics on development data."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from src.data.dataset import DetectionDataset
from src.data.views import ImageViews, view_policy
from src.prediction import load_detector
from src.runtime import move_batch, seed_everything
from src.training import make_loader

OUT = ROOT / "outputs/holdout-instability"
OUT.mkdir(parents=True, exist_ok=True)
RUN = ROOT / "outputs/holdout-midjourney-coco"


def dataset(rows, cfg):
    return DetectionDataset(
        rows, ImageViews(128, 128, 1, 17, training=False, **view_policy(cfg.views))
    )


@torch.inference_mode()
def features(model, loader, device):
    model.eval()
    values = defaultdict(list)
    labels = []
    for batch in loader:
        batch = move_batch(batch, device)
        raw = model.local_encoder(batch["local"][:, 0])
        norm = model.local_projection[0](raw)
        projected = model.local_projection(raw)
        for name, x in [("raw", raw), ("normalized", norm), ("projected", projected)]:
            values[name].append(x.cpu().numpy())
        labels += batch["target"].cpu().tolist()
    return {k: np.concatenate(v) for k, v in values.items()}, np.asarray(labels)


def grad_vector(loss, params, retain=True):
    grads = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
    return torch.cat(
        [
            (g if g is not None else torch.zeros_like(p)).flatten()
            for g, p in zip(grads, params)
        ]
    )


def gradient_probe(model, loader, device):
    model.train()
    records = []
    for i, batch in enumerate(loader):
        if i == 8:
            break
        torch.manual_seed(123 + i)
        torch.cuda.manual_seed_all(123 + i)
        batch = move_batch(batch, device)
        out = model(batch)
        fused = F.cross_entropy(out["logits"], batch["target"])
        auxiliary = 0.1 * F.cross_entropy(out["local_logits"], batch["target"])
        local_params = list(model.local_encoder.parameters())
        global_params = list(model.global_encoder.parameters())
        lf = grad_vector(fused, local_params)
        la = grad_vector(auxiliary, local_params)
        gf = grad_vector(fused, global_params, retain=False)
        records.append(
            {
                "local_fused_norm": float(lf.norm()),
                "local_aux_weighted_norm": float(la.norm()),
                "global_fused_norm": float(gf.norm()),
                "local_gradient_cosine_fused_aux": float(
                    (lf @ la) / (lf.norm() * la.norm()).clamp_min(1e-30)
                ),
            }
        )
    return {k: float(np.mean([r[k] for r in records])) for k in records[0]}


def main():
    seed_everything(17, True, 1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inventory = json.loads((RUN / "seed-17/dual/inventory.json").read_text())
    buckets = defaultdict(list)
    for r in inventory["train"]:
        buckets[r.get("generator_family") or "real"].append(r)
    train = []
    for family, rows in sorted(buckets.items()):
        train += sorted(
            rows, key=lambda r: hashlib.sha256(r["sample_id"].encode()).hexdigest()
        )[: 384 if family == "real" else 64]
    report = {
        "training_probe_images": len(train),
        "validation_images": len(inventory["val_id"]),
        "classifier": "StandardScaler + LogisticRegression(C=1, balanced classes, max_iter=2000); same fixed choice for all runs",
        "notes": [
            "Only the probe classifier is fitted; the detector and original checkpoints are unchanged.",
            "Gradient values are means over eight fixed shuffled 16-image training batches, using center crops and training-mode BN/dropout.",
        ],
        "runs": {},
    }
    for seed in [17, 29, 43]:
        print("Frozen feature probe", seed, flush=True)
        model, cfg, state = load_detector(RUN / f"seed-{seed}/dual/best.pt", device)
        cfg.device = str(device)
        cfg.seed = 17
        cfg.loader.workers = 2
        train_loader = make_loader(dataset(train, cfg), cfg)
        val_loader = make_loader(dataset(inventory["val_id"], cfg), cfg)
        x, y = features(model, train_loader, device)
        vx, vy = features(model, val_loader, device)
        run = {}
        for name in x:
            probe = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1, max_iter=2000, class_weight="balanced"),
            )
            probe.fit(x[name], y)
            run[name + "_linear_auroc"] = float(
                roc_auc_score(vy, probe.predict_proba(vx[name])[:, 1])
            )
        run["gradients"] = gradient_probe(
            model, make_loader(dataset(train, cfg), cfg, training=True), device
        )
        report["runs"][str(seed)] = run
        (OUT / "linear-probe.json").write_text(json.dumps(report, indent=2) + "\n")
        print(seed, run, flush=True)
        del model, state
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
