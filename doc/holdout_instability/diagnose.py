"""Development-only checkpoint diagnostics. Never changes checkpoint files."""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from omegaconf import OmegaConf
import torch
from torch import nn
from sklearn.metrics import roc_auc_score

from src.data.dataset import DetectionDataset, file_digest
from src.data.views import ImageViews, view_policy
from src.model.model import build_model
from src.prediction import load_detector
from src.runtime import move_batch, seed_everything
from src.training import make_loader

OUT = ROOT / "outputs/holdout-instability"
OUT.mkdir(parents=True, exist_ok=True)
RUN = ROOT / "outputs/holdout-midjourney-coco"


def write_json(path, obj):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(obj, indent=2) + "\n")
    temporary.replace(path)


def tensor_digest(module):
    digest = hashlib.sha256()
    for key, tensor in module.state_dict().items():
        digest.update(key.encode())
        digest.update(tensor.cpu().numpy().tobytes())
    return digest.hexdigest()


def feature_stats(value):
    x = value.double()
    variance = x.var(0, unbiased=False)
    centered = x - x.mean(0)
    covariance = centered.T @ centered / len(x)
    spectrum = torch.linalg.eigvalsh(covariance).clamp_min(0)
    rank = spectrum.sum().square() / spectrum.square().sum().clamp_min(1e-30)
    return dict(
        zero_unit_fraction=float((x.abs().amax(0) < 1e-10).double().mean()),
        constant_unit_fraction=float((variance < 1e-12).double().mean()),
        zero_activation_fraction=float((x == 0).double().mean()),
        mean_feature_std=float(variance.sqrt().mean()),
        participation_rank=float(rank),
        mean_l2_norm=float(torch.linalg.vector_norm(x, dim=1).mean()),
    )


def summary(logits, labels, families):
    scores = logits.softmax(1)[:, 1].numpy()
    labels = np.asarray(labels)
    macro = []
    for family in sorted(set(families[labels == 1])):
        keep = (labels == 0) | (families == family)
        macro.append(roc_auc_score(labels[keep], scores[keep]))
    return dict(
        auroc=float(roc_auc_score(labels, scores)),
        macro_auroc=float(np.mean(macro)),
        accuracy=float(((scores >= 0.5) == labels).mean()),
        score_std=float(scores.std()),
    )


def dataset(records, cfg):
    return DetectionDataset(
        records,
        ImageViews(
            cfg.views.global_size,
            cfg.views.local_size,
            cfg.views.patches,
            17,
            training=False,
            **view_policy(cfg.views),
        ),
    )


@torch.inference_mode()
def probe(model, loader, device, batch_norm_mode=False):
    model.eval()
    if batch_norm_mode:
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.train()
                module.momentum = 0.0
    features = {}
    handles = []
    names = [
        "global_encoder",
        "local_encoder",
        "global_projection",
        "local_projection",
        "global_head.layers.1",
        "local_head.layers.1",
        "fusion_head.layers.1",
    ]
    if not batch_norm_mode:
        for name in names:
            features[name] = []

            def hook(module, inputs, output, name=name):
                features[name].append(output.detach().cpu())

            handles.append(model.get_submodule(name).register_forward_hook(hook))
    logits = {name: [] for name in ["logits", "global_logits", "local_logits"]}
    labels, families = [], []
    for batch in loader:
        assert batch["local_mask"].all()
        output = model(move_batch(batch, device))
        for name in logits:
            logits[name].append(output[name].cpu())
        labels += batch["target"].tolist()
        families += batch["generator_family"]
    for handle in handles:
        handle.remove()
    families = np.asarray(families)
    result = {
        name: summary(torch.cat(values), labels, families)
        for name, values in logits.items()
    }
    if features:
        features = {name: torch.cat(values) for name, values in features.items()}
        result["features"] = {
            name: feature_stats(value) for name, value in features.items()
        }
        global_features = features["global_projection"].to(device)
        local_features = features["local_projection"].to(device)
        for which in ["global", "local"]:
            g = (
                global_features.mean(0, keepdim=True).expand_as(global_features)
                if which == "global"
                else global_features
            )
            l = (
                local_features.mean(0, keepdim=True).expand_as(local_features)
                if which == "local"
                else local_features
            )
            fused = model.fusion_head(torch.cat([g, l], dim=1)).cpu()
            result[f"constant_{which}_branch"] = summary(fused, labels, families)
    model.eval()
    return result


def main():
    seed_everything(17, True, 1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inventories = {}
    identity = {}
    result = {
        "device": str(device),
        "scope": "Development validation only. Fixed center crops. No optimizer steps. Batch-statistics BN is a diagnostic, not a deployment recommendation.",
        "runs": {},
        "initialization": {},
    }
    reference_ids = None
    for seed in [17, 29, 43]:
        for variant in ["dual", "flow"]:
            folder = RUN / f"seed-{seed}" / variant
            inventory = json.loads((folder / "inventory.json").read_text())
            rows = inventory["val_id"]
            ids = [r["sample_id"] for r in rows]
            if reference_ids is None:
                reference_ids = ids
            assert ids == reference_ids
            assert all(
                r.get("generator_family") != "Midjourney"
                and not r["source_domain"].startswith("coco")
                for r in rows
            )
            inventories[f"{variant}/{seed}"] = inventory
            model, cfg, state = load_detector(folder / "best.pt", device)
            cfg.loader.workers = 2
            cfg.device = str(device)
            loader = make_loader(dataset(rows, cfg), cfg)
            print(
                f"Probe {variant} seed {seed}, {len(rows)} validation images",
                flush=True,
            )
            key = f"{variant}/{seed}"
            identity[key] = state["data_fingerprint"]
            run = dict(
                checkpoint_sha256=file_digest(folder / "best.pt"),
                checkpoint_epoch=state["epoch"] + 1,
                saved_validation=state["best_value"],
                standard=probe(model, loader, device),
            )
            assert (
                abs(run["standard"]["logits"]["macro_auroc"] - state["best_value"])
                < 1e-7
            )
            if variant == "dual":
                print(f"BatchNorm batch-statistics diagnostic: seed {seed}", flush=True)
                run["batch_statistics_bn"] = probe(
                    model, loader, device, batch_norm_mode=True
                )
            result["runs"][key] = run
            del model, state
            torch.cuda.empty_cache()
            seed_everything(seed, True, 1)
            initial = build_model(cfg, download_weights=False)
            result["initialization"][key] = {
                name: tensor_digest(getattr(initial, name))
                for name in ["global_encoder", "local_encoder"]
            }
            del initial
            write_json(OUT / "diagnostics.json", result)
            print(
                key,
                {
                    name: round(run["standard"][name]["auroc"], 4)
                    for name in [
                        "logits",
                        "global_logits",
                        "local_logits",
                        "constant_global_branch",
                        "constant_local_branch",
                    ]
                },
                flush=True,
            )
    assert len(set(identity.values())) == 1
    result["data_fingerprint"] = next(iter(identity.values()))
    result["validation_images"] = len(reference_ids)
    result["initial_encoders_match_plain_vs_flow"] = {
        str(seed): result["initialization"][f"dual/{seed}"]
        == result["initialization"][f"flow/{seed}"]
        for seed in [17, 29, 43]
    }
    write_json(OUT / "diagnostics.json", result)


if __name__ == "__main__":
    main()
