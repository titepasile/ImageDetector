"""Development-only branch metrics and fixed frozen-encoder probes."""

from collections import defaultdict
import hashlib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from .data.dataset import DetectionDataset
from .data.views import ImageViews, view_policy
from .evaluation import classification_metrics
from .runtime import move_batch
from .training import make_loader


def feature_statistics(features):
    x = features.double()
    std = x.std(dim=0, correction=0)
    centered = x - x.mean(dim=0)
    covariance = centered.T @ centered / max(1, len(x))
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
    if eigenvalues.sum() > 0:
        probabilities = eigenvalues / eigenvalues.sum()
        positive = probabilities[probabilities > 0]
        rank = float((-(positive * positive.log()).sum()).exp())
    else:
        rank = 0.0
    return {
        "samples": len(x),
        "zero_unit_fraction": float((x == 0).all(dim=0).double().mean()),
        "mean_feature_std": float(std.mean()),
        "effective_rank": rank,
    }


@torch.inference_mode()
def collect_features(model, loader, device):
    model.eval()
    features, records = defaultdict(list), defaultdict(list)
    hooks = []
    for branch in ("global", "local"):
        for kind, suffix in (("raw", "encoder"), ("projected", "projection")):
            key = f"{branch}_{kind}"
            hooks.append(
                getattr(model, f"{branch}_{suffix}").register_forward_hook(
                    lambda module, inputs, output, name=key: features[name].append(
                        output.detach().cpu()
                    )
                )
            )
    try:
        for batch in loader:
            batch = move_batch(batch, device)
            output = model(batch)
            for branch, key in (
                ("global", "global_logits"),
                ("local", "local_logits"),
                ("fused", "logits"),
            ):
                scores = output[key].softmax(dim=1)[:, 1].cpu().tolist()
                labels = batch["target"].cpu().tolist()
                valid = output["local_valid"].cpu().tolist()
                for i, (score, label) in enumerate(zip(scores, labels)):
                    if branch == "local" and not valid[i]:
                        continue
                    records[branch].append(
                        dict(
                            sample_id=batch["sample_id"][i],
                            generator_family=batch["generator_family"][i],
                            target=label,
                            score=score,
                        )
                    )
    finally:
        for hook in hooks:
            hook.remove()
    return {k: torch.cat(v) for k, v in features.items()}, dict(records)


def evaluate_branches(model, loader, device):
    features, records = collect_features(model, loader, device)
    metrics = {}
    for branch, predictions in records.items():
        metrics.update(
            {f"{branch}/{k}": v for k, v in classification_metrics(predictions).items()}
        )
    for name, values in features.items():
        metrics.update(
            {f"{name}/{k}": v for k, v in feature_statistics(values).items()}
        )
    return metrics, features, records


def probe_training_dataset(dataset, config):
    buckets = defaultdict(list)
    for record in dataset.records:
        buckets[record.get("generator_family") or "real"].append(record)
    selected = []
    for family, records in sorted(buckets.items()):
        count = (
            config.branch.probe_real
            if family == "real"
            else config.branch.probe_per_family
        )
        selected.extend(
            sorted(
                records,
                key=lambda r: hashlib.sha256(r["sample_id"].encode()).hexdigest(),
            )[:count]
        )
    views = ImageViews(
        config.views.global_size,
        config.views.local_size,
        1,
        config.seed,
        training=False,
        **view_policy(config.views),
    )
    return DetectionDataset(selected, views, dataset.synthetic, dataset.image_size)


def frozen_encoder_probes(model, dataset, config, device, val_features, val_records):
    selected = probe_training_dataset(dataset, config)
    train_features, train_records = collect_features(
        model, make_loader(selected, config), device
    )
    result = {
        "training_sample_ids": [r["sample_id"] for r in selected.records],
        "branches": {},
    }
    for branch in ("global", "local"):
        labels = np.asarray([r["target"] for r in train_records.get(branch, [])])
        if len(np.unique(labels)) < 2:
            result["branches"][branch] = {
                "unavailable": "Probe training needs both classes"
            }
            continue
        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=2000, random_state=0
            ),
        )
        classifier.fit(train_features[f"{branch}_raw"].numpy(), labels)
        scores = classifier.predict_proba(val_features[f"{branch}_raw"].numpy())[:, 1]
        predictions = [
            {**r, "score": float(score)}
            for r, score in zip(val_records[branch], scores)
        ]
        result["branches"][branch] = classification_metrics(predictions)
    return result
