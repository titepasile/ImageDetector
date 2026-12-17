"""Validate a local-only scorer blend, then calibrate and evaluate frozen weights."""

from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.holdout_evaluation import select_threshold
from ..attention.evaluate import key
from ..attention.features import (
    SEEDS,
    detector,
    file_digest,
    load,
    now,
    read,
    require,
    write_json,
)
from ..gating.channel import OUT as SOURCE, load_channel
from ..gating.evaluate import lock_inputs
from ..holdout.run import freeze
from ..residual.evaluate import GRID, blend, choose, name

HERE = Path(__file__).resolve().parent
OUT = SOURCE.parent / "patch-local-scorer"
HEADS = ("local", "local_2027", "local_2028")
REFERENCE = {
    "equal": "equal",
    "content_50": "half",
    "local_100": "local",
    **{name(h, 50): h + "_half" for h in HEADS},
}


def plan():
    return dict(
        seeds=list(SEEDS),
        heads=list(HEADS),
        grid_percent=list(GRID),
        models=lock_inputs(),
        source_scores=file_digest(SOURCE / "scored.json"),
        scoring=file_digest(__file__),
        pooling=file_digest(HERE.parent / "residual/evaluate.py"),
        selection="Smallest fraction retaining 80% of local's mean validation partial AUROC gain (0–5% FPR) over equal. Use zero if nonpositive. Apply unchanged to both repeats.",
        comparisons=["equal", "content_50", "local_50", "local_100"],
        primary="Selected local scorer vs equal on both_ood, standardized partial AUROC through 5% FPR and generated scores below 0.01.",
        calibration_fpr=0.01,
        bootstrap=1000,
        bootstrap_seed=732,
    )


def reference(stage):
    record = load(SOURCE / "scored.json")
    gate = load(SOURCE / "thresholds.json")
    require(
        file_digest(SOURCE / "thresholds.json") == record["thresholds"]
        and gate["models"] == lock_inputs(),
        "Source threshold provenance",
    )
    path = SOURCE / (stage + ".npz")
    expected = gate["calibration"] if stage == "calibration" else record["scores"]
    require(file_digest(path) == expected, "Source scores changed")
    with np.load(path) as raw:
        return {
            key(s, m): raw[key(s, old)] for s in SEEDS for m, old in REFERENCE.items()
        }


@torch.inference_mode()
def score(stage):
    d = read(stage)
    idx = (
        torch.tensor([s == "val_id" for s in d["split"]])
        if stage == "development"
        else slice(None)
    )
    y = d["y"][idx].numpy()
    valid = d["valid"][idx]
    require(
        len(y) == dict(development=2329, calibration=1000, test=4000)[stage]
        and bool(valid.any(1).all()),
        "Invalid stage",
    )
    single = valid.sum(1).numpy() == 1
    info = load(SOURCE / "channels.json")["models"]
    raw = {}
    for seed in SEEDS:
        model = detector(seed)
        g, local = d[seed]["g"][idx], d[seed]["local"][idx]
        for h in HEADS:
            head = load_channel(seed, h, info[str(seed)][h])
            weights = head(local, valid)
            for p in GRID if h == "local" else GRID[1:]:
                z, mixed = blend(model, g, local, valid, weights, p / 100)
                torch.testing.assert_close(mixed.sum(1), torch.ones(len(y)))
                require(
                    bool(
                        torch.isfinite(z).all()
                        and (mixed >= 0).all()
                        and (mixed[~valid] == 0).all()
                    ),
                    "Invalid pooling",
                )
                scores = z.sigmoid().double().numpy()
                raw[key(seed, name(h, p))] = scores
                np.testing.assert_array_equal(
                    scores[single], raw[key(seed, "equal")][single]
                )
    if stage != "development":
        for k, a in reference(stage).items():
            if k in raw:
                np.testing.assert_array_equal(raw[k], a)
            else:
                raw[k] = a
    return d, y, raw


def validate():
    _, y, raw = score("development")
    curves = {}
    for h in HEADS:
        curve = {}
        for p in GRID:
            values = [
                float(roc_auc_score(y, raw[key(s, name(h, p))], max_fpr=0.05))
                for s in SEEDS
            ]
            curve[p] = dict(mean=float(np.mean(values)), per_detector=values)
        curves[h] = curve
        print(h, [(p, round(r["mean"], 6)) for p, r in curve.items()], flush=True)
    selected = choose({p: r["mean"] for p, r in curves["local"].items()})
    print("Selected", selected, flush=True)
    write_json(
        OUT / "validation.json",
        dict(
            at=now(),
            plan=file_digest(OUT / "plan.json"),
            selected=selected,
            curves=curves,
        ),
    )


def calibrate():
    d, y, raw = score("calibration")
    require(
        not y.any() and len(set(d["group_id"])) == 1000,
        "Expected 1,000 unique real groups",
    )
    cutoffs = {}
    for k, a in raw.items():
        records = [
            dict(score=v, group_id=g, target=0)
            for v, g in zip(a, d["group_id"], strict=True)
        ]
        r = select_threshold(records, target_fpr=0.01)
        require(r["calibration_fpr"] == 0.01, "Unexpected calibration ties")
        cutoffs[k] = r["threshold"]
    np.savez_compressed(OUT / "calibration.npz", **raw)
    write_json(
        OUT / "thresholds.json",
        dict(
            at=now(),
            validation=file_digest(OUT / "validation.json"),
            calibration=file_digest(OUT / "calibration.npz"),
            thresholds=cutoffs,
        ),
    )


def locked():
    val = load(OUT / "validation.json")
    gate = load(OUT / "thresholds.json")
    require(
        load(OUT / "plan.json") == plan()
        and val["plan"] == file_digest(OUT / "plan.json")
        and gate["validation"] == file_digest(OUT / "validation.json")
        and gate["calibration"] == file_digest(OUT / "calibration.npz")
        and val["at"] <= gate["at"],
        "Selection or calibration changed",
    )
    return val["selected"], gate


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    freeze(OUT / "plan.json", plan())
    if not (OUT / "validation.json").exists():
        require(not (OUT / "thresholds.json").exists(), "Missing original selection")
        validate()
    if not (OUT / "thresholds.json").exists():
        require(not (OUT / "test.npz").exists(), "Test predates calibration")
        calibrate()
    selected, gate = locked()
    start = now()
    require(start >= gate["at"], "Unlocked test")
    _, _, raw = score("test")
    require(set(raw) == set(gate["thresholds"]), "Inventory mismatch")
    np.savez_compressed(OUT / "test.npz", **raw)
    write_json(
        OUT / "scored.json",
        dict(
            start=start,
            end=now(),
            scores=file_digest(OUT / "test.npz"),
            thresholds=file_digest(OUT / "thresholds.json"),
        ),
    )
    print(len(raw), "score arrays, exact replay. Selected", selected)


if __name__ == "__main__":
    main()
