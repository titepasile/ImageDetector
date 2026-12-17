"""Residual pooling with frozen heads. Lock validation choices and calibration before scoring."""

from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from src.holdout_evaluation import select_threshold
from ..holdout.run import freeze
from ..rl.policy import fusion
from ..attention.features import (
    OUT as SOURCE,
    SEEDS,
    read,
    detector,
    load,
    write_json,
    require,
    now,
    file_digest,
)
from ..attention.evaluate import heads, key as original_key
from ..attention.train import plan as source_plan, batch, predict, slice_batch

HERE = Path(__file__).resolve().parent
OUT = SOURCE.parent / "patch-residual"
GRID = (0, 10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100)
MODES = ("attention", "content")
REPEATS = ("repeat1", "repeat2")
TARGET = 0.8


def name(mode, pct):
    return "equal" if pct == 0 else f"{mode}_{pct}"


def methods(selection=None):
    result = {"equal": ("equal", 0)}
    for mode in MODES:
        for pct in GRID[1:]:
            result[name(mode, pct)] = (mode, pct)
    if selection:
        for mode in REPEATS:
            for pct in sorted({selection["attention"], 50, 100} - {0}):
                result[name(mode, pct)] = (mode, pct)
    return result


def blend(model, g, local, valid, weights, alpha):
    """Blend over valid slots only. The nonlinear fusion head runs after pooling."""
    if not 0 <= alpha <= 1:
        raise ValueError("Attention fraction must be in [0,1]")
    n = valid.sum(1, keepdim=True)
    uniform = valid.float() / n
    mixed = (1 - alpha) * uniform + alpha * weights
    # Preserve the original order of operations at zero for exact replay.
    if alpha == 0:
        pooled = local.masked_fill(~valid[:, :, None], 0).sum(1) / n
    else:
        pooled = (local * mixed[:, :, None]).sum(1)
    return fusion(model, g, pooled), mixed


def choose(curve):
    """Minimum attention share capturing 80% of the observed validation gain."""
    target = curve[0] + TARGET * max(0.0, curve[100] - curve[0])
    return min(p for p, v in curve.items() if v >= target)


def plan():
    source = load(SOURCE / "plan.json")
    frozen = load(SOURCE / "frozen.json")
    require(
        source == source_plan() and frozen["plan"] == file_digest(SOURCE / "plan.json"),
        "Changed source plan",
    )
    for seed in SEEDS:
        heads(seed)
    return dict(
        grid_percent=list(GRID),
        seeds=list(SEEDS),
        source=file_digest(SOURCE / "frozen.json"),
        scoring_code=file_digest(__file__),
        bootstrap=1000,
        bootstrap_seed=732,
        selection="Smallest fraction retaining 80% of the mean validation standardized partial AUROC gain through 5% FPR for each head. Use zero if gain is nonpositive.",
        main="Validation-selected full attention on both_ood. Compare partial AUROC against equal and counts below 0.01 on generated images against original attention.",
        references="Equal mean, half blend, original attention. Use full-attention choice for initialization repeats.",
        calibration_fpr=0.01,
    )


@torch.inference_mode()
def run(stage, selection=None):
    d = read(stage)
    idx = (
        torch.tensor([s == "val_id" for s in d["split"]])
        if stage == "development"
        else torch.ones(len(d["y"]), dtype=torch.bool)
    )
    y = d["y"][idx].numpy()
    require(
        len(y) == dict(development=2329, calibration=1000, test=4000)[stage],
        "Unexpected stage size",
    )
    predictions = {}
    ref = (
        {}
        if stage == "development"
        else dict(np.load(SOURCE / (stage + "-scores.npz")))
    )
    for seed in SEEDS:
        model = detector(seed)
        g, loc, valid, x = slice_batch(batch(model, d, seed), idx)
        modules = heads(seed)
        w = {mode: h(x, valid) for mode, h in modules.items() if h is not None}
        w["equal"] = valid.float() / valid.sum(1, keepdim=True)
        for method, (mode, pct) in methods(selection).items():
            z, mixed = blend(model, g, loc, valid, w[mode], pct / 100)
            torch.testing.assert_close(mixed.sum(1), torch.ones(len(z)))
            assert (
                (mixed[~valid] == 0).all()
                and (mixed >= 0).all()
                and torch.isfinite(z).all()
            )
            a = z.sigmoid().double().numpy()
            k = original_key(seed, method)
            predictions[k] = a
            if pct in (0, 100):
                if ref:
                    np.testing.assert_array_equal(a, ref[original_key(seed, mode)])
                else:
                    expected = predict(model, g, loc, valid, x, modules[mode])[0]
                    torch.testing.assert_close(z, expected, atol=0, rtol=0)
            single = valid.sum(1).numpy() == 1
            np.testing.assert_array_equal(
                a[single], predictions[original_key(seed, "equal")][single]
            )
    return d, y, predictions


def validate():
    _, y, raw = run("development")
    curves = {}
    chosen = {}
    for mode in MODES:
        points = {}
        for pct in GRID:
            per_seed = [
                float(
                    roc_auc_score(
                        y, raw[original_key(s, name(mode, pct))], max_fpr=0.05
                    )
                )
                for s in SEEDS
            ]
            points[pct] = dict(mean=float(np.mean(per_seed)), per_detector=per_seed)
        curves[mode] = points
        chosen[mode] = choose({p: v["mean"] for p, v in points.items()})
        print(
            mode,
            chosen[mode],
            [(p, round(v["mean"], 6)) for p, v in points.items()],
            flush=True,
        )
    write_json(
        OUT / "validation.json",
        dict(
            curves=curves,
            selected=chosen,
            at=now(),
            plan=file_digest(OUT / "plan.json"),
        ),
    )


def calibrate(selected):
    d, y, raw = run("calibration", selected)
    thresholds = {}
    for k, score in raw.items():
        records = [
            dict(score=s, group_id=g, target=int(t))
            for s, g, t in zip(score, d["group_id"], y, strict=True)
        ]
        r = select_threshold(records, target_fpr=0.01)
        require(r["calibration_fpr"] == 0.01, "Calibration rate mismatch")
        thresholds[k] = r["threshold"]
    np.savez_compressed(OUT / "calibration.npz", **raw)
    write_json(
        OUT / "thresholds.json",
        dict(
            thresholds=thresholds,
            at=now(),
            validation=file_digest(OUT / "validation.json"),
            calibration=file_digest(OUT / "calibration.npz"),
        ),
    )
    print(len(thresholds), "cutoffs frozen", flush=True)


def locked():
    val = load(OUT / "validation.json")
    gate = load(OUT / "thresholds.json")
    require(
        val["plan"] == file_digest(OUT / "plan.json")
        and gate["validation"] == file_digest(OUT / "validation.json")
        and gate["calibration"] == file_digest(OUT / "calibration.npz")
        and val["at"] <= gate["at"],
        "Lock mismatch",
    )
    return val["selected"], gate


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    freeze(OUT / "plan.json", plan())
    if not (OUT / "validation.json").exists():
        validate()
    if not (OUT / "thresholds.json").exists():
        require(not (OUT / "test.npz").exists(), "Test predictions predate calibration")
        calibrate(load(OUT / "validation.json")["selected"])
    selected, gate = locked()
    start = now()
    require(start >= gate["at"], "Test before lock")
    _, _, raw = run("test", selected)
    np.savez_compressed(OUT / "test.npz", **raw)
    write_json(
        OUT / "scored.json",
        dict(
            start=start,
            end=now(),
            thresholds=file_digest(OUT / "thresholds.json"),
            scores=file_digest(OUT / "test.npz"),
        ),
    )
    print("All endpoint scores replayed exactly")


if __name__ == "__main__":
    main()
