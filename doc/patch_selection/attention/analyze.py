"""Matched comparisons with shared group and calibration draws across detectors."""

import numpy as np
from sklearn.metrics import roc_auc_score
from src.data.holdout import SUITES
from ..multipatch.analyze import draws, rates, bootstrap_auc, interval
from ..rewards.analyze import partial
from .features import (
    OUT,
    SEEDS,
    SELECTION,
    HERE,
    load,
    write_json,
    read,
    require,
    file_digest,
)
from .evaluate import key, heads
from .train import plan, METHODS

PAIRS = [
    ("attention", "equal"),
    ("static", "equal"),
    ("content", "equal"),
    ("attention", "static"),
    ("attention", "content"),
]


def check():
    gate = load(OUT / "thresholds.json")
    stamp = load(OUT / "scored.json")
    frozen = load(OUT / "frozen.json")
    require(
        load(OUT / "plan.json") == plan()
        and frozen["end"]
        <= gate["at"]
        <= load(OUT / "test.json")["start"]
        <= stamp["at"],
        "Changed inputs or chronology",
    )
    for name, h in [
        ("plan.json", frozen["plan"]),
        ("frozen.json", gate["frozen"]),
        ("thresholds.json", stamp["thresholds"]),
        ("test-scores.npz", stamp["scores"]),
        ("calibration-scores.npz", gate["calibration"]),
    ]:
        require(file_digest(OUT / name) == h, name + " changed")
    require(gate["source"] == file_digest(HERE / "evaluate.py"), "Scoring code changed")
    for seed in SEEDS:
        heads(seed)
    return {k: info["threshold"] for k, info in gate["thresholds"].items()}


def summarize(y, s, t):
    calls = s >= t
    prob = np.where(y == 1, s, 1 - s)
    tp = float(calls[y == 1].mean())
    fp = float(calls[y == 0].mean())
    return dict(
        auroc=float(roc_auc_score(y, s)),
        partial_auc=float(roc_auc_score(y, s, max_fpr=0.05)),
        tpr=tp,
        fpr=fp,
        balanced_accuracy=(tp + 1 - fp) / 2,
        logloss=float(-np.log(prob.clip(1e-12)).mean()),
    )


def weights(w):
    return dict(
        n=len(w),
        mean=w.mean(0).tolist(),
        sd=w.std(0).tolist(),
        high_weight=float((w.max(1) > 0.5).mean()),
        mean_max=float(w.max(1).mean()),
        center_below_10=float((w[:, 0] < 0.1).mean()),
        max_quantiles=np.quantile(w.max(1), [0.1, 0.5, 0.9]).tolist(),
    )


def bootstrap(scores, wr, t, redraw):
    real, fake = np.split(scores, 2)
    a, b = rates(real, wr[0], t, redraw)
    c, d = rates(fake, wr[1], t, redraw)
    return dict(
        auroc=bootstrap_auc(real, fake, *wr),
        partial_auc=partial(real, fake, *wr),
        fpr=a,
        fpr_cal=b,
        tpr=c,
        tpr_cal=d,
    )


def compare(means, samples):
    result = {}
    for a, b in PAIRS:

        def deltas(k):
            # Each replicate resamples the same images for all three seeds.
            return np.mean(
                [samples[key(i, a)][k] - samples[key(i, b)][k] for i in SEEDS], axis=0
            )

        pair = {}
        for field in ("auroc", "partial_auc", "tpr", "fpr"):
            r = dict(
                delta=means[a][field] - means[b][field], ci95=interval(deltas(field))
            )
            if field in ("tpr", "fpr"):
                r["with_calibration"] = interval(deltas(field + "_cal"))
            pair[field] = r
        result[a + "-vs-" + b] = pair
    return result


def main():
    gate = check()
    raw = read("test")
    test = dict(np.load(OUT / "test-scores.npz"))
    cal = dict(np.load(OUT / "calibration-scores.npz"))
    ref = load(HERE.parent / "multipatch" / "metrics.json")["suites"]
    cohort = np.array(raw["cohort"])
    y = raw["y"].numpy()
    groups = np.array(raw["generator_family"])
    full = raw["valid"].all(1).numpy()
    wr, idx = draws(load(OUT / "plan.json"))
    result = dict(suites={}, weights={}, changes={}, generator_detection={})
    redrawn = {}
    for k, t in gate.items():
        c = cal[k]
        require(
            t == np.nextafter(np.sort(c)[-11], np.inf) and sum(c >= t) == 10,
            "Invalid threshold",
        )
        redrawn[k] = np.nextafter(np.partition(c[idx], -11, axis=1)[:, -11], np.inf)
        result["weights"][k] = {
            g: weights(test[k + "-weights"][(cohort == g) & full].astype(float))
            for g in np.unique(cohort)
        }
        result["generator_detection"][k] = {
            g: float((test[k][groups == g] >= t).mean()) for g in set(groups[y == 1])
        }
    for seed in SEEDS:
        orig = key(seed, "equal")
        att = key(seed, "attention")
        by_group = {}
        for g in np.unique(cohort):
            mask = cohort == g
            before = test[orig][mask] >= gate[orig]
            fixed = test[att][mask] >= gate[orig]
            after = test[att][mask] >= gate[att]
            by_group[g] = dict(
                equal=int(before.sum()),
                same_threshold=int(fixed.sum()),
                recalibrated=int(after.sum()),
                added=int((~before & after).sum()),
                removed=int((before & ~after).sum()),
            )
        result["changes"][str(seed)] = by_group
    differences = []
    for suite, pair in SUITES.items():
        ids = np.concatenate([np.flatnonzero(cohort == g) for g in pair])
        assert np.array_equal(y[ids], np.repeat([0, 1], 1000))
        per_seed = {}
        samples = {}
        for k, t in gate.items():
            scores = test[k][ids]
            per_seed[k] = summarize(y[ids], scores, t)
            if suite in ("both_ood", "id") and k.split("-")[1] not in (
                "repeat1",
                "repeat2",
            ):
                samples[k] = bootstrap(scores, wr, t, redrawn[k])
        for seed in SEEDS:
            baseline = ref[suite]["by_seed"][SELECTION][str(seed)]
            differences.extend(
                abs(per_seed[key(seed, "equal")][f] - baseline[f])
                for f in ("auroc", "fpr", "tpr")
            )
        means = {
            name: {
                f: float(np.mean([per_seed[key(i, name)][f] for i in SEEDS]))
                for f in per_seed[key(17, name)]
            }
            for name in METHODS
        }
        result["suites"][suite] = dict(
            per_seed=per_seed,
            mean=means,
            comparisons=compare(means, samples) if samples else {},
        )
        print(suite, flush=True)
        for k, r in means.items():
            print(k, *[round(v, 6) for v in r.values()], flush=True)
        if samples:
            print(
                result["suites"][suite]["comparisons"]["attention-vs-equal"], flush=True
            )
    result["max_reference_difference"] = max(differences)
    print("Reference difference", max(differences))
    require(max(differences) < 1e-5, "Equal mean differs from original")
    write_json(OUT / "metrics.json", result)


if __name__ == "__main__":
    main()
