"""Matched image-level comparisons under locked and resampled calibration."""

import numpy as np
from sklearn.metrics import roc_auc_score
from src.data.holdout import SUITES
from ..multipatch.analyze import draws, rates, interval, bootstrap_auc
from ..rl.cache import file_digest, get_cache, write_json, require, load, ENTRY
from .evaluate import OUT, ALL

PAIRS = [
    ("threshold3", "bce3"),
    ("threshold8", "bce8"),
    ("rising8", "threshold8"),
    ("rank8", "bce8"),
    ("pilot_cap3", "adaptive"),
    ("bce3", "pilot_cap3"),
    ("bce8", "adaptive"),
    *(
        (k, "center_diverse_2")
        for k in (
            "pilot_cap3",
            "bce3",
            "bce8",
            "threshold3",
            "threshold8",
            "rising8",
            "rank8",
            "ppo3",
        )
    ),
]


def partial(real, fake, wr, wf):
    """Integrate tied-score ROC segments to 5% FPR in each bootstrap sample."""
    # Real observations consume horizontal ROC width. Allow fractional width
    # of the last tied group with linearly interpolated vertical gain.
    ir = np.argsort(-real)
    ix = np.r_[0, np.flatnonzero(np.diff(real[ir])) + 1]
    cuts = real[ir[ix]]
    mass = np.add.reduceat(wr[:, ir], ix, axis=1)
    width = 0.05 * len(real)
    take = np.clip(width - (np.cumsum(mass, axis=1) - mass), 0, mass)
    order = np.argsort(fake)
    cum = np.zeros((len(wf), len(fake) + 1), dtype=np.int32)
    np.cumsum(wf[:, order], axis=1, out=cum[:, 1:])
    lo = cum[:, np.searchsorted(fake[order], cuts, side="left")]
    hi = cum[:, np.searchsorted(fake[order], cuts, side="right")]
    height = len(fake) - hi + 0.5 * (hi - lo) * take / np.maximum(mass, 1)
    area = np.sum(take * height, 1) / (len(real) * len(fake))
    chance = 0.05**2 / 2
    return 0.5 * (1 + (area - chance) / (0.05 - chance))


def check():
    stamp = load(OUT / "scored.json")
    gate = load(OUT / "thresholds.json")
    frozen = load(OUT / "frozen.json")
    require(
        frozen["frozen_at"] <= gate["frozen_at"] <= stamp["start"], "Timing mismatch"
    )
    for key, filename in [
        (stamp["thresholds"], "thresholds.json"),
        (stamp["predictions"], "test.npz"),
        (gate["scores"], "calibration.npz"),
        (gate["policies"], "frozen.json"),
        (frozen["plan"], "plan.json"),
    ]:
        require(file_digest(OUT / filename) == key, filename + " changed")
    require(file_digest(ENTRY["path"]) == ENTRY["sha256"], "Detector changed")
    return gate["thresholds"]


def main():
    gate = check()
    plan = load(OUT / "plan.json")
    d = get_cache("test")
    cal = np.load(OUT / "calibration.npz")
    test = np.load(OUT / "test.npz")
    y = d["y"].numpy()
    cohort = np.array(d["cohort"])
    wr, idx = draws(plan)
    redrawn = {}
    result = {"suites": {}, "cohorts": {}}
    for k in ALL:
        c = cal[k]
        assert gate[k]["threshold"] == np.nextafter(np.sort(c)[-11], np.inf)
        redrawn[k] = np.nextafter(np.partition(c[idx], -11, axis=1)[:, -11], np.inf)
        p = test[k + "_order"]
        n = (p >= 0).sum(1)
        assert (p[:, 0] == 0).all() and (p < d["valid"].sum(1).numpy()[:, None]).all()
        assert all(
            len(set(row[:size])) == size and np.all(row[size:] == -1)
            for row, size in zip(p, n)
        )
        result["cohorts"][k] = {
            c: dict(
                mean=float(n[cohort == c].mean()),
                histogram=np.bincount(n[cohort == c], minlength=9)[1:].tolist(),
            )
            for c in np.unique(cohort)
        }
    for suite, (real, fake) in SUITES.items():
        ids = np.concatenate(
            [np.flatnonzero(cohort == group) for group in (real, fake)]
        )
        assert np.array_equal(y[ids], np.repeat([0, 1], 1000))
        point = {}
        samples = {}
        for k in ALL:
            scores = test[k][ids]
            a, b = np.split(scores, 2)
            n = (test[k + "_order"][ids] >= 0).sum(1)
            t = gate[k]["threshold"]
            pa = float(roc_auc_score(y[ids], scores, max_fpr=0.05))
            auc = float(roc_auc_score(y[ids], scores))
            fp = float((a >= t).mean())
            tp = float((b >= t).mean())
            point[k] = dict(
                auroc=auc,
                partial_auc=pa,
                tpr=tp,
                fpr=fp,
                patches=float(n.mean()),
                balanced_accuracy=(tp + 1 - fp) / 2,
            )
            if suite in ("id", "both_ood"):
                fa, fb = rates(a, wr[0], t, redrawn[k])
                ta, tb = rates(b, wr[1], t, redrawn[k])
                unit = np.ones((1, len(a)), dtype=np.int32)
                np.testing.assert_allclose(partial(a, b, unit, unit), [pa], atol=1e-10)
                samples[k] = dict(
                    auroc=bootstrap_auc(a, b, *wr),
                    partial_auc=partial(a, b, *wr),
                    tpr=ta,
                    fpr=fa,
                    tpr_cal=tb,
                    fpr_cal=fb,
                    patches=sum(
                        np.einsum("ij,j->i", w, c) for w, c in zip(wr, np.split(n, 2))
                    )
                    / len(n),
                )
        comps = {}
        if samples:
            for key, base in PAIRS:
                pair = {}
                for field in ("partial_auc", "auroc", "tpr", "fpr", "patches"):
                    vals = dict(
                        delta=point[key][field] - point[base][field],
                        ci95=interval(samples[key][field] - samples[base][field]),
                    )
                    if field in ("tpr", "fpr"):
                        vals["including_calibration_ci95"] = interval(
                            samples[key][field + "_cal"] - samples[base][field + "_cal"]
                        )
                    pair[field] = vals
                comps[key + "-vs-" + base] = pair
        result["suites"][suite] = dict(metrics=point, comparisons=comps)
        if suite == "both_ood":
            for k, v in point.items():
                print(k, *[round(f, 5) for f in v.values()])
            for a, b in PAIRS[:5]:
                print(a, b, comps[a + "-vs-" + b]["partial_auc"])
    write_json(OUT / "metrics.json", result)


if __name__ == "__main__":
    main()
