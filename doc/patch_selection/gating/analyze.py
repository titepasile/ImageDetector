"""Paired evaluation with common draws across pooling methods and frozen detectors."""

import numpy as np
from src.data.holdout import SUITES
from ..attention.analyze import summarize
from ..residual.analyze import extras, paired, compare, changes
from ..multipatch.analyze import draws
from .evaluate import (
    SEEDS,
    OUT,
    load,
    read,
    key,
    require,
    file_digest,
    write_json,
    settings,
    PAIRS,
    REFERENCE,
    lock_inputs,
)
from ..residual.evaluate import OUT as BASELINE


def check():
    gate = load(OUT / "thresholds.json")
    record = load(OUT / "scored.json")
    require(
        gate["at"] <= record["start"] and gate["models"] == lock_inputs(),
        "Missing gate",
    )
    for p, h in [
        ("thresholds.json", record["thresholds"]),
        ("test.npz", record["scores"]),
        ("weights.npz", record["weights"]),
        ("calibration.npz", gate["calibration"]),
    ]:
        require(file_digest(OUT / p) == h, p + " changed")
    return gate["thresholds"]


def describe(raw, k, ids):
    w = raw[k + "-weights"][ids]
    a = raw[k + "-alpha"][ids]
    return dict(
        n=len(a),
        alpha_mean=float(a.mean()),
        alpha_sd=float(a.std()),
        alpha_quantiles=np.quantile(a, [0.1, 0.5, 0.9]).tolist(),
        peak=float(w.max(1).mean()),
        mean_weights=w.mean(0).tolist(),
    )


def main():
    gate = check()
    scores = dict(np.load(OUT / "test.npz"))
    cal = dict(np.load(OUT / "calibration.npz"))
    weights = dict(np.load(OUT / "weights.npz"))
    d = read("test")
    cohort = np.array(d["cohort"])
    mask = d["valid"].numpy()
    assert len(set(d["group_id"])) == 4000
    wr, cids = draws(load(OUT / "plan.json"))
    names = list(settings(17))
    ref = load(BASELINE / "metrics.json")
    focus = {k for pair in PAIRS for k in pair}
    result = {"cohorts": {}, "suites": {}}
    for s in SEEDS:
        assert list(settings(s)) == names
        for name in names:
            k = key(s, name)
            assert (
                np.nextafter(np.sort(cal[k])[-11], np.inf) == gate[k]
                and (cal[k] >= gate[k]).sum() == 10
            )
            assert (weights[k + "-weights"][~mask] == 0).all()
            result["cohorts"][k] = {
                g: describe(weights, k, (cohort == g) & (mask.sum(1) > 1))
                for g in np.unique(cohort)
            }
    for suite, groups in SUITES.items():
        ids = np.concatenate([np.flatnonzero(cohort == g) for g in groups])
        y = d["y"].numpy()[ids]
        assert np.array_equal(y, np.repeat([0, 1], 1000))
        each = {}
        samples = {}
        for s in SEEDS:
            for name in names:
                k = key(s, name)
                v = scores[k][ids]
                each[k] = {
                    **summarize(y, v, gate[k]),
                    **extras(y, v, gate[k], gate[key(s, "equal")]),
                }
                if name in REFERENCE:
                    assert each[k] == ref[suite]["by_detector"][key(s, REFERENCE[name])]
                if suite in ("both_ood", "id") and name in focus:
                    samples[k] = paired(v, gate[k], cal[k], wr, cids)
        means = {
            m: {
                f: float(np.mean([each[key(s, m)][f] for s in SEEDS]))
                for f in each[key(17, m)]
                if f != "cutoff"
            }
            for m in names
        }
        comparisons = {}
        if samples:
            for a, b in PAIRS:
                comparisons[a + "-vs-" + b] = dict(
                    estimate=compare(a, b, means, samples),
                    transitions=changes(scores, gate, ids[1000:], a, b),
                )
        result["suites"][suite] = dict(
            means=means, by_detector=each, comparisons=comparisons
        )
        if suite == "both_ood":
            for k, r in means.items():
                print(
                    k,
                    *[
                        round(r[f], 5)
                        for f in (
                            "auroc",
                            "partial_auc",
                            "tpr",
                            "fpr",
                            "below01",
                            "logloss",
                        )
                    ]
                )
            for k, v in comparisons.items():
                a = v["estimate"]["partial_auc"]
                print(k, round(a["delta"], 5), np.round(a["ci95"], 5))
    write_json(OUT / "metrics.json", result)


if __name__ == "__main__":
    main()
