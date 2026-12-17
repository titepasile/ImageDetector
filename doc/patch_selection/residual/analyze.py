"""Summarize the sweep and compare the validation choices with paired uncertainty."""

import numpy as np
from src.data.holdout import SUITES
from ..attention.analyze import summarize, bootstrap
from ..multipatch.analyze import draws, interval
from .evaluate import (
    OUT,
    SOURCE,
    GRID,
    SEEDS,
    MODES,
    methods,
    name,
    original_key,
    read,
    plan,
    locked,
    load,
    write_json,
    require,
    file_digest,
)


def extras(y, s, threshold, equal_cutoff):
    fake = s[y == 1]
    real = s[y == 0]
    return dict(
        below01=int((fake < 0.01).sum()),
        below10=int((fake < 0.1).sum()),
        generated_loss=float(-np.log(fake.clip(1e-12)).mean()),
        real_loss=float(-np.log((1 - real).clip(1e-12)).mean()),
        tpr_fixed=float((fake >= equal_cutoff).mean()),
        fpr_fixed=float((real >= equal_cutoff).mean()),
        cutoff=threshold,
    )


def paired(scores, t, cal, wr, cal_idx):
    cutoff = np.nextafter(np.partition(cal[cal_idx], -11, axis=1)[:, -11], np.inf)
    result = bootstrap(scores, wr, t, cutoff)
    a, b = np.split(scores, 2)
    for k, v in [("below01", 0.01), ("below10", 0.1)]:
        result[k] = np.einsum("ij,j->i", wr[1], b < v)
    real = np.einsum("ij,j->i", wr[0], -np.log((1 - a).clip(1e-12))) / len(a)
    fake = np.einsum("ij,j->i", wr[1], -np.log(b.clip(1e-12))) / len(b)
    result.update(logloss=(real + fake) / 2, generated_loss=fake)
    return result


def compare(a, b, means, draw):
    row = {}

    def delta(k):
        return np.mean(
            [draw[original_key(i, a)][k] - draw[original_key(i, b)][k] for i in SEEDS],
            0,
        )

    for k in (
        "auroc",
        "partial_auc",
        "tpr",
        "fpr",
        "below01",
        "below10",
        "logloss",
        "generated_loss",
    ):
        v = dict(delta=means[a][k] - means[b][k], ci95=interval(delta(k)))
        if k in ("tpr", "fpr"):
            v["including_calibration"] = interval(delta(k + "_cal"))
        row[k] = v
    return row


def changes(raw, gate, idx, chosen, ref):
    """Paired transitions at the independently calibrated thresholds, generated only."""
    result = {}
    for s in SEEDS:
        a, b = original_key(s, chosen), original_key(s, ref)
        x, y = raw[a][idx], raw[b][idx]
        result[str(s)] = dict(
            gained=int(((x >= gate[a]) & (y < gate[b])).sum()),
            lost=int(((x < gate[a]) & (y >= gate[b])).sum()),
            new_below=int(((x < 0.01) & (y >= 0.01)).sum()),
            recovered_from_below=int(((x >= 0.01) & (y < 0.01)).sum()),
        )
    return result


def main():
    selected, gate = locked()
    stamp = load(OUT / "scored.json")
    require(
        plan() == load(OUT / "plan.json")
        and gate["at"] <= stamp["start"]
        and stamp["scores"] == file_digest(OUT / "test.npz")
        and stamp["thresholds"] == file_digest(OUT / "thresholds.json"),
        "Frozen inputs changed",
    )
    gate = gate["thresholds"]
    raw = dict(np.load(OUT / "test.npz"))
    cal = dict(np.load(OUT / "calibration.npz"))
    d = read("test")
    cohort = np.array(d["cohort"])
    targets = d["y"].numpy()
    assert len(set(d["group_id"])) == 4000
    wr, cal_idx = draws(plan())
    pairs = [
        (name(m, selected[m]), base) for m in MODES for base in ("equal", name(m, 100))
    ]
    focus = {k for p in pairs for k in p}
    labels = methods(selected)
    ref = load(SOURCE / "metrics.json")["suites"]
    results = {}
    for suite, groups in SUITES.items():
        ids = np.concatenate([np.flatnonzero(cohort == g) for g in groups])
        y = targets[ids]
        assert np.array_equal(y, np.repeat([0, 1], 1000))
        each = {}
        samples = {}
        for s in SEEDS:
            for k, (mode, pct) in labels.items():
                key = original_key(s, k)
                scores = raw[key][ids]
                t = gate[key]
                assert t == np.nextafter(np.sort(cal[key])[-11], np.inf)
                stats = summarize(y, scores, t)
                if pct in (0, 100):
                    expected = ref[suite]["per_seed"][original_key(s, mode)]
                    require(stats == expected, "Different endpoint metrics")
                each[key] = {
                    **stats,
                    **extras(y, scores, t, gate[original_key(s, "equal")]),
                }
                if suite in ("both_ood", "id") and k in focus:
                    samples[key] = paired(scores, t, cal[key], wr, cal_idx)
        means = {
            k: {
                f: float(np.mean([each[original_key(s, k)][f] for s in SEEDS]))
                for f in each[original_key(SEEDS[0], k)]
                if f != "cutoff"
            }
            for k in labels
        }
        comps = {}
        if samples:
            for a, b in pairs:
                comps[a + "-vs-" + b] = dict(
                    estimate=compare(a, b, means, samples),
                    transitions=changes(raw, gate, ids[1000:], a, b),
                )
        results[suite] = dict(means=means, by_detector=each, comparisons=comps)
        print(
            suite,
            "selected full attention",
            means[name("attention", selected["attention"])],
        )
    write_json(OUT / "metrics.json", results)


if __name__ == "__main__":
    main()
