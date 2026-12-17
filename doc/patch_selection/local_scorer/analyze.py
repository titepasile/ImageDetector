"""Paired comparisons for the preselected blend and the original references."""

import numpy as np

from src.data.holdout import SUITES
from ..attention.analyze import summarize
from ..multipatch.analyze import draws
from ..residual.analyze import changes, compare, extras, paired
from .evaluate import (
    OUT,
    SEEDS,
    SOURCE,
    REFERENCE,
    GRID,
    HEADS,
    file_digest,
    load,
    key,
    locked,
    name,
    read,
    require,
    write_json,
)


def main():
    selected, gate = locked()
    stamp = load(OUT / "scored.json")
    require(
        gate["at"] <= stamp["start"]
        and file_digest(OUT / "thresholds.json") == stamp["thresholds"]
        and file_digest(OUT / "test.npz") == stamp["scores"],
        "Score provenance",
    )
    cutoffs = gate["thresholds"]
    raw = dict(np.load(OUT / "test.npz"))
    cal = dict(np.load(OUT / "calibration.npz"))
    d = read("test")
    cohort = np.array(d["cohort"])
    require(len(set(d["group_id"])) == 4000, "Repeated group")
    plan = load(OUT / "plan.json")
    wr, cids = draws(plan)
    names = ["equal", "content_50"] + [name(h, p) for h in HEADS for p in GRID[1:]]
    chosen = name("local", selected)
    controls = [m for m in plan["comparisons"] if m != chosen]
    ref = load(SOURCE / "metrics.json")["suites"]
    result = dict(selected=chosen, suites={}, record=file_digest(OUT / "scored.json"))
    for k, t in cutoffs.items():
        require(
            t == np.nextafter(np.sort(cal[k])[-11], np.inf)
            and (cal[k] >= t).sum() == 10,
            "Cutoff",
        )
    for suite, groups in SUITES.items():
        ids = np.concatenate([np.flatnonzero(cohort == g) for g in groups])
        y = d["y"].numpy()[ids]
        np.testing.assert_array_equal(y, np.repeat([0, 1], 1000))
        each, samples = {}, {}
        for s in SEEDS:
            for m in names:
                k = key(s, m)
                v = raw[k][ids]
                each[k] = {
                    **summarize(y, v, cutoffs[k]),
                    **extras(y, v, cutoffs[k], cutoffs[key(s, "equal")]),
                }
                if m in REFERENCE:
                    require(
                        each[k] == ref[suite]["by_detector"][key(s, REFERENCE[m])],
                        "Reference metrics",
                    )
                if suite in ("both_ood", "id") and (m == chosen or m in controls):
                    samples[k] = paired(v, cutoffs[k], cal[k], wr, cids)
        means = {
            m: {
                f: float(np.mean([each[key(s, m)][f] for s in SEEDS]))
                for f in each[key(SEEDS[0], m)]
                if f != "cutoff"
            }
            for m in names
        }
        comparisons = {}
        if samples:
            for base in controls:
                comparisons[base] = dict(
                    estimate=compare(chosen, base, means, samples),
                    transitions=changes(raw, cutoffs, ids[1000:], chosen, base),
                )
        result["suites"][suite] = dict(
            means=means, by_detector=each, comparisons=comparisons
        )
        for m in [*controls, chosen]:
            print(
                suite,
                m,
                *[
                    round(means[m][f], 5)
                    for f in (
                        "auroc",
                        "partial_auc",
                        "tpr",
                        "fpr",
                        "logloss",
                        "below01",
                    )
                ],
                flush=True
            )
    write_json(OUT / "metrics.json", result)


if __name__ == "__main__":
    main()
