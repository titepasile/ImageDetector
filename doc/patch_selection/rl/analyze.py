"""Analyze frozen predictions without modifying model selection or thresholds."""

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import rankdata
from src.data.holdout import SUITES
from doc.patch_selection.multipatch.analyze import draws, bootstrap_auc, rates, interval
from .cache import (
    OUT,
    ENTRY,
    PLAN,
    REFERENCE,
    file_digest,
    load,
    write_json,
    require,
    check_gate,
    get_cache,
)
from .policy import HEURISTICS, STRATEGIES
from .control import ALL, RULE


def arrays(data, name):
    preds = data["methods"][name]
    return np.array(preds["score"]), np.sum(np.array(preds["order"]) >= 0, axis=1)


def check(stage, results):
    cache = get_cache(stage)
    require(
        cache["sample_id"] == results["sample_id"]
        and cache["y"].tolist() == results["y"],
        "Wrong samples",
    )
    valid = cache["valid"].numpy().sum(1)
    for name in ALL:
        scores, counts = arrays(results, name)
        require(np.all((scores >= 0) & (scores <= 1)), "Invalid probabilities")
        for i, picks in enumerate(results["methods"][name]["order"]):
            selected = picks[: counts[i]]
            require(
                all(x == -1 for x in picks[counts[i] :])
                and len(set(selected)) == len(selected)
                and 0 <= min(selected) <= max(selected) < valid[i],
                "Invalid action",
            )
            if name != "diverse_8":
                require(selected[0] == 0, "Missing center")
            if name == RULE or (
                name in STRATEGIES and STRATEGIES[name].cost is not None
            ):
                require(1 <= counts[i] <= min(valid[i], 8), "Adaptive budget")
            else:
                require(counts[i] == min(valid[i], len(picks)), "Fixed budget")


def main():
    check_gate()
    gate = load(OUT / "thresholds-frozen.json")
    stamp = load(OUT / "scored.json")
    require(
        file_digest(OUT / "thresholds-frozen.json") == stamp["barrier"]
        and file_digest(OUT / "test-results.json") == stamp["test_sha256"],
        "Scoring artifacts changed",
    )
    require(file_digest(ENTRY["path"]) == ENTRY["sha256"], "Detector weights changed")
    cal = load(OUT / "calibration-results.json")
    test = load(OUT / "test-results.json")
    check("calibration", cal)
    check("test", test)
    require(
        len(set(test["group_id"] + cal["group_id"])) == 5000,
        "Bootstrap requires unique images",
    )
    old = load(REFERENCE / "metrics.json")
    cohort = np.array(test["cohort"])
    ids = np.array(test["sample_id"])
    weights, cal_ids = draws(PLAN)
    y = np.repeat([0, 1], 1000)
    calibration = {}
    allocations = {}
    for m in ALL:
        c, _ = arrays(cal, m)
        t = gate["thresholds"][m]["threshold"]
        require(
            (c >= t).sum() == 10 and t == np.nextafter(np.sort(c)[-11], np.inf),
            "Wrong threshold",
        )
        calibration[m] = np.nextafter(
            np.partition(c[cal_ids], -11, axis=1)[:, -11], np.inf
        )
        _, count = arrays(test, m)
        allocations[m] = {
            k: dict(
                mean=float(count[cohort == k].mean()),
                histogram=np.bincount(count[cohort == k], minlength=9)[1:].tolist(),
            )
            for k in np.unique(cohort)
        }
    checks = []
    suites = {}
    for suite, (real, fake) in SUITES.items():
        index = np.concatenate(
            [
                np.where(cohort == k)[0][np.argsort(ids[cohort == k])]
                for k in (real, fake)
            ]
        )
        require(np.array_equal(np.array(test["y"])[index], y), "Class mismatch")
        metrics = {}
        samples = {}
        for m in ALL:
            score, count = arrays(test, m)
            sc = score[index]
            num = count[index]
            a, b = np.split(sc, 2)
            t = gate["thresholds"][m]["threshold"]
            fp = float((a >= t).mean())
            tp = float((b >= t).mean())
            groups = np.array(test["generator_family"])[index]
            matched = {
                g: np.logical_or(y == 0, groups == g) for g in set(groups[y == 1])
            }
            metrics[m] = dict(
                auroc=float(roc_auc_score(y, sc)),
                average_precision=float(average_precision_score(y, sc)),
                tpr=tp,
                fpr=fp,
                balanced_accuracy=(1 + tp - fp) / 2,
                patches=float(num.mean()),
                logloss=float(
                    -np.log(np.clip(np.where(y == 1, sc, 1 - sc), 1e-12, 1)).mean()
                ),
                histogram=np.bincount(num, minlength=9)[1:].tolist(),
                by_generator={
                    g: dict(
                        auroc=float(roc_auc_score(y[sub], sc[sub])),
                        tpr=float((sc[groups == g] >= t).mean()),
                    )
                    for g, sub in matched.items()
                },
            )
            require(
                abs((rankdata(sc)[1000:].sum() - 500500) / 1e6 - metrics[m]["auroc"])
                < 1e-12,
                "AUROC check",
            )
            if m in HEURISTICS:
                ref = old["suites"][suite]["by_seed"][m]["17"]
                checks.append(
                    [abs(metrics[m][k] - ref[k]) for k in ("auroc", "fpr", "tpr")]
                )
            fp_fixed, fp_draw = rates(a, weights[0], t, calibration[m])
            tp_fixed, tp_draw = rates(b, weights[1], t, calibration[m])
            samples[m] = dict(
                auroc=bootstrap_auc(a, b, *weights),
                tpr=tp_fixed,
                fpr=fp_fixed,
                fpr_cal=fp_draw,
                tpr_cal=tp_draw,
            )
        comps = {}
        for m in STRATEGIES:
            for base in (*HEURISTICS, RULE):
                pair = {}
                for k in ("auroc", "tpr", "fpr"):
                    entry = dict(
                        delta=metrics[m][k] - metrics[base][k],
                        ci95=interval(samples[m][k] - samples[base][k]),
                    )
                    if k != "auroc":
                        entry["including_calibration_ci95"] = interval(
                            samples[m][k + "_cal"] - samples[base][k + "_cal"]
                        )
                    pair[k] = entry
                comps[m + "-vs-" + base] = pair
        suites[suite] = dict(metrics=metrics, comparisons=comps)
    max_diff = np.max(checks, axis=0).tolist()
    print("Reference AUROC, FPR, TPR differences", max_diff)
    for name, value in suites["both_ood"]["metrics"].items():
        print(
            name,
            *(
                f"{value[k]:.5f}"
                for k in ("auroc", "tpr", "fpr", "balanced_accuracy", "patches")
            ),
            value["histogram"],
        )
    write_json(
        OUT / "metrics.json",
        dict(
            allocations=allocations,
            suites=suites,
            max_reference_difference=max_diff,
            checkpoint_sha256=ENTRY["sha256"],
            thresholds_sha256=stamp["barrier"],
            test_sha256=stamp["test_sha256"],
        ),
    )


if __name__ == "__main__":
    main()
