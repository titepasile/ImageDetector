"""Compute paired differences and separately examine calibration uncertainty."""

from collections import Counter
from itertools import combinations
from pathlib import Path
import json

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

from .evaluate import (
    OUT,
    HERE,
    DATA,
    METHODS,
    SEEDS,
    COUNTS,
    REFERENCE,
    overlap,
    select,
    file_digest,
    load,
    require,
    thresholds,
    write_json,
)
from src.data.holdout import SUITES


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def verify(plan):
    gate = load(OUT / "thresholds-frozen.json")
    require(
        plan["code_sha256"] == file_digest(HERE / "evaluate.py"),
        "Changed evaluation code",
    )
    require(gate["plan_sha256"] == file_digest(OUT / "plan.json"), "Changed plan")
    require(gate["thresholds"] == thresholds(plan), "Changed thresholds")
    require(
        gate["calibration_sha256"] == file_digest(OUT / "calibration.jsonl"),
        "Changed scores",
    )
    require(
        load(OUT / "calibration-complete.json")["completed"]
        <= gate["frozen_at"]
        <= load(OUT / "test-complete.json")["start"],
        "Stage order",
    )
    for entry in plan["checkpoints"].values():
        require(file_digest(entry["path"]) == entry["sha256"], "Checkpoint changed")
    groups = set()
    data = {}
    for stage in ("calibration", "test"):
        path = OUT / f"{stage}.jsonl"
        stamp = load(OUT / f"{stage}-complete.json")
        require(stamp["sha256"] == file_digest(path), "Predictions changed")
        manifest = DATA / f"{stage}.jsonl"
        require(
            file_digest(manifest) == plan["manifests"][manifest.name],
            "Manifest changed",
        )
        expected = {r["sample_id"]: r for r in rows(manifest)}
        data[stage] = rows(path)
        require(
            len(data[stage]) == len(expected) == stamp["samples"],
            "Incomplete predictions",
        )
        for r in data[stage]:
            original = expected.pop(r["sample_id"])
            require(
                r["group_id"] == original["group_id"] and r["group_id"] not in groups,
                "Non-unique groups",
            )
            groups.add(r["group_id"])
            require(
                r["target"] == original["label"]
                and r["cohort"] == original.get("cohort", "calibration"),
                "Changed labels",
            )
            require(
                r["selected"]
                == select(
                    np.asarray(r["coords"]), np.asarray(r["entropy"]), r["sample_id"]
                ),
                "Selection mismatch",
            )
            for values in r["scores"].values():
                require(set(values) == set(METHODS), "Missing method")
                scores = np.asarray(list(values.values()))
                require(np.all((0 <= scores) & (scores <= 1)), "Invalid score")
                if len(r["coords"]) == 1:
                    require(
                        np.ptp(scores, axis=0).max() < 1e-5,
                        "Single patch must be invariant",
                    )
    return data, gate


def draws(plan):
    # One group per image has been verified. Both classes have 1,000 images.
    n = plan["bootstrap"]
    rng = np.random.default_rng(plan["bootstrap_seed"])
    indices = rng.integers(0, 1000, (n, 2, 1000))
    counts = [
        np.stack([np.bincount(v, minlength=1000) for v in indices[:, k]]).astype(
            np.int32
        )
        for k in (0, 1)
    ]
    return counts, rng.integers(0, 1000, (n, 1000))


def bootstrap_auc(real, fake, wr, wf):
    # Compute the Mann-Whitney statistic with half credit for ties.
    order = np.argsort(real)
    cum = np.zeros((len(wr), len(real) + 1), dtype=np.int32)
    np.cumsum(wr[:, order], axis=1, out=cum[:, 1:])
    lo = np.searchsorted(real[order], fake, side="left")
    hi = np.searchsorted(real[order], fake, side="right")
    return np.einsum("ij,ij->i", cum[:, lo] + cum[:, hi], wf, dtype=np.int64) / (
        2 * len(real) * len(fake)
    )


def rates(scores, w, threshold, redrawn):
    fixed = np.einsum("ij,j->i", w, scores >= threshold) / len(scores)
    varied = np.einsum("ij,ij->i", w, scores[None, :] >= redrawn[:, None]) / len(scores)
    return fixed, varied


def interval(arr):
    return np.quantile(arr, [0.025, 0.975]).tolist()


def comparisons(plan):
    pairs = [tuple(p) for p in plan["primary_contrasts"]]
    pairs.extend((m, "center_high") for m in METHODS if m != "center_high")
    for n in COUNTS:
        pairs.extend([(f"diverse_{n}", f"top_{n}"), (f"diverse_{n}", f"random_{n}")])
    pairs.extend(
        [
            ("top_2", "high"),
            ("diverse_2", "high"),
            ("center_best", "center_high"),
            ("center_top_2", "center_best"),
            ("center_diverse_2", "center_best"),
            ("center_diverse_2", "center_best_random"),
            ("center_diverse_2", "center_top_2"),
            ("center_diverse_2", "diverse_3"),
            ("center_top_2", "center_best_random"),
            ("diverse_8", "center_diverse_2"),
            ("diverse_8", "center_top_2"),
            ("center_diverse_3", "center_diverse_2"),
            ("all", "diverse_8"),
            ("all", "diverse_4"),
            ("diverse_8", "diverse_2"),
        ]
    )
    return list(dict.fromkeys(pairs))


def summarize(suite, cohorts, plan, gate, weights, cal_ids, original):
    real, fake = (cohorts[k] for k in SUITES[suite])
    y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    families = np.asarray([r["generator_family"] for r in real + fake])
    subsets = {f: (families == f) | (y == 0) for f in np.unique(families[y == 1])}
    wr, wf = weights
    summary, draw, individual = {}, {}, {}
    for method in METHODS:
        individual[method] = {}
        arrays = []
        for seed in map(str, SEEDS):
            matrix = np.array([r["scores"][seed][method] for r in real + fake])
            scores = matrix[:, 0]
            a, b = np.split(scores, 2)
            t = gate["thresholds"][seed][method]["threshold"]
            cal = np.array(
                [r["scores"][seed][method][0] for r in cohorts["calibration"]]
            )
            require((cal >= t).sum() <= 10, "Bad calibration")
            # Conservatively reject ties at the 11th highest calibration score.
            redrawn = np.nextafter(
                np.partition(cal[cal_ids], -11, axis=1)[:, -11], np.inf
            )
            fpr, tpr = float((a >= t).mean()), float((b >= t).mean())
            observed = dict(
                auroc=roc_auc_score(y, scores),
                local_auroc=roc_auc_score(y, matrix[:, 1]),
                average_precision=average_precision_score(y, scores),
                fpr=fpr,
                tpr=tpr,
                balanced_accuracy=(1 + tpr - fpr) / 2,
                original_tpr=float((b >= original[seed]).mean()),
                original_fpr=float((a >= original[seed]).mean()),
            )
            by_gen = {
                f: {
                    "auroc": roc_auc_score(y[sub], scores[sub]),
                    "tpr": float((scores[families == f] >= t).mean()),
                }
                for f, sub in subsets.items()
            }
            observed["macro_auroc"] = float(
                np.mean([v["auroc"] for v in by_gen.values()])
            )
            individual[method][seed] = dict(
                **observed, threshold=t, by_generator=by_gen
            )
            fp, fp_cal = rates(a, wr, t, redrawn)
            tp, tp_cal = rates(b, wf, t, redrawn)
            arrays.append(
                dict(
                    auroc=bootstrap_auc(a, b, wr, wf),
                    tpr=tp,
                    fpr=fp,
                    balanced_accuracy=(1 + tp - fp) / 2,
                    tpr_cal=tp_cal,
                    fpr_cal=fp_cal,
                    balanced_accuracy_cal=(1 + tp_cal - fp_cal) / 2,
                )
            )
        draw[method] = {k: np.mean([x[k] for x in arrays], axis=0) for k in arrays[0]}
        summary[method] = {}
        for k in observed:
            values = [x[k] for x in individual[method].values()]
            summary[method][k] = dict(
                mean=float(np.mean(values)), seed_sd=float(np.std(values, ddof=1))
            )
    delta = {}
    for a, b in comparisons(plan):
        diff = {}
        for k in ("auroc", "tpr", "fpr", "balanced_accuracy"):
            samples = draw[a][k] - draw[b][k]
            entry = dict(
                change=summary[a][k]["mean"] - summary[b][k]["mean"],
                ci=interval(samples),
            )
            if k != "auroc":
                entry["including_calibration_ci"] = interval(
                    draw[a][k + "_cal"] - draw[b][k + "_cal"]
                )
            elif [a, b] in plan["primary_contrasts"] and suite == plan["primary_suite"]:
                tail = 0.025 / len(plan["primary_contrasts"])
                entry["bonferroni_ci"] = np.quantile(samples, [tail, 1 - tail]).tolist()
            diff[k] = entry
        delta[a + "-vs-" + b] = diff
    return dict(summary=summary, by_seed=individual, contrasts=delta)


def selection_stats(records):
    # Mean pairwise overlap per image, then average across images with pairs.
    features = {k: [] for k in METHODS}
    for r in records:
        mat = overlap(np.asarray(r["coords"]))
        ent = np.asarray(r["entropy"])
        for key, ids in r["selected"].items():
            pairs = [mat[a, b] for a, b in combinations(ids, 2)]
            features[key].append(
                (len(ids), ent[ids].mean(), np.mean(pairs) if pairs else np.nan)
            )
    result = {}
    for k, v in features.items():
        count, h, common = np.asarray(v).T
        result[k] = dict(
            mean_crops=float(count.mean()),
            mean_entropy=float(h.mean()),
            mean_overlap=(
                float(np.nanmean(common)) if np.isfinite(common).any() else None
            ),
            images_with_pairs=int(np.isfinite(common).sum()),
        )
    return result


def main():
    plan = load(OUT / "plan.json")
    data, gate = verify(plan)
    old = load(REFERENCE / "metrics.json")
    cohorts = {}
    for c in ["calibration", "real_id", "real_ood", "generated_id", "generated_ood"]:
        cohorts[c] = sorted(
            [r for r in data["calibration"] + data["test"] if r["cohort"] == c],
            key=lambda r: r["sample_id"],
        )
        require(len(cohorts[c]) == 1000, "Missing cohort")
    check = {k: dict(Counter(len(r["coords"]) for r in v)) for k, v in cohorts.items()}
    results = dict(
        candidates=check,
        statistics={k: selection_stats(v) for k, v in cohorts.items()},
        suites={},
        thresholds_sha256=file_digest(OUT / "thresholds-frozen.json"),
    )
    weights, cal_ids = draws(plan)
    discrepancies = []
    for suite in SUITES:
        print("Analyzing", suite, flush=True)
        stats = summarize(
            suite, cohorts, plan, gate, weights, cal_ids, old["original_thresholds"]
        )
        results["suites"][suite] = stats
        for m, ref in [
            ("center", "center"),
            ("high", "max_entropy"),
            ("center_high", "center_max"),
        ]:
            for seed, values in stats["by_seed"][m].items():
                previous = old["suites"][suite]["individual"][ref][seed]
                discrepancies.append(
                    [abs(previous[k] - values[k]) for k in ("auroc", "tpr", "fpr")]
                )
    results["max_prior_difference"] = dict(
        zip(("auroc", "tpr", "fpr"), np.max(discrepancies, axis=0).tolist())
    )
    print("Previous experiment differences", results["max_prior_difference"])
    write_json(OUT / "metrics.json", results)
    for m, s in results["suites"]["both_ood"]["summary"].items():
        print(
            m,
            *(
                f"{s[k]['mean']:.5f}"
                for k in ("auroc", "tpr", "fpr", "balanced_accuracy")
            ),
        )


if __name__ == "__main__":
    main()
