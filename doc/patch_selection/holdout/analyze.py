"""Report holdout metrics after verifying the complete calibration and test run."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from src.data.dataset import file_digest
from src.data.holdout import SUITES, write_json
from src.holdout_evaluation import operating_metrics, matched_diagnostic
from run import METHODS, SINGLE, DATA, PREVIOUS, OUT, SEEDS, load, thresholds

ORIGINAL = Path("outputs/branch-pretraining-lr-holdout")
FIELDS = (
    "auroc",
    "macro_generator_auroc",
    "average_precision",
    "local_auroc",
    "tpr",
    "fpr",
    "balanced_accuracy",
    "original_tpr",
    "original_fpr",
)
BOOT_FIELDS = (
    "auroc",
    "tpr",
    "fpr",
    "balanced_accuracy",
    "original_tpr",
    "original_fpr",
)


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def original_thresholds():
    hashes = load(PREVIOUS / "thresholds-frozen.json")["threshold_sha256"]
    plan = load(OUT / "plan.json")
    values = {}
    for s in SEEDS:
        key = f"seed-{s}/lr-0.0003/scratch"
        path = ORIGINAL / key / "threshold.json"
        assert file_digest(path) == hashes[key]
        saved = load(path)
        assert saved["checkpoint_sha256"] == plan["checkpoints"][str(s)]["sha256"]
        values[str(s)] = saved["threshold"]
    return values


def verify_stage(stage, plan, frozen):
    path = OUT / f"{stage}.jsonl"
    stamp = load(OUT / f"{stage}-complete.json")
    assert stamp["sha256"] == file_digest(path)
    if stage == "test":
        assert frozen["frozen_at"] <= stamp["start"]
    else:
        assert stamp["completed"] <= frozen["frozen_at"]
    rows = read(path)
    assert file_digest(DATA / f"{stage}.jsonl") == plan["manifests"][f"{stage}.jsonl"]
    spec = {r["sample_id"]: r for r in read(DATA / f"{stage}.jsonl")}
    assert (
        len(rows)
        == len(spec)
        == len({r["group_id"] for r in rows})
        == len({r["sample_id"] for r in rows})
    )
    for r in rows:
        m = spec[r["sample_id"]]
        assert r["target"] == m["label"] and r["source_domain"] == m["source_domain"]
        assert (
            r["cohort"] == m.get("cohort", "calibration")
            and r["group_id"] == m["group_id"]
        )
        assert r["generator_family"] == (m.get("generator_family") or "real")
        c = r["choices"]
        for k in SINGLE:
            assert (
                c["min_entropy"]["entropy"]
                <= c[k]["entropy"]
                <= c["max_entropy"]["entropy"]
            )
        for scores in r["scores"].values():
            assert set(scores) == set(METHODS)
            if r["candidates"] == 1:
                np.testing.assert_allclose(
                    list(scores.values()), [scores["center"]] * len(METHODS), atol=1e-6
                )
    diff = {}
    for s in SEEDS:
        key = f"seed-{s}/lr-0.0003/scratch"
        archived = ORIGINAL / key / stage / "predictions.jsonl"
        record = load(
            ORIGINAL / "completed" / (key.replace("/", "--") + f"--{stage}.json")
        )
        assert record["checkpoint_sha256"] == plan["checkpoints"][str(s)]["sha256"]
        assert file_digest(archived) == next(
            v for k, v in record["artifacts"].items() if k.endswith("predictions.jsonl")
        )
        old = {r["sample_id"]: r["score"] for r in read(archived)}
        assert set(spec) == set(old)
        diff[str(s)] = max(
            abs(r["scores"][str(s)]["center"][0] - old[r["sample_id"]]) for r in rows
        )
        assert diff[str(s)] < 1e-4
    return rows, dict(center_max_abs_difference=diff, **stamp)


def group_counts(plan, n=1000):
    # Every frozen image is its own group. Generate the same ordered class draws
    # as src.holdout_evaluation.group_bootstrap, represented as multiplicities.
    rng = np.random.default_rng(plan["bootstrap_seed"])
    pairs = rng.integers(0, n, (plan["bootstrap"], 2, n))
    return [
        np.stack([np.bincount(v, minlength=n) for v in pairs[:, c, :]]).astype(np.int32)
        for c in (0, 1)
    ]


def auc_distribution(real, gen, neg, pos):
    order = np.argsort(real)
    lo = np.searchsorted(real[order], gen, side="left")
    hi = np.searchsorted(real[order], gen, side="right")
    counts = np.zeros((len(neg), len(real) + 1), dtype=np.int32)
    np.cumsum(neg[:, order], axis=1, out=counts[:, 1:])
    # Ties contribute half a win. All draws have the same class sizes.
    return np.einsum("ij,ij->i", counts[:, lo] + counts[:, hi], pos, dtype=np.int64) / (
        2 * len(real) * len(gen)
    )


def bootstrap(scores, threshold, original, weights):
    real, gen = np.split(scores, 2)
    neg, pos = weights

    def rate(w, s, t):
        return np.einsum("ij,j->i", w, s >= t) / len(s)

    fpr, tpr = rate(neg, real, threshold), rate(pos, gen, threshold)
    return dict(
        auroc=auc_distribution(real, gen, neg, pos),
        fpr=fpr,
        tpr=tpr,
        balanced_accuracy=(1 + tpr - fpr) / 2,
        original_fpr=rate(neg, real, original),
        original_tpr=rate(pos, gen, original),
    )


def summarize(values):
    return dict(mean=float(np.mean(values)), seed_sd=float(np.std(values, ddof=1)))


def suite_report(rows, frozen, original, weights):
    rows = sorted(rows, key=lambda r: (r["target"], r["sample_id"]))
    assert [r["target"] for r in rows] == [0] * 1000 + [1] * 1000
    families = sorted({r["generator_family"] for r in rows if r["target"]})
    agg, draws, individual = {}, {}, {}
    for method in METHODS:
        per_seed, samples = {}, []
        for seed in map(str, SEEDS):
            threshold = frozen["thresholds"][seed][method]["threshold"]
            matrix = np.asarray(
                [r["scores"][seed][method] for r in rows], dtype=np.float64
            )
            assert matrix.shape == (2000, 2) and np.all((0 <= matrix) & (matrix <= 1))
            scores = matrix[:, 0]
            rec = [dict(r, score=float(sc)) for r, sc in zip(rows, scores)]
            result = operating_metrics(rec, threshold)
            result["local_auroc"] = roc_auc_score(
                [r["target"] for r in rows], matrix[:, 1]
            )
            result["original_tpr"] = float((scores[1000:] >= original[seed]).mean())
            result["original_fpr"] = float((scores[:1000] >= original[seed]).mean())
            result["by_generator"] = {
                f: operating_metrics(
                    [r for r in rec if not r["target"] or r["generator_family"] == f],
                    threshold,
                )
                for f in families
            }
            result["matched_diagnostic"] = matched_diagnostic(rec, threshold)
            per_seed[seed] = result
            samples.append(bootstrap(scores, threshold, original[seed], weights))
        individual[method] = per_seed
        agg[method] = {k: summarize([v[k] for v in per_seed.values()]) for k in FIELDS}
        draws[method] = {
            k: np.mean([r[k] for r in samples], axis=0) for k in BOOT_FIELDS
        }

    def ci(a):
        return np.quantile(a, [0.025, 0.975]).tolist()

    intervals = {k: {field: ci(a) for field, a in v.items()} for k, v in draws.items()}
    comparisons = {}
    for a, b in [(k, "center") for k in METHODS if k != "center"] + [
        ("center_max", "center_random"),
        ("center_max", "max_entropy"),
        ("max_entropy", "random"),
    ]:
        comparisons[f"{a}_minus_{b}"] = {
            k: dict(
                delta=agg[a][k]["mean"] - agg[b][k]["mean"],
                ci95=ci(draws[a][k] - draws[b][k]),
            )
            for k in BOOT_FIELDS
        }
    return dict(
        mean_and_sd=agg, individual=individual, ci95=intervals, comparisons=comparisons
    )


def main():
    plan = load(OUT / "plan.json")
    gate = load(OUT / "thresholds-frozen.json")
    assert gate["plan_sha256"] == file_digest(OUT / "plan.json")
    assert plan["code_sha256"] == file_digest(OUT / "run.py")
    assert gate["calibration_sha256"] == file_digest(OUT / "calibration.jsonl")
    assert gate["thresholds"] == thresholds(plan)
    assert all(
        v["calibration_fpr"] <= plan["target_fpr"]
        for s in gate["thresholds"].values()
        for v in s.values()
    )
    original = original_thresholds()
    cal, cal_check = verify_stage("calibration", plan, gate)
    test, test_check = verify_stage("test", plan, gate)
    assert not set(r["group_id"] for r in cal).intersection(r["group_id"] for r in test)
    results = dict(
        original_thresholds=original,
        calibration=cal_check,
        test=test_check,
        cohort_stats={},
        suites={},
        thresholds_sha256=file_digest(OUT / "thresholds-frozen.json"),
    )
    for group in (
        "calibration",
        "real_id",
        "generated_id",
        "real_ood",
        "generated_ood",
    ):
        subset = [r for r in cal + test if r["cohort"] == group]
        assert len(subset) == 1000
        if group != "calibration":
            assert {r["sample_id"] for r in subset} == {
                r["sample_id"] for r in read(DATA / f"{group}.jsonl")
            }
        results["cohort_stats"][group] = dict(
            candidates=dict(Counter(r["candidates"] for r in subset)),
            choices={
                k: dict(
                    moved=sum(
                        r["choices"][k]["xy"] != r["choices"]["center"]["xy"]
                        for r in subset
                    ),
                    mean_entropy=float(
                        np.mean([r["choices"][k]["entropy"] for r in subset])
                    ),
                )
                for k in SINGLE
            },
        )
    weights = group_counts(plan)
    for suite, names in SUITES.items():
        result = suite_report(
            [r for r in test if r["cohort"] in names], gate, original, weights
        )
        results["suites"][suite] = result
        print(suite, flush=True)
        for method, v in result["mean_and_sd"].items():
            print(
                method,
                *(
                    f"{v[k]['mean']:.5f}"
                    for k in (
                        "auroc",
                        "tpr",
                        "fpr",
                        "balanced_accuracy",
                        "original_tpr",
                        "original_fpr",
                    )
                ),
                flush=True,
            )
    write_json(OUT / "metrics.json", results)


if __name__ == "__main__":
    main()
