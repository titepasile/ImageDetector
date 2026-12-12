"""Fixed-threshold holdout reporting, with paired group bootstrap comparisons."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .data.dataset import file_digest
from .data.holdout import SUITES, rank, write_json
from .evaluation import classification_metrics


def read_predictions(path, manifest):
    predictions = [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]
    expected = {r["sample_id"]: r for r in manifest}
    if len(predictions) != len(expected) or {
        r["sample_id"] for r in predictions
    } != set(expected):
        raise ValueError("Predictions do not cover the exact frozen cohort")
    for r in predictions:
        source = expected[r["sample_id"]]
        if (
            r["target"] != source["label"]
            or r["group_id"] != source["group_id"]
            or r["source_domain"] != source["source_domain"]
            or r["generator_family"] != (source.get("generator_family") or "real")
            or not np.isfinite(r["score"])
            or not 0 <= r["score"] <= 1
        ):
            raise ValueError("Prediction metadata/score differs from frozen cohort")
    return predictions


def select_threshold(records, target_fpr=0.01):
    if not records or any(r["target"] != 0 for r in records):
        raise ValueError("Threshold selection requires real-only calibration images")
    if len({r["group_id"] for r in records}) != len(records):
        raise ValueError("Calibration requires independent real groups")
    if not 0 <= target_fpr < 1:
        raise ValueError("target_fpr must be in [0, 1)")
    scores = np.asarray([r["score"] for r in records], dtype=np.float64)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Calibration scores must be finite probabilities")
    allowed = int(np.floor(target_fpr * len(scores)))
    # score >= threshold is positive. Move above the first disallowed score;
    # ties are all rejected together. >1 is valid when a maximum score is 1.
    boundary = np.sort(scores)[::-1][allowed]
    threshold = float(np.nextafter(boundary, np.inf))
    return dict(
        threshold=threshold,
        target_fpr=target_fpr,
        calibration_fpr=float(np.mean(scores >= threshold)),
        calibration_groups=len(scores),
        positive_rule="score >= threshold",
        calibrated_probabilities=False,
    )


def operating_metrics(records, threshold):
    result = classification_metrics(records)
    # The shared evaluator reports threshold .5; all operating-point values in
    # this report are replaced using the separately frozen threshold.
    targets = np.asarray([r["target"] for r in records])
    predicted = np.asarray([r["score"] for r in records], dtype=np.float64) >= threshold
    real, generated = targets == 0, targets == 1
    fp, tp = int(predicted[real].sum()), int(predicted[generated].sum())
    tn, fn = int(real.sum()) - fp, int(generated.sum()) - tp
    fpr = fp / int(real.sum()) if real.any() else None
    tpr = tp / int(generated.sum()) if generated.any() else None
    result.update(
        threshold=threshold,
        fp=fp,
        tp=tp,
        tn=tn,
        fn=fn,
        fpr=fpr,
        tpr=tpr,
        accuracy=float((predicted == targets).mean()),
        balanced_accuracy=(
            (1 - fpr + tpr) / 2 if fpr is not None and tpr is not None else None
        ),
        prevalence=float(generated.mean()),
    )
    return result


def matched_diagnostic(records, threshold):
    """Equal class counts within exact codec/quality/sampling/resolution strata."""
    strata = defaultdict(lambda: {0: [], 1: []})
    for row in records:
        key = tuple(
            row[field]
            for field in (
                "codec",
                "jpeg_quality",
                "jpeg_subsampling",
                "native_resolution",
            )
        )
        strata[key][row["target"]].append(row)
    selected = []
    support = []
    for key, classes in sorted(strata.items()):
        n = min(len(classes[0]), len(classes[1]))
        support.append(
            dict(
                stratum=list(key),
                real=len(classes[0]),
                generated=len(classes[1]),
                selected_per_class=n,
            )
        )
        for rows in classes.values():
            selected += sorted(rows, key=lambda r: rank(r["sample_id"], 17))[:n]
    return dict(
        samples=len(selected),
        support=support,
        metrics=operating_metrics(selected, threshold) if selected else None,
        note="Diagnostic selected population; exact metadata matching does not equalize content, encoders, or upstream JPEG history.",
    )


def group_bootstrap(
    records_by_run, thresholds, repeats=1000, seed=71, baseline_variant="baseline"
):
    """Same resampled groups for every model/seed; seeds are not extra images.

    Stratify by class to avoid undefined AUROC resamples. Intervals condition on
    the fitted models and calibration thresholds; seed spread is separate.
    """
    keys = sorted(records_by_run)
    reference = sorted(records_by_run[keys[0]], key=lambda r: r["sample_id"])
    ids = [r["sample_id"] for r in reference]
    labels = np.asarray([r["target"] for r in reference])
    groups = defaultdict(list)
    for i, r in enumerate(reference):
        groups[(r["target"], r["group_id"])].append(i)
    if len({r["group_id"] for r in reference}) != len(groups):
        raise ValueError("Mixed-label groups require a different bootstrap design")
    by_class = [
        [indices for (label, _), indices in groups.items() if label == c]
        for c in (0, 1)
    ]
    scores = {}
    for key in keys:
        ordered = sorted(records_by_run[key], key=lambda r: r["sample_id"])
        if [r["sample_id"] for r in ordered] != ids:
            raise ValueError("Paired comparisons require identical cohorts")
        scores[key] = np.asarray([r["score"] for r in ordered], dtype=np.float64)
    variants = sorted({key[0] for key in keys})
    draws = {v: defaultdict(list) for v in variants}
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        indices = np.concatenate(
            [
                np.concatenate(
                    [buckets[i] for i in rng.integers(0, len(buckets), len(buckets))]
                )
                for buckets in by_class
                if buckets
            ]
        )
        y = labels[indices]
        values = {v: defaultdict(list) for v in variants}
        for key in keys:
            s = scores[key][indices]
            p = s >= thresholds[key]
            values[key[0]]["fpr"].append(float(p[y == 0].mean()))
            values[key[0]]["tpr"].append(float(p[y == 1].mean()))
            values[key[0]]["auroc"].append(float(roc_auc_score(y, s)))
        for v in variants:
            for metric, samples in values[v].items():
                draws[v][metric].append(float(np.mean(samples)))
    intervals = {
        v: {
            metric: np.quantile(values, [0.025, 0.975]).tolist()
            for metric, values in metrics.items()
        }
        for v, metrics in draws.items()
    }
    differences = {}
    for v in variants:
        if v == baseline_variant or baseline_variant not in draws:
            continue
        differences[v] = {
            metric: np.quantile(
                np.asarray(values) - np.asarray(draws[baseline_variant][metric]),
                [0.025, 0.975],
            ).tolist()
            for metric, values in draws[v].items()
        }
    return dict(
        repeats=repeats,
        seed=seed,
        baseline_variant=baseline_variant,
        seed_mean_ci95=intervals,
        paired_difference_vs_baseline_ci95=differences,
    )


def build_report(
    root, data, variants, seeds, repeats=1000, baseline_variant="baseline"
):
    root, data = Path(root), Path(data)
    protocol = json.loads((data / "protocol.json").read_text())
    cohorts = {
        name: [
            json.loads(line)
            for line in (data / f"{name}.jsonl").read_text().splitlines()
        ]
        for name in ("real_id", "real_ood", "generated_id", "generated_ood")
    }
    test_manifest = [r for rows in cohorts.values() for r in rows]
    results, thresholds, suite_rows = {}, {}, defaultdict(dict)
    for variant in variants:
        for seed in seeds:
            key = (variant, seed)
            directory = root / f"seed-{seed}" / variant
            calibration = json.loads((directory / "threshold.json").read_text())
            if calibration["checkpoint_sha256"] != file_digest(directory / "best.pt"):
                raise ValueError("Threshold belongs to a different checkpoint")
            if (
                calibration["calibration_manifest_sha256"]
                != protocol["manifests"]["calibration.jsonl"]
            ):
                raise ValueError(
                    "Threshold belongs to a different calibration inventory"
                )
            thresholds[key] = calibration["threshold"]
            predictions = read_predictions(
                directory / "test/predictions.jsonl", test_manifest
            )
            results[f"{variant}/seed-{seed}"] = {}
            for suite, names in SUITES.items():
                ids = {r["sample_id"] for name in names for r in cohorts[name]}
                rows = [r for r in predictions if r["sample_id"] in ids]
                suite_rows[suite][key] = rows
                result = operating_metrics(rows, thresholds[key])
                result["matched_diagnostic"] = matched_diagnostic(rows, thresholds[key])
                result["by_generator"] = {
                    family: operating_metrics(
                        [
                            r
                            for r in rows
                            if not r["target"] or r["generator_family"] == family
                        ],
                        thresholds[key],
                    )
                    for family in sorted(
                        {r["generator_family"] for r in rows if r["target"]}
                    )
                }
                results[f"{variant}/seed-{seed}"][suite] = result
    aggregate = {}
    for suite, rows in suite_rows.items():
        aggregate[suite] = {}
        for variant in variants:
            metrics = [results[f"{variant}/seed-{s}"][suite] for s in seeds]
            aggregate[suite][variant] = {
                metric: dict(
                    mean=float(np.mean(values)),
                    seed_sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                )
                for metric in (
                    "auroc",
                    "macro_generator_auroc",
                    "average_precision",
                    "fpr",
                    "tpr",
                    "balanced_accuracy",
                )
                for values in [[m[metric] for m in metrics]]
            }
        if repeats:
            print(f"Grouped bootstrap: {suite}, {repeats} resamples", flush=True)
            aggregate[suite]["bootstrap"] = group_bootstrap(
                rows, thresholds, repeats, baseline_variant=baseline_variant
            )
    report = dict(
        protocol_sha256=file_digest(data / "protocol.json"),
        individual=results,
        aggregate=aggregate,
        limitations=protocol["limitations"]
        + [
            "Bootstrap intervals condition on fitted models and thresholds; calibration uncertainty is not resampled."
        ],
    )
    write_json(root / "report.json", report)
    lines = [
        "# Midjourney / COCO experiment results",
        "",
        "Generated is positive. Each model's threshold is selected on the separate real-only calibration cohort at target FPR 1%. All values below are means across seeds; these are not ensemble predictions.",
        "",
        "| Suite | Model | AUROC | FPR | TPR |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for suite in SUITES:
        for variant in variants:
            m = aggregate[suite][variant]
            lines.append(
                f"| {suite} | {variant} | {m['auroc']['mean']:.4f} | {m['fpr']['mean']:.4f} | {m['tpr']['mean']:.4f} |"
            )
    lines += [
        "",
        "Seed spread, per-generator metrics, confusion counts and paired group-bootstrap intervals are in `report.json`.",
        "",
        *[f"- {item}" for item in report["limitations"]],
        "",
    ]
    (root / "report.md").write_text("\n".join(lines))
    return report
