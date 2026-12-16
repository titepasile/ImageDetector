"""Independently check the frozen holdout outputs and reference metrics."""

from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from scipy.stats import rankdata

OUT = Path("outputs/patch-selection-holdout")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    plan = read(OUT / "plan.json")
    report = read(OUT / "metrics.json")
    gate = read(OUT / "thresholds-frozen.json")
    prior = read(Path("doc/branch_holdout_results/report.json"))
    p = read(Path("data/holdout-midjourney-coco/protocol.json"))
    for seed, model in plan["checkpoints"].items():
        assert (
            digest(Path(model["path"]))
            == model["sha256"]
            == digest(OUT / f"seed-{seed}.pt")
        )
    cal = [
        json.loads(line)
        for line in (OUT / "calibration.jsonl").read_text().splitlines()
    ]
    test = [json.loads(line) for line in (OUT / "test.jsonl").read_text().splitlines()]
    assert len(set(r["group_id"] for r in cal + test)) == 5000
    assert (
        report["calibration"]["completed"]
        <= gate["frozen_at"]
        <= report["test"]["start"]
    )
    checked, compared = 0, 0
    max_diff = 0
    for s in plan["checkpoints"]:
        for m in plan["methods"]:
            t = gate["thresholds"][s][m]["threshold"]
            assert sum(r["scores"][s][m][0] >= t for r in cal) == 10
            for name, (real, generated) in p["suites"].items():
                rr = [r["scores"][s][m][0] for r in test if r["cohort"] == real]
                gg = [r["scores"][s][m][0] for r in test if r["cohort"] == generated]
                assert len(rr) == len(gg) == 1000
                ranks = rankdata(rr + gg, method="average")
                auroc = (ranks[1000:].sum() - 1000 * 1001 / 2) / 1e6
                fpr = sum(v >= t for v in rr) / 1000
                tpr = sum(v >= t for v in gg) / 1000
                r = report["suites"][name]["individual"][m][s]
                assert (
                    abs(auroc - r["auroc"]) < 1e-12
                    and fpr == r["fpr"]
                    and tpr == r["tpr"]
                )
                assert r["balanced_accuracy"] == (1 - fpr + tpr) / 2
                checked += 1
                if m == "center":
                    original = prior["individual"][f"lr-0.0003/scratch/seed-{s}"][name]
                    assert original["fpr"] == fpr and original["tpr"] == tpr
                    max_diff = max(max_diff, abs(auroc - original["auroc"]))
                    compared += 1
    assert max_diff < 1e-5
    artifacts = [
        "plan.json",
        "thresholds-frozen.json",
        "calibration.jsonl",
        "test.jsonl",
        "metrics.json",
        "report.md",
        "results.png",
        "run.py",
        "analyze.py",
        "report.py",
        "verify.py",
    ]
    summary = dict(
        checkpoints_unchanged=True,
        verified_seed_suite_method_results=checked,
        archived_center_comparisons=compared,
        center_rates_reproduced=True,
        max_center_auroc_error=float(max_diff),
        sha256={a: digest(OUT / a) for a in artifacts},
    )
    (OUT / "verified.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
