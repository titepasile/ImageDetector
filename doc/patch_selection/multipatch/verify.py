"""Check all calibration thresholds, operating rates and rankings independently."""

from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
OUT = Path("outputs/patch-diversity-holdout")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(name):
    return json.loads((OUT / name).read_text())


def main():
    if not __debug__:
        raise ValueError("Use Python without -O")
    gate = read("thresholds-frozen.json")
    plan = read("plan.json")
    stats = read("metrics.json")
    protocol = json.loads(
        Path("data/holdout-midjourney-coco/protocol.json").read_text()
    )
    assert digest(OUT / "plan.json") == gate["plan_sha256"]
    assert (
        read("calibration-complete.json")["completed"]
        <= gate["frozen_at"]
        <= read("test-complete.json")["start"]
    )
    outputs = {}
    for stage in ("calibration", "test"):
        path = OUT / f"{stage}.jsonl"
        assert digest(path) == read(stage + "-complete.json")["sha256"]
        outputs[stage] = list(map(json.loads, path.read_text().splitlines()))
    cal = outputs["calibration"]
    test = outputs["test"]
    assert len(set(r["group_id"] for r in cal + test)) == 5000
    assert len(cal) == 1000 and len(test) == 4000
    checked = 0
    for s, c in plan["checkpoints"].items():
        assert digest(c["path"]) == c["sha256"]
        for m in plan["methods"]:
            scores = sorted((r["scores"][s][m][0] for r in cal), reverse=True)
            t = gate["thresholds"][s][m]["threshold"]
            assert t == np.nextafter(scores[10], np.inf)
            assert sum(x >= t for x in scores) == 10
            for suite, (domain, generator) in protocol["suites"].items():
                real = [r["scores"][s][m][0] for r in test if r["cohort"] == domain]
                fake = [r["scores"][s][m][0] for r in test if r["cohort"] == generator]
                assert len(real) == len(fake) == 1000
                ranks = rankdata(real + fake, method="average")
                auroc = (ranks[1000:].sum() - 500500) / 1e6
                obs = stats["suites"][suite]["by_seed"][m][s]
                assert abs(auroc - obs["auroc"]) < 1e-12
                assert sum(v >= t for v in real) / 1000 == obs["fpr"]
                assert sum(v >= t for v in fake) / 1000 == obs["tpr"]
                assert (
                    abs((1 - obs["fpr"] + obs["tpr"]) / 2 - obs["balanced_accuracy"])
                    < 1e-12
                )
                checked += 1
    assert checked == 3 * len(plan["methods"]) * 4
    assert max(stats["max_prior_difference"].values()) < 1e-4
    generated = [
        "calibration.jsonl",
        "test.jsonl",
        "plan.json",
        "thresholds-frozen.json",
        "metrics.json",
        "calibration-complete.json",
        "test-complete.json",
    ]
    sources = [
        "evaluate.py",
        "analyze.py",
        "verify.py",
        "test_multipatch.py",
        "render.py",
        "report.md",
        "results.png",
    ]
    record = dict(
        seed_method_suite_checks=checked,
        thresholds=len(plan["methods"]) * 3,
        prior_result_max_difference=stats["max_prior_difference"],
        unchanged_checkpoints=True,
        output_sha256={k: digest(OUT / k) for k in generated},
        archive_sha256={k: digest(HERE / k) for k in sources},
    )
    (HERE / "verified.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Verified {checked} evaluations and all thresholds.")


if __name__ == "__main__":
    main()
