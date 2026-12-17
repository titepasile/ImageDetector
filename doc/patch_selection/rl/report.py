"""Recreate the local experiment report from verified aggregate and timing artifacts."""

import hashlib
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("outputs/patch-rl-seed17")
HERE = Path(__file__).resolve().parent
LABELS = {
    "center": "Center",
    "center_best": "Center + highest remaining",
    "center_top_2": "Center + top two",
    "center_diverse_2": "Three-patch heuristic",
    "diverse_8": "Eight-patch heuristic",
    "ppo3": "PPO, fixed 3",
    "ppo8": "PPO, fixed 8",
    "confidence": "Confidence rule",
    "adaptive_low": "PPO, cost 0.001",
    "adaptive": "PPO, cost 0.005",
    "adaptive_high": "PPO, cost 0.020",
}


def read(filename):
    return json.loads((OUT / filename).read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plot(data, latency):
    fig, (ax, tail) = plt.subplots(
        1, 2, figsize=(12, 5.3), dpi=140, gridspec_kw={"width_ratios": [1.15, 1]}
    )
    fig.subplots_adjust(left=0.05, right=0.945, top=0.745, bottom=0.21, wspace=0.57)
    ink = "#1c3248"
    fig.text(
        0.03,
        0.924,
        "Where the adaptive selector spends its patch budget",
        fontsize=18,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.03,
        0.851,
        "Detector seed 17   /   Adaptive PPO with a 0.005 cost per additional patch   /   1,000 images per class",
        color="#41576b",
        fontsize=11,
    )
    colors = ("#176c94", "#b95620")
    for i, (key, label) in enumerate(
        [("real_ood", "COCO"), ("generated_ood", "Midjourney")]
    ):
        y = np.array(data["allocations"]["adaptive"][key]["histogram"]) / 10
        x = np.arange(1, 9) + (i - 0.5) * 0.39
        ax.bar(x, y, width=0.36, color=colors[i], label=label)
        for j in (0, 7):
            ax.text(
                x[j] + {(1, 0): 0.32, (0, 7): -0.27}.get((i, j), 0),
                y[j] + 2.2,
                f"{y[j]:.1f}%",
                ha="center",
                color=colors[i],
                fontsize=9,
                weight="bold",
            )
    ax.set_xticks(range(1, 9))
    ax.set_title(
        "How often each class uses 1–8 patches",
        loc="left",
        color=ink,
        fontsize=12,
        weight="bold",
        pad=12,
    )
    ax.set_xlabel("Patches selected", color=ink)
    ax.set_yticks([0, 20, 40, 60, 80], ["0%", "20%", "40%", "60%", "80%"])
    ax.set_ylim(0, 98)
    ax.legend(loc="upper center", frameon=False, ncol=2, fontsize=9)
    keys = ["center_diverse_2", "ppo3", "confidence", "adaptive", "ppo8"]
    tail.set_title(
        "Time per image on CPU",
        loc="left",
        color=ink,
        fontsize=12,
        weight="bold",
        pad=12,
    )
    for j, m in enumerate(keys):
        vals = latency[m]
        x = [vals["mean_ms"], vals["p90_ms"]]
        tail.plot(x, [j, j], color="#c1ced6", lw=3, zorder=1)
        for i, c in enumerate(("#087866", "#a05538")):
            tail.scatter(
                x[i],
                j,
                color=c,
                s=55,
                label=["Mean", "90th percentile"][i] if j == 0 else None,
                zorder=3,
            )
    tail.set_yticks(range(len(keys)), [LABELS[m] for m in keys])
    tail.set_ylim(4.5, -1.2)
    tail.set_xlabel("Milliseconds", color=ink)
    tail.set_xlim(20, 80)
    tail.legend(loc="upper center", frameon=False, ncol=2, fontsize=9)
    for a, axis in [(ax, "y"), (tail, "x")]:
        a.tick_params(length=0, labelsize=9, color=ink, labelcolor=ink, pad=6)
        a.set_axisbelow(True)
        a.grid(axis=axis, color="#e3e9ef")
        a.spines[:].set_visible(False)
    fig.text(
        0.03,
        0.045,
        "Timing uses 48 COCO and 48 Midjourney images with two CPU threads, batch size one, and on-demand patch encoding.",
        fontsize=10,
        color="#41576b",
    )
    fig.savefig(HERE / "results.png", facecolor="white")
    plt.close(fig)


def main():
    data = read("metrics.json")
    suites = data["suites"]
    primary = suites["both_ood"]
    test = read("test-results.json")
    gate = read("thresholds-frozen.json")
    manifest = read("policies.json")
    latency = read("holdout-latency.json")["methods"]
    val = read("latency.json")["methods"]
    plan = read("training-plan.json")
    rule = read("confidence.json")
    assert digest(OUT / "training-plan.json") == manifest["plan_sha256"]
    assert digest(OUT / "policies.json") == gate["policy_manifest"]
    assert digest(OUT / "confidence.json") == gate["rule_sha256"]
    assert digest(HERE / "control.py") == rule["sha256"]
    assert digest(HERE / "evaluate.py") == gate["code"]
    assert digest(OUT / "thresholds-frozen.json") == data["thresholds_sha256"]
    assert digest(OUT / "test-results.json") == data["test_sha256"]
    assert max(data["max_reference_difference"]) < 1e-5
    assert digest(Path(plan["checkpoint"]["path"])) == plan["checkpoint"]["sha256"]
    for file, h in plan["source_sha256"].items():
        assert digest(HERE / file) == h
    for k, r in manifest["policies"].items():
        assert digest(OUT / (k + ".pt")) == r["sha256"]
        assert digest(OUT / (k + "-history.json")) == r["history_sha256"]
    assert manifest["end"] <= gate["frozen_at"] <= read("test.json")["start"]
    for timing in [latency, val]:
        assert all(
            m["action_matches"] == m["n"] and m["max_score_error"] < 1e-4
            for m in timing.values()
        )
    artifacts = [
        "training-plan.json",
        "policies.json",
        "thresholds-frozen.json",
        "metrics.json",
        "latency.json",
        "holdout-latency.json",
        "confidence.json",
    ]
    for file in artifacts:
        shutil.copyfile(OUT / file, HERE / file)
    plot(data, latency)
    lines = [
        "# Adaptive patch selection on COCO and Midjourney",
        "",
        "**Keep the three-patch heuristic for now.** The primary adaptive policy used more patches and had a lower AUROC. Fixed-budget PPO scored slightly higher than the matching heuristics, but both paired intervals include zero.",
        "",
        "This pilot uses one frozen detector (seed 17) and one policy seed (2026). The primary comparison was the 0.005-cost PPO agent against center, highest remaining entropy, and a third patch selected with the overlap penalty. All 11 thresholds were frozen on 1,000 separate real images before test encoding. Each gave 1% false positives on calibration.",
        "",
        "![Patch allocations and inference cost](results.png)",
        "",
        "## Combined holdout",
        "",
        "Rates and mean counts cover 1,000 Midjourney and 1,000 COCO images. Timing covers a balanced 96-image subset. Patch counts include the first patch.",
        "",
        "| Method | AUROC | Detection | False positives | Balanced accuracy | Patches | Mean ms | p90 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, label in LABELS.items():
        r = primary["metrics"][k]
        l = latency[k]
        lines.append(
            f"| {label} | {r['auroc']:.5f} | {r['tpr']:.1%} | {r['fpr']:.1%} | {r['balanced_accuracy']:.1%} | {r['patches']:.2f} | {l['mean_ms']:.1f} | {l['p90_ms']:.1f} |"
        )
    lines += [
        "",
        "## Paired comparisons",
        "",
        "Deltas subtract the reference from PPO. Intervals are paired, unadjusted 95% bootstrap intervals over 1,000 resamples of independent image groups. Rate intervals also resample calibration. Rate changes are in percentage points. Training variability is outside these intervals.",
        "",
        "| Comparison | AUROC change | Detection change | False positive change |",
        "| --- | ---: | ---: | ---: |",
    ]
    for k, base in [
        ("adaptive", "center_diverse_2"),
        ("adaptive", "confidence"),
        ("ppo3", "center_diverse_2"),
        ("ppo8", "diverse_8"),
        ("adaptive_low", "diverse_8"),
    ]:
        comp = primary["comparisons"][k + "-vs-" + base]
        cells = []
        for field in ("auroc", "tpr", "fpr"):
            v = comp[field]
            scale, digits = (1, 5) if field == "auroc" else (100, 1)
            x, lo, hi = [
                scale * t
                for t in (v["delta"], *v.get("including_calibration_ci95", v["ci95"]))
            ]
            cells.append(f"{x:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]")
        lines.append(f"| {LABELS[k]} vs {LABELS[base]} | " + " | ".join(cells) + " |")
    cost = plan["strategies"]["adaptive"]["cost"]
    validation = {
        **manifest["baselines"],
        **{k: v["validation"] for k, v in manifest["policies"].items()},
        "confidence": rule["selected"],
    }
    allocation = data["allocations"]["adaptive"]
    lines += [
        "",
        "## Did the reward transfer?",
        "",
        f"The primary agent beat the three-patch heuristic on validation under its own objective, then lost on the combined holdout. The confidence rule showed a similar reversal. The table uses the same cost for every method, adding {cost} per extra patch to mean log loss. Lower is better. Compare methods within each split.",
        "",
        "| Method | Validation patches | Validation loss + cost | Holdout patches | Holdout loss + cost |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for k in ("center", "center_diverse_2", "ppo3", "confidence", "adaptive"):
        cells = [LABELS[k]]
        for result in (validation[k], primary["metrics"][k]):
            n = result["patches"]
            objective = result["logloss"] + cost * (n - 1)
            cells.extend([f"{n:.2f}", f"{objective:.5f}"])
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Where the budget went",
        "",
        f"The primary agent averaged {validation['adaptive']['patches']:.2f} patches on development validation, {allocation['real_ood']['mean']:.2f} on COCO and {allocation['generated_ood']['mean']:.2f} on Midjourney. The final column shows what the three-patch heuristic detected on the same Midjourney images. These groups are defined by the agent's choices. They cannot establish whether taking more patches caused a miss.",
        "",
        "| Agent patches | COCO photos | Midjourney images | PPO detections | Heuristic detections |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    counts = np.sum(np.asarray(test["methods"]["adaptive"]["order"]) >= 0, axis=1)
    real = np.asarray(test["cohort"]) == "real_ood"
    fake = np.asarray(test["cohort"]) == "generated_ood"
    for key, mask in [
        ("1", counts == 1),
        ("2–7", (counts > 1) & (counts < 8)),
        ("8", counts == 8),
    ]:

        def detect(k):
            sc = np.asarray(test["methods"][k]["score"])
            return int(np.sum((sc >= gate["thresholds"][k]["threshold"]) & mask & fake))

        lines.append(
            f"| {key} | {sum(real&mask)} | {sum(fake&mask)} | {detect('adaptive')} | {detect('center_diverse_2')} |"
        )
    lines += [
        "",
        "## All four suites",
        "",
        "AUROC on the same four overlapping suites as the earlier study. Each suite has 2,000 images, drawn from four cohorts of 1,000 each.",
        "",
        "| Method | In-domain | Known real / Midjourney | COCO / known generators | COCO / Midjourney |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for k, label in LABELS.items():
        lines.append(
            f"| {label} | "
            + " | ".join(
                f"{suites[s]['metrics'][k]['auroc']:.5f}"
                for s in ("id", "generator_ood", "real_ood", "both_ood")
            )
            + " |"
        )
    lines += [
        "",
        "## Validation and timing",
        "",
        "Two CPU threads, batch size one. Each benchmark times a separate 96-image sample with randomized method order after four warmups. Timing includes reading and decoding the JPEG, candidate measurements as needed, sequential decisions, live local encoding and fusion. Compare methods within each sample. CPU times depend on machine load.",
        "",
        "| Method | Validation samples, mean patches | Validation ms | Holdout sample, mean patches | Holdout ms |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for k, label in LABELS.items():
        lines.append(
            f"| {label} | {val[k]['mean_crops']:.2f} | {val[k]['mean_ms']:.1f} | {latency[k]['mean_crops']:.2f} | {latency[k]['mean_ms']:.1f} |"
        )
    lines += [
        "",
        "## Evidence and limits",
        "",
        f"- The training set contributed {manifest['train_decisions']:,} examples with more than one valid location. All 2,329 validation images were used for epoch selection.",
        "- The cached and on-demand policies chose identical actions in all 2,112 timed predictions. The largest absolute score difference was "
        + f"{max(r['max_score_error'] for group in [val,latency] for r in group.values()):.2g}.",
        "- The five fixed reference methods reproduced their earlier seed-17 AUROC, detection rates and false positive rates on all four suites. The detector checksum was unchanged.",
        "- The earlier benchmark has already been inspected. This is an exploratory single-seed result for one held-out generator. GPU latency and additional detector seeds remain untested.",
        "",
        "[Method and reproduction](README.md) · [Detailed metrics](metrics.json) · [Holdout timing](holdout-latency.json) · [Frozen thresholds](thresholds-frozen.json)",
        "",
    ]
    (HERE / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
