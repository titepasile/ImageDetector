"""Archive verified aggregates and render the reward and oracle comparison."""

import shutil
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analyze import check, PAIRS
from .evaluate import OUT, HERE, ALL, policies
from ..rl.cache import load, file_digest

LABELS = dict(
    center="Center",
    center_diverse_2="Three-patch heuristic",
    ppo3="Fixed PPO, 3",
    confidence="Confidence rule",
    adaptive="Original pilot, ≤8",
    pilot_cap3="Original pilot, capped at 3",
    bce3="BCE, ≤3",
    bce8="BCE, ≤8",
    threshold3="Threshold, ≤3",
    threshold8="Threshold, ≤8",
    rising8="Threshold + rising cost, ≤8",
    rank8="Rank, ≤8",
    ppo8="Fixed PPO, 8",
)
CONTRASTS = [
    "Threshold vs BCE, ≤3",
    "Threshold vs BCE, ≤8",
    "Rising vs flat cost, ≤8",
    "Rank vs BCE, ≤8",
    "Pilot cap 3 vs cap 8",
]


def chart(oracle, comps):
    ink = "#152f46"
    blue = "#126a98"
    green = "#087b67"
    orange = "#b85120"
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12.8, 5.5), dpi=150, gridspec_kw={"width_ratios": [1.14, 1]}
    )
    fig.subplots_adjust(left=0.061, right=0.969, wspace=0.65, bottom=0.232, top=0.725)
    fig.text(
        0.027,
        0.905,
        "What could better patch selection recover?",
        color=ink,
        weight="bold",
        fontsize=19,
    )
    fig.text(
        0.027,
        0.838,
        "COCO and Midjourney    /    1,000 images per class    /    Frozen detector seed 17",
        color="#405e76",
        fontsize=11,
    )
    for ax, title in [
        (left, "AUROC by patch budget"),
        (right, "Change in partial AUROC"),
    ]:
        ax.set_title(title, loc="left", size=13, color=ink, pad=13, weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9, labelcolor=ink)
        ax.set_axisbelow(True)
    left.grid(axis="y", color="#dce5eb")
    left.set_ylim(0.928, 1.0005)
    left.set_yticks([0.93, 0.95, 0.97, 0.99])
    left.set_xticks(range(1, 9))
    left.set_xlabel("Maximum patches", color=ink)
    for key, label, color in [
        ("best_set", "Best set with center*", green),
        ("ppo8_best_stop", "Best stopping point*", orange),
        ("ppo8", "Fixed PPO path", blue),
    ]:
        y = [e["auroc"] for e in oracle[key]]
        left.plot(range(1, 9), y, color=color, marker="o", lw=2, ms=4)
        left.text(
            8.35,
            y[-1],
            label,
            ha="left",
            va="center",
            color=color,
            size=9,
            weight="bold",
        )
    left.set_xlim(0.84, 12.75)
    right.grid(axis="x", color="#dce5eb")
    right.axvline(0, color=ink, lw=1)
    for i, (a, b) in enumerate(PAIRS[:5]):
        data = comps[a + "-vs-" + b]["partial_auc"]
        lo, hi = data["ci95"]
        x = data["delta"]
        c = green if lo > 0 else orange if hi < 0 else blue
        right.plot([lo, hi], [i, i], color=c, lw=2)
        right.scatter([x], [i], s=42, color=c, zorder=4)
    right.set_yticks(range(5), CONTRASTS)
    right.set_ylim(4.55, -0.55)
    right.set_xlim(-0.055, 0.04)
    right.set_xticks([-0.04, -0.02, 0, 0.02, 0.04])
    right.set_xlabel("Standardized partial AUROC through 5% FPR", color=ink)
    fig.text(
        0.028,
        0.076,
        "* Oracles use true labels. The stopping oracle chooses a prefix of the fixed eight-patch PPO path.",
        size=10,
        color="#405e76",
    )
    fig.text(
        0.028,
        0.033,
        "Intervals show paired 95% bootstrap estimates. Positive changes favor the first method in each comparison.",
        size=10,
        color="#405e76",
    )
    fig.savefig(HERE / "comparison.png", facecolor="white")
    plt.close(fig)


def main():
    check()
    policies()
    read = lambda name: load(OUT / (name + ".json"))
    oracle = read("oracle")
    diag = read("diagnostics")
    raw = read("metrics")
    timings = read("latency")
    gate = read("thresholds")
    frozen = read("frozen")["policies"]
    assert gate["source"] == file_digest(HERE / "evaluate.py")
    assert oracle["search_sha256"] == file_digest(HERE / "enumerate.cpp")
    assert timings["predictions"] == file_digest(OUT / "test.npz")
    latency = timings["methods"]
    assert all(x["n"] == 96 and x["max_error"] < 1e-4 for x in latency.values())
    for name in (
        "oracle",
        "plan",
        "frozen",
        "thresholds",
        "scored",
        "metrics",
        "diagnostics",
        "latency",
    ):
        shutil.copyfile(OUT / (name + ".json"), HERE / (name + ".json"))
    data = raw["suites"]
    both = data["both_ood"]
    comp = both["comparisons"]
    ref = oracle["suites"]["both_ood"]
    chart(ref, comp)
    lines = []

    def line(s=""):
        lines.extend([s, ""])

    def table(headers, rows):
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| --- |" + " ---: |" * (len(headers) - 1))
        for row in rows:
            assert len(row) == len(headers)
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    line("# Patch rewards and oracle study")
    line(
        "**Keep the three-patch heuristic for accuracy.** Capping the original adaptive agent at three is a useful speed option. Changing to the threshold reward showed no clear improvement over BCE at three patches. At eight, increasing the price of later patches helped the threshold agent on the low-FPR metric."
    )
    line(
        "All results use the same frozen detector, seed 17, and one PPO seed, 2026. The four previously opened suites share four 1,000-image cohorts. The 722 reserved images stayed untouched. This is exploratory evidence from one held-out generator."
    )
    line("![Oracle and reward comparison](comparison.png)")
    line("## How much room is there?")
    line(
        f'The search scored {oracle["combinations"]:,} distinct center-containing sets on 4,000 images. At each budget the oracle uses the label to pick the best signed fused margin among all allowed sets up to that size. The stopping oracle chooses the best prefix of the fixed eight-patch PPO sequence. Both use knowledge unavailable at inference. All oracle rates below use the original pilot’s fixed cutoff of {oracle["threshold"]:.4f}.'
    )
    rows = []
    for i, r in enumerate(ref["best_set"]):
        rows.append(
            [
                str(i + 1),
                f"{ref['ppo8'][i]['auroc']:.5f}",
                f"{ref['ppo8_best_stop'][i]['auroc']:.5f}",
                f"{r['auroc']:.5f}",
                f"{r['tpr']:.1%}",
                f"{r['fpr']:.1%}",
            ]
        )
    table(
        [
            "Budget",
            "Fixed path AUROC",
            "Best stop AUROC",
            "Best set AUROC",
            "Best set TPR",
            "Best set FPR",
        ],
        rows,
    )
    line("### Which patches should contribute to the mean?")
    line(
        "These AUROCs use only patches each method actually read on COCO and Midjourney. The three oracle columns use labels to choose a prefix, any subset containing the center, or any nonempty subset including those that omit the center. The last column relaxes the center requirement, so it can exceed the center-constrained search above."
    )
    rows = []
    for k in (
        "center_diverse_2",
        "ppo3",
        "ppo8",
        "adaptive",
        "pilot_cap3",
        "threshold3",
        "rising8",
    ):
        pool = diag["pool"][k]["both_ood"]
        rows.append(
            [LABELS[k]]
            + [
                f"{pool[v]['auroc']:.5f}"
                for v in ("original", "best_stop", "keep_center", "any_subset")
            ]
        )
    table(
        ["Acquisition rule", "Actual", "Best stop", "Subset with center", "Any subset"],
        rows,
    )
    line(
        "A useful follow-up would hold the three heuristic locations fixed and learn how much each patch should contribute. The size of the oracle gap alone cannot establish how much a label-free model can recover."
    )
    line("## Reward comparison")
    line(
        "Each of the six new agents used the same validation selection rule. The primary comparison is threshold versus BCE with a three-patch limit. Partial AUROC is standardized over 0–5% FPR, with chance at 0.5. Rates use each method’s own cutoff, fixed at 10 false positives on 1,000 separate calibration images before scoring the new policies. A cap truncates the original trajectory. Training with a smaller budget also changes the observation and decisions."
    )
    line("### COCO and Midjourney")
    rows = []
    for k in ALL:
        r = both["metrics"][k]
        l = latency[k]
        rows.append(
            [
                LABELS[k],
                f"{r['auroc']:.5f}",
                f"{r['partial_auc']:.5f}",
                f"{r['tpr']:.1%}",
                f"{r['fpr']:.1%}",
                f"{r['patches']:.2f}",
                f"{l['mean_ms']:.1f}",
                f"{l['p90_ms']:.1f}",
            ]
        )
    table(
        [
            "Policy",
            "AUROC",
            "Partial AUROC",
            "TPR",
            "FPR",
            "Patches",
            "Mean ms",
            "p90 ms",
        ],
        rows,
    )
    line(
        f"CPU timing used two threads and 96 images, 48 per class. All {sum(x['n'] for x in latency.values()):,} timed predictions matched the cached actions. Maximum absolute score difference was {max(x['max_error'] for x in latency.values()):.2g}."
    )
    line("### Paired differences")
    line(
        "Each row subtracts the second method from the first. Intervals use 1,000 paired resamples, with calibration resampled for rates. Rate differences are percentage points. Only the first comparison was designated primary. Intervals exclude training variation and do not adjust for multiple comparisons."
    )
    rows = []
    pairs = PAIRS[:5] + [("pilot_cap3", "center_diverse_2")]
    for label, (a, b) in zip(CONTRASTS + ["Pilot cap 3 vs heuristic"], pairs):
        r = comp[a + "-vs-" + b]
        row = [label]
        for field in ("partial_auc", "tpr", "fpr", "patches"):
            v = r[field]
            scale, digits = (
                (100, 1)
                if field in ("fpr", "tpr")
                else (1, 2 if field == "patches" else 5)
            )
            x, lo, hi = [
                t * scale
                for t in (v["delta"], *v.get("including_calibration_ci95", v["ci95"]))
            ]
            row.append(f"{x:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]")
        rows.append(row)
    table(["Comparison", "Partial AUROC", "TPR", "FPR", "Mean patches"], rows)
    line("### In-domain and mixed suites")
    rows = []
    for k in ALL:
        r = data["id"]["metrics"][k]
        rows.append(
            [
                LABELS[k],
                f"{r['auroc']:.5f}",
                f"{r['partial_auc']:.5f}",
                f"{r['tpr']:.1%}",
                f"{r['fpr']:.1%}",
                f"{r['patches']:.2f}",
            ]
            + [
                f"{data[s]['metrics'][k]['auroc']:.5f}"
                for s in ("generator_ood", "real_ood")
            ]
        )
    table(
        [
            "Policy",
            "ID AUROC",
            "ID partial",
            "ID TPR",
            "ID FPR",
            "ID patches",
            "ID real / MJ AUROC",
            "COCO / ID generated AUROC",
        ],
        rows,
    )
    line("## What the agents learned")
    head = diag["rank_headroom"]
    line(
        f"The ranking agent selected only the center. Even perfect ranking could not pay for a second patch on {head['cannot_repay']:,} of {head['n']:,} training examples with a choice ({head['cannot_repay']/head['n']:.1%}). Median possible improvement was {head['median']:.6f} with a cost of 0.005. The reward scales differ, so this tests a particular combination of ranking and cost."
    )
    rows = []
    for k in ALL:
        g = diag["geometry"][k]["both_ood"]
        if g["extra"]:
            rows.append(
                [
                    LABELS[k],
                    f"{g['second_is_top']:.1%}",
                    f"{g['mean_entropy']:.2f}",
                    f"{g['mean_max_overlap']:.1%}",
                    f"{g['unique_fraction']:.1%}",
                ]
            )
    table(
        [
            "Policy",
            "Second is highest entropy",
            "Extra patch bits",
            "Overlap",
            "Unique area fraction",
        ],
        rows,
    )
    line(
        "The second-patch comparison includes only images where the agent took one. Overlap is the mean maximum fraction of each additional patch shared with any previous patch. Unique area is the union divided by summed patch areas, averaged over images including those that stopped immediately."
    )
    line("### Marginal value of another patch")
    line(
        "Original adaptive agent on COCO and Midjourney at its frozen cutoff. The last two columns measure how well the signal ranks currently wrong predictions that a later observed prefix corrects, among currently wrong images that continued. A score of 0.5 is chance. This conditional diagnostic cannot measure images that stopped early."
    )
    rows = []
    for i, step in enumerate(diag["utility"]["adaptive"]["both_ood"], 2):
        v = step["wrong_now"]
        rows.append(
            [
                str(i),
                str(step["n"]),
                str(step["fixed"]),
                str(step["broken"]),
                f"{v['disagreement_auc']:.3f}",
                f"{v['variance_auc']:.3f}" if v["variance_auc"] is not None else "—",
            ]
        )
    table(
        [
            "Patch added",
            "Continued",
            "Corrected",
            "Corrupted",
            "Disagreement AUROC",
            "Variance AUROC",
        ],
        rows,
    )
    step = oracle["steps"]["mj_at_cap"][2]["continued"]
    line(
        f"Among {step['n']} Midjourney images that reached eight patches, {step['wrong']} were missed after three. A fourth patch chosen with labels could rescue {step['possible']}. Uniform random selection would rescue {step['random_fixes']:.1f} in expectation. The agent rescued {step['fixed']} and lost {step['broken']} existing detections."
    )
    line("### Can the first stopping score identify a new source?")
    line(
        "The original policy’s willingness to continue ranked Midjourney above known generators with AUROC 0.814. After matching grid size and absolute center margin in half-logit bins it scored 0.815. **There were zero generated pairs matched on resolution.** Midjourney images were 1024×1024 and eligible known-generator images were 256×256 or 512×512. Coordinates expose this difference to the policy. The signal cannot be attributed to generator novelty. For real photos, the corresponding AUROCs were 0.469 overall and 0.470 after also matching dimensions."
    )
    line("### Policy selection on development validation")
    rows = []
    for k, v in frozen.items():
        r = v["validation"]
        rows.append(
            [
                LABELS[k],
                str(v["epoch"]),
                f"{r['partial_auc']:.5f}",
                f"{r['patches']:.2f}",
                f"{r['score']:.5f}",
            ]
        )
    table(["Policy", "Epoch", "Partial AUROC", "Patches", "Selection score"], rows)
    line(
        "[Methods and reproduction](README.md) · [Metrics](metrics.json) · [Oracle curves](oracle.json) · [Diagnostics](diagnostics.json) · [CPU benchmark](latency.json)"
    )
    (HERE / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
