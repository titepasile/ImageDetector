"""Archive aggregate measurements only and compare gates with their paired controls."""

import shutil
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analyze import check
from .evaluate import (
    OUT,
    HERE,
    SEEDS,
    key,
    load,
    read,
    file_digest,
    write_json,
    settings,
)

LABEL = dict(
    equal="Equal mean",
    half="Original 50/50",
    content="Original 100%",
    agreement="Agreement rule",
    constant="Learned constant",
    spread="Learned spread gate",
    global_gate="Global scalar gate",
    joint="Joint scalar gate",
    query_half="Shared query 50%",
    cross_half="Global query 50%",
    local_half="Local scorer 50%",
    channel_half="Global channel gate 50%",
    query="Shared query 100%",
    cross="Global query 100%",
    local="Local scorer 100%",
    channel="Global channel gate 100%",
)
LABEL["global"] = LABEL.pop("global_gate")
GATES = ("agreement", "spread", "global", "joint")
PAIRS = [(m, "fixed_" + m) for m in GATES] + [
    ("cross_half", "query_half"),
    ("channel_half", "local_half"),
]


def diagnostics(thresholds):
    d = read("test")
    mask = np.isin(d["cohort"], ["real_ood", "generated_ood"])
    raw = dict(np.load(OUT / "test.npz"))
    weights = dict(np.load(OUT / "weights.npz"))
    out = {}
    for seed in SEEDS:
        config = settings(seed)
        for m in GATES:
            a = key(seed, m)
            b = key(seed, "fixed_" + m)
            alpha = weights[a + "-alpha"][mask]
            diff = (raw[a][mask] >= thresholds[a]) != (raw[b][mask] >= thresholds[b])
            out[a] = dict(
                different=int(diff.sum()),
                mean=float(alpha.mean()),
                quantiles=np.quantile(alpha, [0.1, 0.5, 0.9]).tolist(),
                fixed=config["fixed_" + m]["fraction"],
            )
    return out


def plot(comps, diag):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.5), dpi=150)
    fig.subplots_adjust(left=0.09, right=0.964, wspace=0.67, bottom=0.222, top=0.71)
    ink = "#182f48"
    teal = "#007b70"
    orange = "#b14e1e"
    fig.text(
        0.035,
        0.906,
        "Does global context help choose patch weights?",
        fontsize=18,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.035,
        0.833,
        "COCO and Midjourney    /    Same three patches    /    Global and pooled local vectors concatenated in every method",
        fontsize=10.3,
        color="#405c76",
    )
    for ax, title in (
        (left, "How much attention was applied?"),
        (right, "Change in partial AUROC vs control"),
    ):
        ax.set_title(title, color=ink, weight="bold", loc="left", fontsize=12, pad=14)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce5ed")
        ax.tick_params(length=0, labelcolor=ink, labelsize=9, pad=7)
    for j, s in enumerate(SEEDS):
        for i, (m, c) in enumerate((("agreement", orange), ("global", teal))):
            lo, mid, hi = diag[key(s, m)]["quantiles"]
            y = j + (i - 0.5) * 0.31
            left.plot([lo, hi], [y, y], lw=3, color=c)
            left.scatter(
                mid,
                y,
                s=47,
                color=c,
                zorder=3,
                label=("Agreement rule", "Global gate")[i] if j == 0 else None,
            )
    left.set_yticks(range(3), [f"Seed {s}" for s in SEEDS])
    left.set_xticks(np.arange(6) / 5, [f"{i}%" for i in range(0, 101, 20)])
    left.set_xlim(-0.02, 1.035)
    left.set_ylim(2.52, -0.98)
    left.set_xlabel(
        "Learned weight share, median and 10th–90th percentiles", fontsize=9, color=ink
    )
    left.legend(frameon=False, ncol=2, fontsize=9, loc="upper left")
    right.axvline(0, lw=1, color=ink)
    for j, (a, b) in enumerate(PAIRS):
        r = comps[a + "-vs-" + b]["estimate"]["partial_auc"]
        c = orange if a == "agreement" else teal if a == "global" else "#396b99"
        right.plot(r["ci95"], [j, j], lw=2, color=c)
        right.scatter(r["delta"], j, color=c, s=44, zorder=4)
    right.set_yticks(
        range(6),
        [
            "Agreement rule",
            "Spread gate",
            "Global gate",
            "Joint gate",
            "Cross-attention",
            "Channel gate",
        ],
    )
    right.set_ylim(5.6, -0.6)
    right.set_xlim(-0.009, 0.002)
    right.set_xlabel("Paired change with 95% bootstrap interval", color=ink, fontsize=9)
    fig.text(
        0.036,
        0.074,
        "Each scalar gate is compared with its fixed validation average. Cross-attention uses a shared query as its control.",
        size=9.5,
        color="#405c76",
    )
    fig.text(
        0.036,
        0.032,
        "The channel gate is compared with a local scorer. Positive changes favor the dynamic method. Partial AUROC covers 0–5% FPR.",
        size=9.5,
        color="#405c76",
    )
    fig.savefig(HERE / "comparison.png", facecolor="white")
    plt.close(fig)


def main():
    gate = check()
    diag = diagnostics(gate)
    metrics = load(OUT / "metrics.json")
    suites = metrics["suites"]
    both = suites["both_ood"]
    data = both["means"]
    comps = both["comparisons"]
    latency = load(OUT / "latency.json")
    assert latency["scores"] == file_digest(OUT / "test.npz")
    times = latency["methods"]
    for k in (
        "plan",
        "channel-plan",
        "frozen",
        "channels",
        "thresholds",
        "scored",
        "metrics",
        "latency",
    ):
        shutil.copyfile(OUT / (k + ".json"), HERE / (k + ".json"))
    write_json(HERE / "gate-behavior.json", diag)
    plot(comps, diag)
    lines = []

    def line(s):
        lines.extend([s, ""])

    def table(headers, rows):
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| --- |" + " ---: |" * (len(headers) - 1))
        for r in rows:
            assert len(r) == len(headers)
            lines.append("| " + " | ".join(r) + " |")
        lines.append("")

    line("# Global guidance for patch attention")
    line(
        "**The global scalar gate behaved like a fixed blend.** Its fixed control made identical decisions on every COCO and Midjourney image on all three detectors. A global query reduced partial AUROC relative to a shared query. The local scorer is the strongest candidate for a follow-up at the 50% blend."
    )
    line(
        "The unchanged global vector and the weighted mean of the local vectors are concatenated before the original frozen classifier in every method. Removing global conditioning from a scorer leaves the global branch in final classification."
    )
    line("![Gate distributions and changes from paired controls](comparison.png)")
    line("## COCO and Midjourney")
    line(
        "Means across three detector seeds on 1,000 COCO photos and 1,000 Midjourney images. Standardized partial AUROC covers 0–5% FPR. Detection and FPR use independently frozen cutoffs at 1% FPR on a separate calibration cohort. The last column counts generated images scoring below 0.01 per 1,000. This measures very low scores on misses. Scores are uncalibrated."
    )

    def row(k):
        r = data[k]
        return [
            LABEL[k],
            f"{r['auroc']:.5f}",
            f"{r['partial_auc']:.5f}",
            f"{r['tpr']:.2%}",
            f"{r['fpr']:.2%}",
            f"{r['logloss']:.4f}",
            f"{r['below01']:.1f}",
        ]

    headers = [
        "Weighting method",
        "AUROC",
        "Partial AUROC",
        "Detection",
        "FPR",
        "Log loss",
        "Below 0.01",
    ]
    table(
        headers,
        [
            row(k)
            for k in (
                "equal",
                "half",
                "content",
                "agreement",
                "constant",
                "spread",
                "global",
                "joint",
            )
        ],
    )
    line(
        "The original 50/50 control uses the frozen content attention scorer from the previous study. Its patch weights already depend on the global vector. The scalar gates change the share of those weights used for the whole image. The agreement rule lowers that share when the local margins disagree."
    )
    line("### Direct global conditioning of individual patch scores")
    table(
        headers,
        [
            row(k)
            for k in (
                "query_half",
                "cross_half",
                "local_half",
                "channel_half",
                "query",
                "cross",
                "local",
                "channel",
            )
        ],
    )
    line(
        "The global query and global channel gate use the image embedding to score individual patches. Their controls keep the query or channel gate shared across images. At 50%, each scorer mixes its weights with the equal mean. At 100%, it uses its learned weights directly. The local scorer at 100% gave the highest mean partial AUROC, with more very low Midjourney scores than the 50% version."
    )
    line("## Does adaptation itself help?")
    line(
        "Each scalar gate is compared with a constant set to that gate’s mean on validation images with a choice of patches, separately per detector. The last two rows compare the 50% versions of the patch scorers. Positive changes favor the named method for AUROC, partial AUROC and detection. For the very low score count, fewer is better."
    )
    rows = []
    for a, b in PAIRS + [("local_half", "half"), ("agreement", "half")]:
        vals = comps[a + "-vs-" + b]["estimate"]
        title = LABEL[a] + " vs " + LABEL.get(b, "matched constant")
        r = [title]
        for k, digits, scale in [
            ("partial_auc", 5, 1),
            ("auroc", 5, 1),
            ("tpr", 2, 100),
            ("below01", 1, 1),
        ]:
            v = vals[k]
            x, lo, hi = [
                n * scale
                for n in (v["delta"], *v.get("including_calibration", v["ci95"]))
            ]
            r.append(f"{x:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]")
        rows.append(r)
    table(
        ["Paired comparison", "Partial AUROC", "AUROC", "Detection, pp", "Below 0.01"],
        rows,
    )
    line(
        "Intervals are unadjusted 95% paired bootstrap intervals with 1,000 draws. Detection intervals include calibration resampling. They condition on these trained networks. This is exploratory work on previously inspected data with one held-out generator. The 722 reserve images remain unused."
    )
    line("### How much did each gate vary?")
    rows = []
    for m in GATES:
        for s in SEEDS:
            v = diag[key(s, m)]
            rows.append(
                [
                    f"{LABEL[m]} · {s}",
                    f"{v['fixed']:.1%}",
                    f"{v['mean']:.1%}",
                    " / ".join(f"{x:.1%}" for x in v["quantiles"]),
                    str(v["different"]),
                ]
            )
    table(
        [
            "Gate and detector",
            "Fixed validation mean",
            "Test mean",
            "Test p10 / p50 / p90",
            "Different decisions per 2,000",
        ],
        rows,
    )
    line("## Robustness")
    line(
        "Partial AUROC on COCO and Midjourney. The first three values use initialization 2026. The last three each average over the three detector seeds for one module initialization. No ensemble was used."
    )
    rows = []
    for k in (
        "global",
        "joint",
        "cross_half",
        "query_half",
        "channel_half",
        "local_half",
    ):
        base = k.removesuffix("_half")
        suffix = "_half" if k != base else ""
        values = [both["by_detector"][key(s, k)]["partial_auc"] for s in SEEDS]
        values += [
            data[m]["partial_auc"]
            for m in (k, base + "_2027" + suffix, base + "_2028" + suffix)
        ]
        rows.append([LABEL[k]] + [f"{x:.5f}" for x in values])
    table(
        [
            "Method",
            "Detector 17",
            "Detector 29",
            "Detector 43",
            "Init 2026",
            "Init 2027",
            "Init 2028",
        ],
        rows,
    )
    line("## In-domain and mixed suites")
    line(
        "The four overlapping suites reuse four cohorts of 1,000 images. The last two columns give overall AUROC for mixed suites."
    )
    rows = []
    for k in times:
        r = suites["id"]["means"][k]
        rows.append(
            [
                LABEL[k],
                f"{r['auroc']:.5f}",
                f"{r['partial_auc']:.5f}",
                f"{r['tpr']:.2%}",
                f"{r['fpr']:.2%}",
            ]
            + [
                f"{suites[s]['means'][k]['auroc']:.5f}"
                for s in ("generator_ood", "real_ood")
            ]
        )
    table(
        [
            "Method",
            "ID AUROC",
            "ID partial",
            "ID TPR",
            "ID FPR",
            "Known real / MJ",
            "COCO / known generators",
        ],
        rows,
    )
    line("## Live checks")
    line(
        f"Two CPU threads, batch one, 48 COCO and 48 Midjourney images per detector, randomized method order. All {sum(r['n'] for r in times.values()):,} timed predictions reproduced the cached selections. Maximum absolute differences were {max(r['max_score_error'] for r in times.values()):.2g} for scores and {max(r['max_weight_error'] for r in times.values()):.2g} for weights. Small latency differences can reflect load."
    )
    table(
        ["Method", "Mean ms", "Median ms", "p90 ms"],
        [
            [LABEL[k]] + [f"{r[t]:.2f}" for t in ("mean", "median", "p90")]
            for k, r in times.items()
        ],
    )
    line(
        "[Methods and reproduction](README.md) · [All metrics](metrics.json) · [Gate measurements](gate-behavior.json) · [Calibration](thresholds.json) · [CPU measurements](latency.json)"
    )
    (HERE / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
