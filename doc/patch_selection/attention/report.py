"""Verify the archived measurements and render the learned pooling study."""

import shutil
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata
from .features import (
    OUT,
    HERE,
    SEEDS,
    SELECTION,
    read,
    load,
    write_json,
    file_digest,
    require,
    detector,
)
from .train import METHODS
from .evaluate import key
from .analyze import check

LABEL = {
    "equal": "Equal mean",
    "static": "Fixed slot weights",
    "content": "Content attention",
    "attention": "Full attention",
    "repeat1": "Full, init 2027",
    "repeat2": "Full, init 2028",
}


def verify_and_summarize(metrics):
    gate = check()
    d = read("test")
    cohort = np.array(d["cohort"])
    raw = dict(np.load(OUT / "test-scores.npz"))
    tail = {}
    for seed in SEEDS:
        detector(seed)
        for name in METHODS:
            k = key(seed, name)
            scores = raw[k]
            w = raw[k + "-weights"]
            np.testing.assert_allclose(w.sum(1), 1, atol=2e-6)
            assert (w[~d["valid"].numpy()] == 0).all()
            a, b = [scores[cohort == g] for g in ("real_ood", "generated_ood")]
            m = metrics["suites"]["both_ood"]["per_seed"][k]
            assert (
                abs((rankdata(np.r_[a, b])[1000:].sum() - 500500) / 1e6 - m["auroc"])
                < 1e-12
            )
            assert (
                m["tpr"] == (b >= gate[k]).mean() and m["fpr"] == (a >= gate[k]).mean()
            )
            tail[k] = dict(
                mj_below_01=int((b < 0.01).sum()),
                mj_below_10=int((b < 0.1).sum()),
                mj_loss=float(-np.log(b.clip(1e-12)).mean()),
                real_loss=float(-np.log((1 - a).clip(1e-12)).mean()),
                mj_q=np.quantile(b, [0.05, 0.1, 0.5, 0.9, 0.95]).tolist(),
            )
    return tail


def plot(ood, tail):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    fig.subplots_adjust(left=0.08, right=0.955, top=0.705, bottom=0.235, wspace=0.36)
    ink = "#173048"
    fig.text(
        0.03,
        0.90,
        "Attention improved low-FPR detection but deepened some misses",
        fontsize=17,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.03,
        0.825,
        "COCO and Midjourney   /   Same three patches per image   /   One row per frozen detector",
        color="#415870",
        size=11,
    )
    for ax, title in [
        (left, "Partial AUROC through 5% FPR"),
        (right, "Midjourney images with score below 0.01"),
    ]:
        ax.set_title(title, loc="left", weight="bold", size=11.5, color=ink, pad=14)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e8ee")
        ax.tick_params(length=0, labelcolor=ink, pad=6, labelsize=9)
        ax.set_yticks(range(3), [f"Seed {i}" for i in SEEDS])
        ax.set_ylim(2.6, -0.65)
    for ax in (left, right):
        for j, seed in enumerate(SEEDS):
            keys = [key(seed, name) for name in ("equal", "attention")]
            x = [
                (
                    ood["per_seed"][k]["partial_auc"]
                    if ax == left
                    else tail[k]["mj_below_01"]
                )
                for k in keys
            ]
            ax.plot(x, [j, j], lw=3, color="#ccd7df", zorder=1)
            for i, (label, col) in enumerate(
                [("Equal mean", "#26689b"), ("Full attention", "#b6501d")]
            ):
                ax.scatter(
                    x[i], j, color=col, s=55, label=label if j == 0 else None, zorder=2
                )
                text = f"{x[i]:.4f}" if ax == left else str(x[i])
                ax.annotate(
                    text,
                    (x[i], j),
                    xytext=(0, -16 if i == 0 else 10),
                    textcoords="offset points",
                    ha="center",
                    color=col,
                    size=9,
                    weight="bold",
                )
    left.set_xlim(0.754, 0.783)
    left.set_xticks([0.755, 0.76, 0.765, 0.77, 0.775, 0.78])
    right.set_xlim(0, max(v["mj_below_01"] for v in tail.values()) + 7)
    left.legend(
        loc="upper left",
        bbox_to_anchor=(-0.16, -0.18),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.515,
        0.058,
        "Counts are per 1,000 images. Higher scores indicate generated images.",
        size=9,
        color="#415870",
    )
    fig.savefig(HERE / "comparison.png", facecolor="white")
    plt.close(fig)


def main():
    metrics = load(OUT / "metrics.json")
    tail = verify_and_summarize(metrics)
    latency = load(OUT / "latency.json")
    assert latency["scores"] == file_digest(OUT / "test-scores.npz")
    t = latency["summary"]
    assert metrics["max_reference_difference"] < 1e-5
    for k in ("plan", "frozen", "thresholds", "scored", "metrics", "latency"):
        shutil.copyfile(OUT / (k + ".json"), HERE / (k + ".json"))
    write_json(HERE / "tails.json", tail)
    suites = metrics["suites"]
    ood = suites["both_ood"]
    plot(ood, tail)
    lines = []

    def line(s):
        lines.extend([s, ""])

    def table(headers, rows):
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| --- |" + " ---: |" * (len(headers) - 1))
        for row in rows:
            assert len(headers) == len(row)
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    line("# Learned attention over three fixed patches")
    line(
        "**Attention improved detection in the low false-positive region on all three detectors.** The primary comparison, overall AUROC, showed no clear gain. Attention also made some Midjourney errors more confident. Keep the equal mean as the general baseline and treat attention as a candidate for low-FPR use."
    )
    line(
        "Each method received exactly the same center, highest remaining entropy and overlap-penalized third patch. All three seed checkpoints stayed frozen. Only the weights for averaging the local vectors changed. This study uses previously inspected suites, one held-out generator and no reserve images."
    )
    line("![Three detector comparisons](comparison.png)")
    line("## COCO and Midjourney")
    line(
        "The table averages separate results across seeds 17, 29 and 43, each on 1,000 COCO photos and 1,000 Midjourney images. Partial AUROC covers 0–5% FPR and is standardized with chance at 0.5. Thresholds were independently set at 1% FPR on 1,000 separate calibration images. Actual test FPR can differ."
    )

    def row(label, m):
        return [
            label,
            f"{m['auroc']:.5f}",
            f"{m['partial_auc']:.5f}",
            f"{m['tpr']:.2%}",
            f"{m['fpr']:.2%}",
            f"{m['balanced_accuracy']:.2%}",
            f"{m['logloss']:.4f}",
        ]

    columns = [
        "AUROC",
        "Partial AUROC",
        "Detection",
        "False positives",
        "Balanced accuracy",
        "Log loss",
    ]
    table(
        ["Pooling", *columns], [row(LABEL[name], ood["mean"][name]) for name in METHODS]
    )
    line(
        "Full attention uses global and local embeddings, both margins, their absolute disagreement, entropy and normalized coordinates. Content attention leaves out entropy and coordinates. Fixed slot weights are learned once per detector. The last two rows repeat full attention with different training seeds. Each row represents one pooling module per detector."
    )
    line("### Paired changes from equal averaging")
    line(
        "Values in brackets are 95% paired bootstrap intervals with shared draws across methods and detectors. Detection and false-positive intervals also resample calibration. Rate changes are percentage points. Only full attention versus equal mean on overall AUROC was primary. Other comparisons are exploratory, without multiple-testing corrections."
    )
    rows = []
    for name in ("attention", "content", "static"):
        r = ood["comparisons"][name + "-vs-equal"]
        vals = []
        for metric in ("auroc", "partial_auc", "tpr", "fpr"):
            v = r[metric]
            scale, digits = (100, 2) if metric in ("tpr", "fpr") else (1, 5)
            x, l, h = [
                scale * a for a in (v["delta"], *v.get("with_calibration", v["ci95"]))
            ]
            vals.append(f"{x:+.{digits}f} [{l:+.{digits}f}, {h:+.{digits}f}]")
        rows.append([LABEL[name], *vals])
    table(["Pooling", "AUROC", "Partial AUROC", "Detection", "False positives"], rows)
    line("### Results by detector")
    table(
        ["Seed and method", *columns],
        [
            row(f"{s} · {LABEL[k]}", ood["per_seed"][key(s, k)])
            for s in SEEDS
            for k in ("equal", "attention", "content")
        ],
    )
    line("### How much came from the threshold?")
    line(
        "Midjourney detections out of 1,000. The middle column applies each equal-mean cutoff to the attention scores, an exploratory check that isolates the score change. Added and lost detections compare the two independently calibrated methods."
    )
    rows = []
    for seed in SEEDS:
        r = metrics["changes"][str(seed)]["generated_ood"]
        rows.append(
            [str(seed)]
            + [
                str(r[k])
                for k in ("equal", "same_threshold", "recalibrated", "added", "removed")
            ]
        )
    table(
        [
            "Detector",
            "Equal",
            "Attention at old cutoff",
            "Attention recalibrated",
            "Added",
            "Lost",
        ],
        rows,
    )
    line(
        "The gain on seed 43 came from the change in cutoff. On seed 29 recalibration reduced the gain. The partial AUROC comparison is independent of this cutoff choice."
    )
    line("### Which mistakes got worse?")
    line(
        "Low scores on generated images are mistakes. The 0.01 boundary is a descriptive check chosen after scoring. Detector scores are uncalibrated. Counts and mean log losses below are averaged across the three detectors."
    )
    rows = []
    for k in METHODS[:4]:
        rows.append(
            [LABEL[k]]
            + [
                f"{np.mean([tail[key(i,k)][field] for i in SEEDS]):.{digits}f}"
                for field, digits in [
                    ("mj_below_01", 1),
                    ("mj_below_10", 1),
                    ("mj_loss", 4),
                    ("real_loss", 4),
                ]
            ]
        )
    table(
        ["Pooling", "MJ below 0.01", "MJ below 0.10", "MJ log loss", "COCO log loss"],
        rows,
    )
    line("### How concentrated were the weights?")
    line(
        "Full attention on Midjourney. Each of the 1,000 images per detector had three distinct patches. Average weights look close to uniform even when individual decisions heavily favor one patch."
    )
    rows = []
    for seed in SEEDS:
        v = metrics["weights"][key(seed, "attention")]["generated_ood"]
        rows.append(
            [str(seed)]
            + [f"{x:.1%}" for x in [*v["mean"], v["high_weight"], v["center_below_10"]]]
        )
    table(
        [
            "Detector",
            "Center",
            "High entropy",
            "Third",
            "Any weight > 50%",
            "Center weight < 10%",
        ],
        rows,
    )
    line("## In-domain and mixed holdouts")
    line(
        "The four suites reuse two real and two generated cohorts. The first four metrics are for the in-domain suite. The last two are AUROCs for the mixed suites."
    )
    rows = []
    for k in METHODS[:4]:
        r = suites["id"]["mean"][k]
        rows.append(
            [
                LABEL[k],
                f"{r['auroc']:.5f}",
                f"{r['partial_auc']:.5f}",
                f"{r['tpr']:.2%}",
                f"{r['fpr']:.2%}",
            ]
            + [
                f"{suites[s]['mean'][k]['auroc']:.5f}"
                for s in ("generator_ood", "real_ood")
            ]
        )
    table(
        [
            "Pooling",
            "ID AUROC",
            "ID partial",
            "ID TPR",
            "ID FPR",
            "Known real / MJ",
            "COCO / known generators",
        ],
        rows,
    )
    line("## Runtime and checks")
    line(
        "Two CPU threads, batch one, 48 COCO and 48 Midjourney images per detector. Timing includes reading the JPEG, computing the grid and entropy, encoding three patches in a batch and fusing. Method and detector order were randomized."
    )
    table(
        ["Pooling", "Predictions", "Mean ms", "Median ms", "p90 ms"],
        [
            [LABEL[k], str(r["n"])]
            + [f"{r[f]:.2f}" for f in ("mean_ms", "median_ms", "p90_ms")]
            for k, r in t.items()
        ],
    )
    line(
        f"All {sum(v['n'] for v in t.values())} timed predictions matched the cached patch coordinates. Maximum score difference was {max(v['max_score_error'] for v in t.values()):.2g}. The equal mean reproduced AUROC and both operating rates from the earlier multipatch study across all four suites and three detectors."
    )
    line(
        "[Methods and reproduction](README.md) · [All measurements](metrics.json) · [Validation histories](frozen.json) · [Score tails](tails.json) · [Timing](latency.json)"
    )
    (HERE / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
