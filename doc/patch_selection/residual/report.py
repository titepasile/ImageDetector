"""Render the paired analysis and all blend fractions from aggregate evidence."""

import shutil
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from .evaluate import (
    OUT,
    HERE,
    SEEDS,
    MODES,
    GRID,
    name,
    original_key,
    load,
    locked,
    file_digest,
)

LABEL = {"attention": "Full attention", "content": "Content attention"}
COLORS = {"attention": "#087565", "content": "#b04c18"}


def plot(means):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), dpi=150)
    fig.subplots_adjust(
        left=0.085, right=0.965, wspace=0.23, top=0.778, bottom=0.15, hspace=0.48
    )
    ink = "#18324b"
    fig.text(
        0.036,
        0.929,
        "How much attention should each patch get?",
        fontsize=18,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.036,
        0.876,
        "COCO and Midjourney   /   Mean across three frozen detectors   /   Validation selected 50% for both heads",
        fontsize=10.5,
        color="#405870",
    )
    for i, (ax, (field, title)) in enumerate(
        zip(
            axes.flat,
            [
                ("auroc", "Overall AUROC"),
                ("partial_auc", "Partial AUROC through 5% false positives"),
                ("tpr", "Midjourney detection rate"),
                ("below01", "Midjourney scores below 0.01 per 1,000"),
            ],
        )
    ):
        ax.set_title(title, loc="left", color=ink, weight="bold", fontsize=11.3, pad=10)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dfe8ed")
        ax.tick_params(labelsize=9, labelcolor=ink, length=0, pad=6)
        ax.axvline(50, color="#8a9dac", lw=1.2, linestyle=":")
        ax.set_xlim(-2, 102)
        ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        if field == "tpr":
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        if i >= 2:
            ax.set_xlabel("Share of learned weights", color=ink, fontsize=9.5)
        for mode, marker, style in [("attention", "o", "-"), ("content", "s", "--")]:
            values = [means[name(mode, p)][field] for p in GRID]
            ax.plot(
                GRID,
                values,
                style,
                marker=marker,
                color=COLORS[mode],
                ms=3.8,
                lw=1.9,
                label=LABEL[mode],
            )
            ax.scatter(
                [50],
                [means[name(mode, 50)][field]],
                marker=marker,
                color=COLORS[mode],
                edgecolors="white",
                s=68,
                zorder=4,
            )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower left",
        bbox_to_anchor=(0.023, 0.016),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.51,
        0.042,
        "0% uses the equal mean. 100% uses learned weights alone.",
        color="#405870",
        fontsize=9.5,
    )
    fig.savefig(HERE / "sweep.png", facecolor="white")
    plt.close(fig)


def main():
    selected, gate = locked()
    stamp = load(OUT / "scored.json")
    assert stamp["thresholds"] == file_digest(OUT / "thresholds.json") and stamp[
        "scores"
    ] == file_digest(OUT / "test.npz")
    assert gate["at"] <= stamp["start"] and set(selected.values()) == {50}
    for k in ("plan", "validation", "thresholds", "scored", "metrics"):
        shutil.copyfile(OUT / (k + ".json"), HERE / (k + ".json"))
    data = load(OUT / "metrics.json")
    val = load(OUT / "validation.json")
    primary = data["both_ood"]
    means = primary["means"]
    plot(means)
    text = []

    def line(s):
        text.extend([s, ""])

    def table(headers, rows):
        text.append("| " + " | ".join(headers) + " |")
        text.append("| --- |" + " ---: |" * (len(headers) - 1))
        for row in rows:
            assert len(row) == len(headers)
            text.append("| " + " | ".join(row) + " |")
        text.append("")

    line("# Residual attention over three fixed patches")
    line(
        "**Validation selected a 50/50 blend for both heads.** The full-attention blend kept about two thirds of the partial AUROC gain on COCO and Midjourney and reduced very low Midjourney scores from 60 to 41 per 1,000. Equal averaging still produced the fewest scores below 0.01 and the lowest log loss."
    )
    line(
        "The comparison uses frozen detector seeds 17, 29 and 43 with the existing weights and locations. Each row averages the three detectors on the same images. Each head and blend received a separate 1% FPR cutoff on 1,000 independent calibration photos. These four suites were previously inspected. The 722 reserved images remain unused."
    )
    line("![Results across the complete blend sweep](sweep.png)")
    line("## COCO and Midjourney")
    line(
        "Each suite contains 1,000 photos and 1,000 generated images. Partial AUROC covers 0–5% FPR and is standardized to 0.5 at chance. The last column counts generated images whose detector score was below 0.01. Scores are uncalibrated. This cutoff describes the severity of misses."
    )
    headers = [
        "Pooling",
        "AUROC",
        "Partial AUROC",
        "Detection",
        "FPR",
        "Log loss",
        "Below 0.01",
    ]

    def row(k, r):
        return [
            k,
            f"{r['auroc']:.5f}",
            f"{r['partial_auc']:.5f}",
            f"{r['tpr']:.2%}",
            f"{r['fpr']:.2%}",
            f"{r['logloss']:.4f}",
            f"{r['below01']:.1f}",
        ]

    labels = {
        "equal": "Equal mean",
        "attention_50": "Full 50%",
        "attention_100": "Full 100%",
        "content_50": "Content 50%",
        "content_100": "Content 100%",
    }
    table(headers, [row(v, means[k]) for k, v in labels.items()])
    line(
        "Full attention uses both branches’ embeddings and margins, disagreement, entropy and normalized coordinates. Content attention omits entropy and coordinates from weighting. Patch acquisition is identical. The 50% full blend detected 67.90% using the equal-mean cutoff and 68.63% after separate calibration."
    )
    line("## Paired changes for the 50% blend")
    line(
        "Each row subtracts the stated reference from the selected blend for that head. Intervals use 1,000 paired group bootstrap draws shared across detector seeds. Detection and FPR differences are percentage points and include calibration resampling. Intervals condition on the trained models and selected fraction. They are unadjusted for multiple comparisons."
    )
    for m in MODES:
        rows = []
        for field, label, scale, digits in [
            ("auroc", "AUROC", 1, 5),
            ("partial_auc", "Partial AUROC", 1, 5),
            ("tpr", "Detection", 100, 2),
            ("fpr", "FPR", 100, 2),
            ("below01", "Below 0.01 per 1,000", 1, 1),
            ("logloss", "Log loss", 1, 4),
        ]:
            cells = [label]
            for base in ("equal", name(m, 100)):
                v = primary["comparisons"][name(m, 50) + "-vs-" + base]["estimate"][
                    field
                ]
                x, lo, hi = [
                    scale * f
                    for f in (v["delta"], *v.get("including_calibration", v["ci95"]))
                ]
                cells.append(f"{x:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]")
            rows.append(cells)
        table([LABEL[m], "vs equal mean", "vs 100% learned"], rows)
    line("## Sensitivity to detector and head seed")
    table(
        headers,
        [
            row(f"{s} · {labels[k]}", primary["by_detector"][original_key(s, k)])
            for s in SEEDS
            for k in labels
        ],
    )
    table(
        ["Full attention at 50%", *headers[1:]],
        [
            row(str(seed), means[name(k, 50)])
            for seed, k in [(2026, "attention"), (2027, "repeat1"), (2028, "repeat2")]
        ],
    )
    line("## In-domain and mixed suites")
    table(headers, [row(v, data["id"]["means"][k]) for k, v in labels.items()])
    table(
        ["Pooling", "ID real / Midjourney AUROC", "COCO / ID generated AUROC"],
        [
            [label]
            + [
                f"{data[s]['means'][k]['auroc']:.5f}"
                for s in ("generator_ood", "real_ood")
            ]
            for k, label in labels.items()
        ],
    )
    line("## Complete sweep")
    line(
        "The fraction was locked using development validation. Holdout values here describe the curve. The selection target was 80% of the validation partial AUROC gain over equal averaging. It does not guarantee the same fraction transfers to unseen sources."
    )
    for m in MODES:
        line("### " + LABEL[m])
        table(
            ["Learned share", "Validation partial", *headers[1:]],
            [
                [
                    f"{p}%",
                    f"{val['curves'][m][str(p)]['mean']:.6f}",
                    *row("", means[name(m, p)])[1:],
                ]
                for p in GRID
            ],
        )
    line(
        "[Method and reproduction](README.md) · [Validation](validation.json) · [Thresholds](thresholds.json) · [Detailed measurements](metrics.json)"
    )
    (HERE / "report.md").write_text("\n".join(text))


if __name__ == "__main__":
    main()
