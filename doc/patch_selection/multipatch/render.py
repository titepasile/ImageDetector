"""Generate the aggregate tables and figure from the local multipatch evaluation."""

from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np

OUT = Path("outputs/patch-diversity-holdout")
HERE = Path(__file__).resolve().parent
NAMES = {
    "center": "Center",
    "high": "Highest entropy",
    "center_high": "Center + highest (previous)",
    "center_best": "Center + best distinct",
    "center_best_random": "Center + best + random",
    "center_top_2": "Center + top two",
    "center_diverse_2": "Center + best + spaced",
    "center_diverse_3": "Center + best + two spaced",
    "all": "Full grid",
}
NS = (2, 3, 4, 8)
for n in NS:
    for prefix, label in (("top", "Top"), ("diverse", "Spaced"), ("random", "Random")):
        NAMES[f"{prefix}_{n}"] = f"{label} {n}"
SUITES = ("id", "generator_ood", "real_ood", "both_ood")


def read(name):
    return json.loads((OUT / name).read_text())


def make_plot(result, save):
    table = result["suites"]["both_ood"]["summary"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), dpi=140)
    fig.subplots_adjust(
        top=0.775, left=0.083, right=0.975, bottom=0.119, hspace=0.52, wspace=0.235
    )
    fig.text(
        0.035,
        0.938,
        "Local patch selection on COCO and Midjourney",
        size=19,
        weight="bold",
        color="#152e46",
    )
    fig.text(
        0.035,
        0.889,
        "Three frozen detectors    /    1,000 images per class    /    Separate thresholds at 1% calibration FPR",
        size=11,
        color="#425974",
    )
    for ax, field, title in zip(
        axes.flat,
        ["auroc", "tpr", "fpr", "overlap"],
        [
            "Fused AUROC",
            "Midjourney detection",
            "COCO false positives",
            "Mean pairwise patch overlap",
        ],
    ):
        if field != "overlap":
            ax.axhline(
                table["center_high"][field]["mean"],
                ls="--",
                lw=1.6,
                color="#788594",
                label="Center + highest (previous)",
                zorder=1,
            )
        for prefix, color, marker, label in [
            ("top", "#1565ab", "o", "Highest entropy"),
            ("diverse", "#008065", "D", "With overlap penalty"),
            ("random", "#c16719", "s", "Random"),
        ]:
            values = []
            for n in NS:
                m = f"{prefix}_{n}"
                if field == "overlap":
                    values.append(
                        np.mean(
                            [
                                result["statistics"][c][m]["mean_overlap"]
                                for c in ("real_ood", "generated_ood")
                            ]
                        )
                    )
                else:
                    values.append(table[m][field]["mean"])
            ax.plot(
                NS,
                values,
                color=color,
                marker=marker,
                lw=2.3,
                ms=7,
                mec="white",
                mew=0.9,
                label=label,
                zorder=3,
            )
        ax.set_title(title, loc="left", pad=10, size=13, color="#18364e", weight="bold")
        ax.set_xticks(NS)
        ax.tick_params(labelsize=10, colors="#364f68", length=0, pad=6)
        ax.set_xlabel("Number of local patches", color="#364f68", labelpad=6)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 3, 4, 5, 10]))
        if field != "auroc":
            ax.yaxis.set_major_formatter(
                PercentFormatter(1, decimals=1 if field == "fpr" else 0)
            )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e7ec")
        ax.spines[:].set_visible(False)
        ax.margins(x=0.08, y=0.17)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles[1:] + handles[:1],
        labels[1:] + labels[:1],
        ncol=4,
        loc="upper left",
        bbox_to_anchor=(0.024, 0.866),
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.035,
        0.025,
        "Each point averages the three seeds. The grid has up to 25 native patches. The global view stays fixed.",
        size=10,
        color="#425974",
    )
    fig.savefig(save, facecolor="white")
    plt.close(fig)


def main():
    result = read("metrics.json")
    plan = read("plan.json")
    gate = read("thresholds-frozen.json")
    d = result["suites"]["both_ood"]

    def val(m, k, s="both_ood"):
        return result["suites"][s]["summary"][m][k]["mean"]

    def pair(x, factor=1, digits=5):
        return "[" + ", ".join(f"{factor*v:+.{digits}f}" for v in x) + "]"

    def pp(x):
        return f"{100*x:+.2f}"

    make_plot(result, HERE / "results.png")
    lines = [
        "# Multipatch holdout results",
        "",
        "**Three deliberately chosen patches came close to the best ranking.** Center, the best remaining patch and an overlap-penalized third patch reached 0.96073 AUROC. Eight patches with the same penalty ranked first on all four suites, but the COCO and Midjourney advantage over this triple was only 0.00048. The paired interval includes zero.",
        "",
        "**The choice of third patch mattered.** A random third patch changed AUROC by only +0.00006 relative to the same two starting patches. Choosing the next highest entropy instead gave 0.96050 AUROC with 2.77% false positives. Applying the overlap penalty to that third selection gave 66.97% detection with 3.23% false positives. The small AUROC difference between those triples is uncertain.",
        "",
        "**Overlap fell substantially.** For the two top-ranked patches the penalty reduced average shared area from 12.4% to 1.6%. The AUROC change was +0.00031. All six planned AUROC comparisons include zero after adjustment. Treat the promising three-patch variants as exploratory.",
        "",
        "The primary comparison pairs 1,000 COCO photos with 1,000 Midjourney images. All results average three frozen scratch detectors trained at learning rate 0.0003. Each seed uses its own threshold for each method. The threshold targets 1% false positives on a separate calibration set of 1,000 real images.",
        "",
        "![Patch count and overlap](results.png)",
        "",
        "## COCO and Midjourney",
        "",
        "The previous center plus highest method uses one patch if the center ranks first. Best distinct always takes the highest-ranked remaining patch. Spaced selection subtracts the largest fraction of patch area shared with any previous selection from entropy in bits. The full grid averages all distinct candidates.",
        "",
        "| Selection | Fused AUROC ± seed SD | Local AUROC | Detection | False positives | Accuracy | Pair overlap |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m, name in NAMES.items():
        v = d["summary"][m]
        stats = [result["statistics"][c][m] for c in ("real_ood", "generated_ood")]
        amt = sum(x["images_with_pairs"] for x in stats)
        overlap = sum((x["mean_overlap"] or 0) * x["images_with_pairs"] for x in stats)
        common = f"{overlap/amt:.1%}" if amt else "—"
        lines.append(
            f"| {name} | {val(m,'auroc'):.5f} ± {v['auroc']['seed_sd']:.4f} | {val(m,'local_auroc'):.4f} | {val(m,'tpr'):.2%} | {val(m,'fpr'):.2%} | {val(m,'balanced_accuracy'):.2%} | {common} |"
        )
    lines += [
        "",
        "Accuracy equals balanced accuracy on these balanced suites. Pair overlap first averages all distinct pairs within an image, then averages images with at least two patches.",
        "",
        "## Planned comparisons",
        "",
        "Changes use the first method minus the second. The AUROC intervals use paired 95% bootstraps and a separate Bonferroni adjustment across the six planned contrasts. Rate changes are in percentage points.",
        "",
        "| Comparison | AUROC change | 95% interval | Adjusted interval | Detection | False positives |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a, b in plan["primary_contrasts"]:
        x = d["contrasts"][a + "-vs-" + b]
        v = x["auroc"]
        lines.append(
            f"| {NAMES[a]} vs {NAMES[b]} | {v['change']:+.5f} | {pair(v['ci'])} | {pair(v['bonferroni_ci'])} | {pp(x['tpr']['change'])} | {pp(x['fpr']['change'])} |"
        )
    lines += [
        "",
        "## Additional comparisons on COCO and Midjourney",
        "",
        "These exploratory 95% intervals are unadjusted. Rate intervals include resampling the calibration set as well as the test images. Units for rate changes are percentage points.",
        "",
        "| Comparison | AUROC change and interval | Detection change and interval | False positive change and interval |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in (
        "center_top_2-vs-center_best_random",
        "center_diverse_2-vs-center_best_random",
        "center_diverse_2-vs-center_top_2",
        "center_diverse_2-vs-center_high",
        "center_diverse_3-vs-center_diverse_2",
        "diverse_8-vs-center_diverse_2",
        "diverse_8-vs-top_8",
        "all-vs-diverse_8",
    ):
        a, b = key.split("-vs-")
        x = d["contrasts"][key]
        auc = x["auroc"]
        changes = [f"{auc['change']:+.5f} {pair(auc['ci'])}"]
        for field in ("tpr", "fpr"):
            changes.append(
                f"{pp(x[field]['change'])} {pair(x[field]['including_calibration_ci'],100,2)}"
            )
        lines.append(f"| {NAMES[a]} vs {NAMES[b]} | " + " | ".join(changes) + " |")
    lines += [
        "",
        "## All four suites",
        "",
        "Fused AUROC for each pairing of real and generated cohorts. The suites overlap and contain 4,000 unique images in total.",
        "",
        "| Selection | In-domain | In-domain real / Midjourney | COCO / known generators | COCO / Midjourney |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for m, name in NAMES.items():
        lines.append(
            f"| {name} | "
            + " | ".join(f"{val(m,'auroc',s):.5f}" for s in SUITES)
            + " |"
        )
    lines += [
        "",
        "## COCO and Midjourney by training seed",
        "",
        "Each entry lists fused AUROC, detection rate and false positive rate.",
        "",
        "| Selection | Seed 17 | Seed 29 | Seed 43 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for m, name in NAMES.items():
        lines.append(
            f"| {name} | "
            + " | ".join(
                f"{r['auroc']:.4f} / {r['tpr']:.1%} / {r['fpr']:.1%}"
                for r in d["by_seed"][m].values()
            )
            + " |"
        )
    lines += [
        "",
        "## Sensitivity to calibration",
        "",
        "Changes in percentage points relative to the previous center plus highest method. The first interval holds the cutoffs fixed. The second also resamples the real calibration images and recomputes the cutoffs. All intervals in this table are paired, unadjusted 95% intervals.",
        "",
        "| Selection | Detection change | Fixed | With calibration | False positive change | Fixed | With calibration |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m, name in NAMES.items():
        if m == "center_high":
            continue
        delta = d["contrasts"][m + "-vs-center_high"]
        cols = []
        for k in ("tpr", "fpr"):
            x = delta[k]
            cols.extend(
                [
                    pp(x["change"]),
                    pair(x["ci"], 100, 2),
                    pair(x["including_calibration_ci"], 100, 2),
                ]
            )
        lines.append(f"| {name} | " + " | ".join(cols) + " |")
    lines += [
        "",
        "## Operating rates by cohort",
        "",
        "The last two columns show a secondary check that keeps the original **single center** threshold for each seed. Other columns use separate calibration for every method.",
        "",
        "| Selection | Known generator detection | Midjourney detection | In-domain false positives | COCO false positives | Original Midjourney detection | Original COCO false positives |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m, name in NAMES.items():
        lines.append(
            f"| {name} | {val(m,'tpr','id'):.2%} | {val(m,'tpr'):.2%} | {val(m,'fpr','id'):.2%} | {val(m,'fpr'):.2%} | {val(m,'original_tpr'):.2%} | {val(m,'original_fpr'):.2%} |"
        )
    lines += [
        "",
        "## Scope and checks",
        "",
        f"- All {len(NAMES)*3} thresholds were frozen at {gate['frozen_at']} before test inference started at {read('test-complete.json')['start']}.",
        f"- Of the 1,000 known-generator images, {result['candidates']['generated_id'].get('1',0)} offered only one grid position. Methods use all available positions when a request exceeds the grid size.",
        "- The model averages projected local features before fusion. The global image, normalization and trained weights stay fixed. The same candidates and random draws are used across all three seeds.",
        "- The intervals use 1,000 paired group bootstrap samples per suite, stratified by class. Every image has its own group. Seed and random draw uncertainty are outside these intervals. The adjusted intervals have coarse tail resolution with this resample count.",
        "- The benchmark was previously opened and includes one held-out generator. Source, compression, resolution and content differences remain. More patches increase local encoding cost. This run reused features across methods and did not benchmark deployment latency.",
        "",
        "See [the method and reproduction notes](README.md) for the scripts and artifacts.",
        "",
    ]
    (HERE / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
