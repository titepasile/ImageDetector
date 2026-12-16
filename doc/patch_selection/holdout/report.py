"""Render a compact summary and paired confidence intervals from metrics.json."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter

OUT = Path("outputs/patch-selection-holdout")
NAMES = {
    "center": "Center",
    "max_entropy": "Highest entropy",
    "min_entropy": "Lowest entropy",
    "center_max": "Center + highest entropy",
    "random": "Random",
    "center_random": "Center + random",
}
SUITES = {
    "id": "In-domain",
    "generator_ood": "Known real / Midjourney",
    "real_ood": "COCO / known generators",
    "both_ood": "COCO / Midjourney",
}


def load(name):
    return json.loads((OUT / name).read_text())


def figure(d):
    methods = ["max_entropy", "min_entropy", "random", "center_max", "center_random"]
    fields = ["auroc", "tpr", "fpr"]
    heads = ["AUROC", "Detection rate", "False positive rate"]
    colors = ["#15537c", "#007f72", "#a44a22"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 5.2), dpi=140)
    fig.subplots_adjust(left=0.211, right=0.975, bottom=0.238, top=0.724, wspace=0.225)
    fig.text(
        0.025,
        0.915,
        "How each crop changes the result on COCO and Midjourney",
        fontsize=18,
        fontweight="bold",
        color="#162b42",
    )
    fig.text(
        0.025,
        0.842,
        "Difference from the center crop   /   1,000 real and 1,000 generated images   /   Mean across three seeds",
        fontsize=11,
        color="#415770",
    )
    for i, (ax, k, title, color) in enumerate(zip(axs, fields, heads, colors)):
        ax.set_title(
            title, fontsize=13, fontweight="bold", loc="left", color=color, pad=12
        )
        ax.set_ylim(4.55, -0.55)
        ax.set_yticks(
            range(len(methods)), [NAMES[m] for m in methods] if i == 0 else []
        )
        ax.tick_params(axis="both", length=0, labelsize=10, pad=8, colors="#203850")
        for side in ax.spines.values():
            side.set_visible(False)
        ax.axvline(0, color="#455669", lw=1.1, ls="--", zorder=1)
        for j, m in enumerate(methods):
            if j % 2 == 0:
                ax.axhspan(j - 0.48, j + 0.48, color="#f0f5f7", zorder=0, lw=0)
            entry = d[m + "_minus_center"][k]
            scale = 1 if i == 0 else 100
            lo, hi = (scale * v for v in entry["ci95"])
            v = entry["delta"] * scale
            ax.plot([lo, hi], [j, j], color=color, lw=2, solid_capstyle="round")
            ax.scatter(
                v, j, s=57, color=color, zorder=3, edgecolor="white", linewidth=0.9
            )
        ax.margins(x=0.08)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))

        def label(x, _, digits=3 if i == 0 else 1):
            return "0" if abs(x) < 1e-10 else f"{x:+.{digits}f}".replace("-", "−")

        ax.xaxis.set_major_formatter(FuncFormatter(label))
        ax.set_xlabel(
            (
                "Higher is better"
                if i == 0
                else (
                    "Percentage points, higher is better"
                    if i == 1
                    else "Percentage points, lower is better"
                )
            ),
            fontsize=9.7,
            color="#415770",
            labelpad=8,
        )
    fig.text(
        0.025,
        0.047,
        "Lines show paired 95% bootstrap intervals. Each method used its own threshold set on the same 1,000 real calibration images.",
        fontsize=10,
        color="#415770",
    )
    fig.savefig(OUT / "results.png", facecolor="white")
    plt.close(fig)


def main():
    metrics, gate, plan = (
        load("metrics.json"),
        load("thresholds-frozen.json"),
        load("plan.json"),
    )
    suites = metrics["suites"]
    figure(suites["both_ood"]["comparisons"])

    def value(s, m, k):
        return suites[s]["mean_and_sd"][m][k]["mean"]

    lines = [
        "# Local patch selection on the Midjourney and COCO holdouts",
        "",
        "**Choose the highest-entropy patch for single-crop inference.** It improved mean fused AUROC over the center crop on all four suites. With the original thresholds, Midjourney detection rose from 53.97% to 57.70% and COCO false positives fell from 2.67% to 2.47%. Lowest entropy reduced AUROC across all four suites.",
        "",
        "**For two crops, average center and highest-entropy features and recalibrate.** On COCO and Midjourney, this raised fused AUROC by 0.0128 over center alone and by 0.0051 over center plus random. It improved AUROC over center on all three seeds. Detection reached 62.10% with new thresholds, compared with 54.50% if the center thresholds were retained. The change in false positives relative to center alone was uncertain.",
        "",
        "Three frozen scratch models trained at learning rate 0.0003 were evaluated with the same global input. Only local patch selection changed. The tables average metrics over seeds 17, 29 and 43. Each model made an independent prediction.",
        "",
        "## COCO and Midjourney",
        "",
        "The primary comparison pairs 1,000 COCO images with 1,000 Midjourney images. The local column uses the auxiliary local classifier. The other columns use the fused detector. Each method and seed received its own threshold using the same calibration set.",
        "",
        "| Patch selection | Local AUROC | Fused AUROC ± seed SD | Detection | False positives | Balanced accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m, name in NAMES.items():
        a = suites["both_ood"]["mean_and_sd"][m]
        lines.append(
            f"| {name} | {a['local_auroc']['mean']:.4f} | {a['auroc']['mean']:.4f} ± {a['auroc']['seed_sd']:.4f} | {a['tpr']['mean']:.2%} | {a['fpr']['mean']:.2%} | {a['balanced_accuracy']['mean']:.2%} |"
        )
    lines += [
        "",
        "![Paired differences from center](results.png)",
        "",
        "### Paired differences on COCO and Midjourney",
        "",
        "Each entry gives the mean change and its 95% interval. Rates are in percentage points. A lower false positive rate is preferable.",
        "",
        "| Comparison | Fused AUROC | Detection | False positives |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in [
        "max_entropy_minus_center",
        "min_entropy_minus_center",
        "center_max_minus_center",
        "center_max_minus_center_random",
        "center_max_minus_max_entropy",
        "random_minus_center",
        "center_random_minus_center",
    ]:
        a, b = key.split("_minus_")
        line = f"| {NAMES[a]} minus {NAMES[b].lower()} |"
        for k in ("auroc", "tpr", "fpr"):
            diff = suites["both_ood"]["comparisons"][key][k]
            scale, digits = (1, 4) if k == "auroc" else (100, 2)
            v, lo, hi = [scale * x for x in (diff["delta"], *diff["ci95"])]
            line += f" {v:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}] |"
        lines.append(line)
    lines += [
        "",
        "## All four suites",
        "",
        "Each suite has 1,000 real and 1,000 generated images. The four suites reuse the same four cohorts, for 4,000 unique test images. Known generators are ADM, BigGAN, GLIDE, SD15, VQDM and Wukong.",
        "",
        "### Fused AUROC",
        "",
        "| Patch selection | " + " | ".join(SUITES.values()) + " |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for m, name in NAMES.items():
        lines.append(
            f"| {name} | "
            + " | ".join(f"{value(s,m,'auroc'):.4f}" for s in SUITES)
            + " |"
        )
    for prefix, section, desc in [
        (
            "",
            "Thresholds calibrated for each method",
            "Every method flagged exactly 10 of the 1,000 separate real calibration images per seed. The test false positive rates can differ from this 1% target.",
        ),
        (
            "original_",
            "Keeping the original center thresholds",
            "This comparison changes the patch policy without changing the original decision threshold for each seed. AUROC is independent of these thresholds.",
        ),
    ]:
        lines += [
            "",
            "### " + section,
            "",
            desc
            + " Each rate depends on a single cohort and therefore repeats across the two suites that use it.",
            "",
            "| Patch selection | Known generator detection | Midjourney detection | In-domain false positives | COCO false positives |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for m, name in NAMES.items():
            lines.append(
                f"| {name} | "
                + " | ".join(
                    f"{value(s,m,prefix+k):.2%}"
                    for s, k in [
                        ("id", "tpr"),
                        ("both_ood", "tpr"),
                        ("id", "fpr"),
                        ("both_ood", "fpr"),
                    ]
                )
                + " |"
            )
    lines += [
        "",
        "### Per-seed results on COCO and Midjourney",
        "",
        "Each cell lists fused AUROC, detection rate and false positive rate with method-specific thresholds.",
        "",
        "| Patch selection | Seed 17 | Seed 29 | Seed 43 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for m, name in NAMES.items():
        lines.append(
            f"| {name} | "
            + " | ".join(
                f"{r['auroc']:.4f} / {r['tpr']:.1%} / {r['fpr']:.1%}"
                for r in suites["both_ood"]["individual"][m].values()
            )
            + " |"
        )
    lines += [
        "",
        "## How the comparison works",
        "",
        "The detector sees the checkpoint’s standard shared square, with two border pixels trimmed when possible. Each candidate is a native 128×128 RGB patch. The same grid used in validation has up to 25 positions, including the center. Offsets in multiples of eight keep JPEG block alignment fixed. A 256-bin grayscale histogram supplies Shannon entropy. Ties favor positions nearer the center. Random controls use a single deterministic draw from the grid per image, shared across seeds.",
        "",
        "For two crops, the detector averages the two projected local feature vectors before fusion. If a selector returns the center again, the same feature is used once. The two-crop random control distinguishes a second view from deliberate high-entropy selection.",
        "",
        "| Cohort | Only one candidate | Highest entropy moved | Lowest entropy moved | Random moved |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for k, name in [
        ("calibration", "Calibration"),
        ("real_id", "In-domain real"),
        ("real_ood", "COCO"),
        ("generated_id", "Known generators"),
        ("generated_ood", "Midjourney"),
    ]:
        c = metrics["cohort_stats"][k]
        lines.append(
            f"| {name} | {c['candidates'].get('1',0)} | "
            + " | ".join(
                str(c["choices"][m]["moved"])
                for m in ["max_entropy", "min_entropy", "random"]
            )
            + " |"
        )
    lines += [
        "",
        "## Verification and scope",
        "",
        f"- All 18 thresholds were frozen at {gate['frozen_at']} before test inference began at {metrics['test']['start']}. All 5,000 images passed checksum verification. The original checkpoints were unchanged.",
        f"- The largest absolute difference from the previous center-crop test scores was {max(metrics['test']['center_max_abs_difference'].values()):.2g}. Cached feature reuse was checked against the model’s forward pass on the first batch of each stage.",
        "- The intervals use 1,000 paired group bootstrap samples stratified by class. Each image has a distinct group. All methods and seeds share the same resamples. The intervals condition on these fitted models, calibration thresholds and random patch draws. They exclude training and calibration uncertainty and are unadjusted for multiple comparisons.",
        "- This benchmark has been evaluated before. Results are exploratory and cover one held-out generator. Image sources, content, resolution and compression history can influence performance.",
        "- Exact matching on codec, JPEG quality, sampling and resolution yielded no matched pairs for COCO and Midjourney. This comparison cannot separate those differences from generator effects.",
        "",
        "[Complete metrics and diagnostic subsets](metrics.json) · [Plan](plan.json) · [Frozen thresholds](thresholds-frozen.json) · [Per-image predictions and crop coordinates](test.jsonl) · [Independent checks](verified.json)",
        "",
        "## Reproduction",
        "",
        "From the repository root with the original manifests, images, checkpoints and archived baseline evaluation available, run the following commands. Completed inference stages are verified and reused.",
        "",
        "```bash",
        "PYTHONPATH=. .venv/bin/python outputs/patch-selection-holdout/run.py",
        "PYTHONPATH=. .venv/bin/python outputs/patch-selection-holdout/analyze.py",
        ".venv/bin/python outputs/patch-selection-holdout/report.py",
        ".venv/bin/python outputs/patch-selection-holdout/verify.py",
        "```",
        "",
    ]
    (OUT / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
