"""Plot the three trade-offs and archive aggregate results only."""

import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from .evaluate import (
    HERE,
    OUT,
    GRID,
    SEEDS,
    file_digest,
    key,
    load,
    locked,
    name,
    require,
)


def plot(means, selected):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.21, top=0.74, wspace=0.36)
    fig.text(
        0.015,
        0.91,
        "How much weight should the local scorer get?",
        fontsize=17,
        weight="bold",
        color="#16334a",
    )
    fig.text(
        0.015,
        0.838,
        f"COCO and Midjourney   /   Mean over three detectors   /   Validation selected {selected}% (orange)",
        fontsize=11,
        color="#49596b",
    )
    for ax, (metric, title, fmt) in zip(
        axes,
        [
            ("auroc", "Overall AUROC", "%.4f"),
            ("partial_auc", "Partial AUROC to 5% FPR", "%.3f"),
            ("below01", "Below 0.01 per 1,000 Midjourney", "%.0f"),
        ],
        strict=True,
    ):
        values = [means[name("local", p)][metric] for p in GRID]
        ax.set_title(
            title, loc="left", pad=10, fontsize=11, weight="bold", color="#16334a"
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe3e8", linewidth=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#49596b", labelsize=9)
        ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))
        if metric == "auroc":
            ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 4, 5, 10]))
        ax.set_xticks(range(0, 101, 20))
        ax.set_xlabel("Learned weight (%)", labelpad=9, color="#49596b")
        ax.margins(y=0.1)
        ax.plot(GRID, values, marker="o", ms=4, lw=2, color="#007779")
        ax.axvline(selected, ls="--", lw=1.3, color="#d35c1d")
        ax.scatter(
            selected,
            values[GRID.index(selected)],
            s=85,
            color="#d35c1d",
            edgecolor="white",
            zorder=4,
        )
    fig.savefig(HERE / "sweep.png", dpi=160)
    plt.close(fig)


def main():
    selected, _ = locked()
    data = load(OUT / "metrics.json")
    replay = load(OUT / "replay.json")
    require(
        data["record"] == replay["scored"] == file_digest(OUT / "scored.json")
        and replay["candidates"] == file_digest(OUT / "candidates.json")
        and data["selected"] == name("local", selected),
        "Mixed runs",
    )
    result = data["suites"]["both_ood"]
    plot(result["means"], selected)
    curve = load(OUT / "validation.json")["curves"]["local"]
    lines = [
        "# Local scorer measurements",
        "",
        "The validation column uses 2,329 ID images. The remaining columns use COCO and Midjourney. Each entry averages the three detector results. Both partial AUROCs are standardized through 5% FPR.",
        "",
        "| Learned share | Validation partial AUROC | AUROC | Partial AUROC | Detection | FPR | Log loss | Generated below 0.01 per 1,000 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in GRID:
        r = result["means"][name("local", p)]
        label = f"**{p}%**" if p == selected else f"{p}%"
        lines.append(
            f"| {label} | {curve[str(p)]['mean']:.6f} | {r['auroc']:.5f} | {r['partial_auc']:.5f} | {r['tpr']:.2%} | {r['fpr']:.2%} | {r['logloss']:.4f} | {r['below01']:.1f} |"
        )
    lines += [
        "",
        "## Changes relative to controls",
        "",
        f"Each row subtracts the control from the {selected}% local scorer. Intervals are 95% paired bootstrap intervals. Detection and FPR changes use percentage points and include calibration resampling.",
        "",
    ]
    for suite in ("both_ood", "id"):
        lines += [
            "### " + ("COCO and Midjourney" if suite == "both_ood" else "In-domain"),
            "",
            "| Control | AUROC | Partial AUROC | Detection | FPR | Below 0.01 per 1,000 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for baseline, comparison in data["suites"][suite]["comparisons"].items():
            label = {
                "equal": "Equal mean",
                "content_50": "Prior content 50%",
                "local_50": "Local 50%",
                "local_100": "Local 100%",
            }[baseline]
            cells = [label]
            for field, places in [
                ("auroc", 5),
                ("partial_auc", 5),
                ("tpr", 2),
                ("fpr", 2),
                ("below01", 1),
            ]:
                stat = comparison["estimate"][field]
                scale = 100 if field in ("tpr", "fpr") else 1
                center, lo, hi = [
                    f"{v*scale:+.{places}f}"
                    for v in [
                        stat["delta"],
                        *stat.get("including_calibration", stat["ci95"]),
                    ]
                ]
                cells.append(f"{center} [{lo}, {hi}]")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "## Detector results on COCO and Midjourney",
        "",
        "| Seed | Learned share | AUROC | Partial AUROC | Detection | Detection at equal cutoff | FPR | Below 0.01 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in SEEDS:
        for p in sorted({0, 50, selected, 100}):
            r = result["by_detector"][key(s, name("local", p))]
            lines.append(
                f"| {s} | {p}% | {r['auroc']:.5f} | {r['partial_auc']:.5f} | {r['tpr']:.2%} | {r['tpr_fixed']:.2%} | {r['fpr']:.2%} | {r['below01']} |"
            )
    (HERE / "tables.md").write_text("\n".join(lines) + "\n")
    for f in (
        "plan",
        "validation",
        "thresholds",
        "scored",
        "metrics",
        "candidates",
        "replay",
    ):
        shutil.copyfile(OUT / (f + ".json"), HERE / (f + ".json"))


if __name__ == "__main__":
    main()
