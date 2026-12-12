"""Archive and visualize the completed branch holdout evaluation; no model fitting."""

from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/branch-pretraining-lr-holdout"
OUT = Path(__file__).resolve().parent
SUITES = ("id", "generator_ood", "real_ood", "both_ood")
RECIPES = ("scratch", "supervised", "masked", "masked_spectral")
LABELS = {
    "scratch": "Scratch",
    "supervised": "Supervised warmup",
    "masked": "Masked reconstruction",
    "masked_spectral": "Masked + spectral",
}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def main():
    finished = json.loads((RUN / "finished.json").read_text())
    report = json.loads((RUN / "report.json").read_text())
    plan = json.loads((RUN / "plan.json").read_text())
    barrier = json.loads((RUN / "thresholds-frozen.json").read_text())
    assert digest(RUN / "report.json") == finished["report_sha256"]
    assert digest(RUN / "plan.json") == report["evaluation_plan_sha256"]
    frozen = datetime.fromisoformat(barrier["frozen_at"])
    artifacts = 0
    for stamp in (RUN / "completed").glob("*.json"):
        saved = json.loads(stamp.read_text())
        for path, checksum in saved["artifacts"].items():
            assert digest(path) == checksum, path
            artifacts += 1
        if stamp.name.endswith("--test.json"):
            assert datetime.fromisoformat(saved["completed_at"]) > frozen
            # Test run directories are created only after the threshold barrier.
            config_path = next(
                Path(path)
                for path in saved["artifacts"]
                if path.endswith("config.yaml")
            )
            assert config_path.stat().st_mtime >= frozen.timestamp()
    calibration_fprs = []
    for model in plan["models"]:
        folder = RUN / model["name"]
        assert digest(model["source_checkpoint"]) == model["checkpoint_sha256"]
        assert digest(folder / "best.pt") == model["checkpoint_sha256"]
        assert (
            digest(folder / "threshold.json")
            == barrier["threshold_sha256"][model["name"]]
        )
        calibration_fprs.append(
            json.loads((folder / "threshold.json").read_text())["calibration_fpr"]
        )
    variants = [f"lr-{lr:g}/{recipe}" for lr in (0.001, 0.0003) for recipe in RECIPES]
    row_labels = [
        f"{LABELS[recipe]}  ({lr:g})" for lr in (0.001, 0.0003) for recipe in RECIPES
    ]
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5.7), sharey=True, constrained_layout=True
    )
    for ax, metric, title, cmap, scale in zip(
        axes,
        ("auroc", "tpr", "fpr"),
        ("AUROC", "Detection rate (%)", "False-positive rate (%)"),
        ("viridis", "Blues", "Oranges"),
        (1, 100, 100),
    ):
        values = np.array(
            [
                [
                    report["aggregate"][suite][v][metric]["mean"] * scale
                    for suite in SUITES
                ]
                for v in variants
            ]
        )
        bounds = (
            (0.5, 1)
            if metric == "auroc"
            else ((0, 100) if metric == "tpr" else (0, max(2, values.max())))
        )
        im = ax.imshow(values, cmap=cmap, vmin=bounds[0], vmax=bounds[1], aspect="auto")
        ax.set_title(title)
        ax.set_xticks(
            range(4), ["ID", "Generator\nshift", "Real-image\nshift", "Both\nshifts"]
        )
        ax.set_yticks(range(len(variants)), row_labels)
        ax.axhline(3.5, color="white", linewidth=2)
        for i in range(len(variants)):
            for j in range(4):
                value = values[i, j]
                level = (value - bounds[0]) / (bounds[1] - bounds[0])
                color = (
                    ("white" if level < 0.45 else "black")
                    if metric == "auroc"
                    else ("white" if level > 0.6 else "black")
                )
                ax.text(
                    j,
                    i,
                    f"{value:.3f}" if metric == "auroc" else f"{value:.1f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9,
                )
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(
        "Branch pretraining holdout evaluation · mean across three seeds\nThresholds fixed at 1% calibration FPR; previously opened benchmark",
        fontsize=13,
    )
    fig.savefig(OUT / "results.png", dpi=180)
    fig.savefig(OUT / "results.svg")
    svg = OUT / "results.svg"
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )
    plt.close(fig)
    for name in (
        "report.json",
        "report.md",
        "plan.json",
        "thresholds-frozen.json",
        "finished.json",
    ):
        shutil.copyfile(RUN / name, OUT / name)
    evidence = {
        "models": len(plan["models"]),
        "completed_inference_passes": len(list((RUN / "completed").glob("*.json"))),
        "verified_inference_artifacts": artifacts,
        "original_checkpoints_unchanged": True,
        "thresholds_frozen_before_test": True,
        "calibration_fpr_range": [min(calibration_fprs), max(calibration_fprs)],
        "frozen_at": barrier["frozen_at"],
        "completed_at": finished["completed_at"],
    }
    (OUT / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))
    for suite in SUITES:
        print(suite)
        for variant in variants:
            metrics = report["aggregate"][suite][variant]
            print(variant, {key: metrics[key] for key in ("auroc", "fpr", "tpr")})


if __name__ == "__main__":
    main()
