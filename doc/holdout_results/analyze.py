"""Recompute completed holdout metrics and export descriptive result figures.

Reads existing predictions only. Does not fit models, tune thresholds, or score
new images. Run from any directory with the project's Python environment.
"""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/holdout-midjourney-coco"
OUT = RUN / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data/holdout-midjourney-coco"
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".mplconfig"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ["baseline", "dual", "reconstruction", "flow"]
LABELS = ["CNN", "Dual", "+ Reconstruction", "+ Flow"]
COLORS = ["#64748b", "#d97706", "#7c3aed", "#0284c7"]
SEEDS = [17, 29, 43]
SUITES = ["id", "generator_ood", "real_ood", "both_ood"]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    report = json.loads((RUN / "report.json").read_text())
    protocol = json.loads((DATA / "protocol.json").read_text())
    plan = json.loads((RUN / "plan.json").read_text())
    stamps = list((RUN / "completed").glob("*.json"))
    assert len(stamps) == len(plan["commands"]) == 42
    checked = 0
    for stamp in stamps:
        for filename, expected in json.loads(stamp.read_text())["artifacts"].items():
            assert digest(filename) == expected, filename
            checked += 1
    for filename, expected in protocol["manifests"].items():
        assert digest(DATA / filename) == expected, filename
    assert report["protocol_sha256"] == digest(DATA / "protocol.json")
    cohorts = {
        name: {r["sample_id"] for r in read_jsonl(DATA / f"{name}.jsonl")}
        for name in ["real_id", "real_ood", "generated_id", "generated_ood"]
    }
    expected_ids = set.union(*cohorts.values())
    assert len(expected_ids) == 4000
    histories, durations, selected_epochs, thresholds, metadata = {}, {}, {}, {}, {}
    connection = sqlite3.connect(f"file:{ROOT / 'logs/mlflow/mlflow.db'}?mode=ro", uri=True)
    all_start, all_end = [], []
    for run_file in RUN.glob("seed-*/*/run.json"):
        run_id = json.loads(run_file.read_text())["run_id"]
        status, start, end = connection.execute(
            "SELECT status,start_time,end_time FROM runs WHERE run_uuid=?", (run_id,)
        ).fetchone()
        assert status == "FINISHED" and end is not None
        name = str(run_file.parent.relative_to(RUN))
        durations[name] = (end - start) / 60000
        all_start.append(start)
        all_end.append(end)
    for model in MODELS:
        for seed in SEEDS:
            directory = RUN / f"seed-{seed}" / model
            key = f"{model}/seed-{seed}"
            history = read_jsonl(directory / "metrics.jsonl")
            histories[key] = history
            best = max(history, key=lambda r: r["val/macro_generator_auroc"])
            selected_epochs[key] = best["epoch"] + 1
            threshold = json.loads((directory / "threshold.json").read_text())
            assert threshold["checkpoint_sha256"] == digest(directory / "best.pt")
            assert threshold["calibration_manifest_sha256"] == protocol["manifests"]["calibration.jsonl"]
            assert threshold["predictions_sha256"] == digest(directory / "calibration/predictions.jsonl")
            calibration = read_jsonl(directory / "calibration/predictions.jsonl")
            assert len(calibration) == 1000 and all(r["target"] == 0 for r in calibration)
            scores = np.asarray([r["score"] for r in calibration], dtype=float)
            assert threshold["threshold"] == np.nextafter(np.sort(scores)[::-1][10], np.inf)
            assert int(np.sum(scores >= threshold["threshold"])) == 10
            thresholds[key] = threshold["threshold"]
            predictions = read_jsonl(directory / "test/predictions.jsonl")
            assert len(predictions) == 4000 and {r["sample_id"] for r in predictions} == expected_ids
            for suite, names in protocol["suites"].items():
                ids = cohorts[names[0]] | cohorts[names[1]]
                rows = [r for r in predictions if r["sample_id"] in ids]
                labels = np.asarray([r["target"] for r in rows])
                scores = np.asarray([r["score"] for r in rows], dtype=float)
                positive = scores >= threshold["threshold"]
                measured = report["individual"][key][suite]
                assert abs(roc_auc_score(labels, scores) - measured["auroc"]) < 1e-12
                for label, metric in [(0, "fpr"), (1, "tpr")]:
                    assert abs(positive[labels == label].mean() - measured[metric]) < 1e-12
            if model == "flow" and seed == 17:
                for name, ids in cohorts.items():
                    rows = [r for r in predictions if r["sample_id"] in ids]
                    metadata[name] = {
                        "native_resolution": dict(Counter(r["native_resolution"] for r in rows)),
                        "codec_quality_subsampling": dict(Counter("/".join(str(r[k]) for k in ["codec", "jpeg_quality", "jpeg_subsampling"]) for r in rows)),
                        "route": dict(Counter(r["route"] for r in rows)),
                    }
    connection.close()
    changes = {}
    for model in MODELS:
        aggregate = report["aggregate"]
        changes[model] = {
            "generator_shift_auroc": aggregate["generator_ood"][model]["auroc"]["mean"] - aggregate["id"][model]["auroc"]["mean"],
            "real_shift_auroc": aggregate["both_ood"][model]["auroc"]["mean"] - aggregate["generator_ood"][model]["auroc"]["mean"],
            "detector_fit_minutes_mean": float(np.mean([durations[f"seed-{s}/{model}"] for s in SEEDS])),
        }
        if model in ["reconstruction", "flow"]:
            changes[model]["reference_plus_detector_minutes_mean"] = float(np.mean([durations[f"seed-{s}/{model}"] + durations[f"seed-{s}/reference-{model}"] for s in SEEDS]))
    evidence = {
        "report_sha256": digest(RUN / "report.json"),
        "protocol_sha256": digest(DATA / "protocol.json"),
        "verified_completed_artifacts": checked,
        "verified_manifests": len(protocol["manifests"]),
        "recomputed_suite_results": 48,
        "selected_epochs": selected_epochs,
        "thresholds": thresholds,
        "metadata": metadata,
        "changes_and_costs": changes,
        "fit_durations_minutes": durations,
        "best_epoch_10_count": sum(e == 10 for e in selected_epochs.values()),
        "final_report_time_utc": datetime.fromtimestamp((RUN / "report.json").stat().st_mtime, timezone.utc).isoformat(),
        "bootstrap_note": "Existing paired intervals condition on these fitted models and thresholds; they do not estimate training-seed or calibration uncertainty.",
    }
    (OUT / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    ax = axes[0, 0]
    matrix = np.array([[report["aggregate"][s][m]["auroc"]["mean"] for s in SUITES] for m in MODELS])
    ax.imshow(matrix, vmin=0.5, vmax=1, cmap="Blues", aspect="auto")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{matrix[i,j]:.3f}", ha="center", va="center", color="white" if matrix[i,j] > .83 else "#111827")
    ax.set_xticks(range(4), ["Known real\nKnown generators", "Known real\nMidjourney", "COCO\nKnown generators", "COCO\nMidjourney"])
    ax.set_yticks(range(4), LABELS)
    ax.set_title("A. Larger AUROC loss on the held-out generator", loc="left", weight="bold", pad=12)

    ax = axes[0, 1]
    for i, (model, color) in enumerate(zip(MODELS, COLORS)):
        values = [report["individual"][f"{model}/seed-{s}"]["both_ood"]["auroc"] for s in SEEDS]
        ax.plot([min(values), max(values)], [i, i], color=color, lw=2)
        for seed, value in zip(SEEDS, values):
            ax.scatter(value, i, color=color, s=42)
            ax.annotate(str(seed), (value, i), xytext=(0, {17: 9, 29: -16, 43: 23}[seed]), textcoords="offset points", ha="center", fontsize=8)
        ax.scatter(np.mean(values), i, marker="D", color="black", s=25, zorder=5)
    ax.axvline(.5, color="#94a3b8", ls=":")
    ax.set_yticks(range(4), LABELS)
    ax.invert_yaxis()
    ax.set_xlim(.48, .90)
    ax.set_ylim(3.6, -.6)
    ax.set_xlabel("AUROC on COCO + Midjourney; dots labeled by seed")
    ax.set_title("B. Plain dual performance is unstable across seeds", loc="left", weight="bold", pad=12)
    ax.grid(axis="x", alpha=.18)

    ax = axes[1, 0]
    for model, label, color in zip(MODELS, LABELS, COLORS):
        x = [report["individual"][f"{model}/seed-{s}"]["both_ood"]["fpr"] * 100 for s in SEEDS]
        y = [report["individual"][f"{model}/seed-{s}"]["both_ood"]["tpr"] * 100 for s in SEEDS]
        ax.scatter(x, y, color=color, s=35, alpha=.5)
        ax.scatter(np.mean(x), np.mean(y), color=color, marker="D", s=85, edgecolors="white", label=label)
    ax.axvline(1, color="#94a3b8", ls="--", lw=1)
    ax.text(1.03, 34, "1% calibration target", fontsize=8, color="#475569")
    ax.set_xlim(0, 2.4)
    ax.set_ylim(0, 37)
    ax.set_xlabel("COCO photographs falsely flagged (%)")
    ax.set_ylabel("Midjourney images detected (%)")
    ax.set_title("C. Low false positives come with low detection", loc="left", weight="bold", pad=12)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(alpha=.18)

    ax = axes[1, 1]
    for seed, color in zip(SEEDS, ["#0284c7", "#d97706", "#7c3aed"]):
        for model, style in [("dual", "-"), ("flow", "--")]:
            rows = histories[f"{model}/seed-{seed}"]
            ax.plot([r["epoch"] + 1 for r in rows], [r["val/macro_generator_auroc"] for r in rows], color=color, ls=style, label=f"{'Dual' if model == 'dual' else 'Flow'} s{seed}")
    ax.set_xlim(1, 10)
    ax.set_ylim(.5, 1)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Development-validation macro AUROC")
    ax.set_title("D. Seed differences already appear during training", loc="left", weight="bold", pad=12)
    ax.legend(frameon=False, ncol=2, fontsize=8, loc="lower right")
    ax.grid(alpha=.18)
    fig.suptitle("Midjourney / COCO holdout: spectral variants perform best on average", fontsize=16, weight="bold")
    fig.savefig(OUT / "results.png", dpi=180)
    fig.savefig(OUT / "results.svg")
    plt.close(fig)
    print(json.dumps({"verified_artifacts": checked, "recomputed_results": 48, "best_epoch_10_count": evidence["best_epoch_10_count"], "changes_and_costs": changes}, indent=2))


if __name__ == "__main__":
    main()
