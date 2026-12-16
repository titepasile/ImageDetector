"""Render summary of metrics from analyze.py."""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
manifest = json.loads((OUT / "manifest.json").read_text())
m = json.loads((OUT / "metrics.json").read_text())
labels = {
    "center": "Center",
    "random": "Random",
    "max_entropy": "Highest entropy",
    "min_entropy": "Lowest entropy",
    "max_texture": "Most texture",
    "min_texture": "Least texture",
}
results = m["policy"]
n = manifest["n"]
single = m["candidates"]["1"]
max_diff = max(
    v for d in m["archived_center_max_abs_difference"].values() for v in d.values()
)
fused = results["max_entropy"]["fused"]
tp, fp = fused["tpr"], fused["fpr"]
parts = [f"""# Does the local branch benefit from a more informative patch?

**Highest entropy improved detection at the existing thresholds.** The detection rate changed by {100*tp['delta_vs_center']:+.2f} percentage points (95% paired interval {100*tp['paired_95ci_delta'][0]:+.2f} to {100*tp['paired_95ci_delta'][1]:+.2f}). The false positive rate changed by {100*fp['delta_vs_center']:+.2f} points ({100*fp['paired_95ci_delta'][0]:+.2f} to {100*fp['paired_95ci_delta'][1]:+.2f}). The AUROC differences for both the local and fused heads were too small to establish a ranking advantage. This makes maximum entropy worth checking at a matched false positive rate on independent data before changing the default.

This comparison uses {n:,} development validation images, including {m['samples']['real']} real images and {n-m['samples']['real']:,} generated images from six families. All three previously fitted dual-resolution detectors used the scratch recipe with learning rate 0.0003. Each run used the same 128×128 global view and one 128×128 native RGB patch. Only the location of that patch changed.

## Validation results

Each AUROC is the mean across generator families and then across seeds. Higher is better. The intervals are paired 95% bootstrap intervals for the fused AUROC difference from center. False positive rate (FPR) is the fraction of real images flagged as generated. True positive rate (TPR) is the fraction of generated images detected. Rates use each checkpoint’s existing center-crop threshold.

| Selection | Local AUROC | Fused AUROC | Fused change | 95% interval | FPR | TPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |"""]
for key, r in results.items():
    f = r["fused"]
    lo, hi = f["paired_95ci_delta"]
    interval = f"[{lo:+.5f}, {hi:+.5f}]" if key != "center" else "—"
    delta = f"{f['delta_vs_center']:+.5f}" if key != "center" else "—"
    parts.append(
        f"| {labels[key]} | {r['local']['macro_auroc']:.5f} | {f['macro_auroc']:.5f} | {delta} | {interval} | {f['fpr']['mean']:.2%} | {f['tpr']['mean']:.2%} |"
    )
rows = list(map(json.loads, (OUT / "predictions.jsonl").read_text().splitlines()))
parts.append("""
## What changed at the existing thresholds?

The counts below use the same validation images for every row. A positive decision means the image was classified as generated.

| Seed | Threshold | Center detections | Highest entropy detections | Center false positives | Highest entropy false positives |
| --- | ---: | ---: | ---: | ---: | ---: |""")
for seed, threshold in m["frozen_thresholds"].items():
    counts = [
        sum(
            r["scores"][seed][policy][2] >= threshold
            for r in rows
            if r["label"] == label
        )
        for label in (1, 0)
        for policy in ("center", "max_entropy")
    ]
    parts.append(f"| {seed} | {threshold:.5f} | " + " | ".join(map(str, counts)) + " |")
parts.append("""
## Fused AUROC by checkpoint and generator

Each seed column is a macro average. Each generator column compares that family against the same real images and averages the three seeds.
""")
for group in ["per_seed", "per_generator"]:
    keys = results["center"]["fused"][group]
    parts.append(
        "| Selection | "
        + " | ".join(f"Seed {k}" if group == "per_seed" else k for k in keys)
        + " |"
    )
    parts.append("| --- |" + " ---: |" * len(keys))
    for key, r in results.items():
        parts.append(
            f"| {labels[key]} | "
            + " | ".join(f"{r['fused'][group][k]:.5f}" for k in keys)
            + " |"
        )
    parts.append("")
parts.append(f"""## How patches were chosen

The candidate grid covered the checkpoint’s usual shared square after border trimming. It included the center and up to 24 other locations. Offsets were multiples of eight pixels to keep JPEG block alignment fixed. For {single} images only the center was available on this grid. The random control selected one location uniformly using a hash of the sample ID, with the same choice across seeds.

Shannon entropy uses the histogram of 256 grayscale levels within each patch. Texture is the mean absolute difference between horizontally and vertically adjacent grayscale pixels. A smooth brightness gradient can have high entropy and little texture. Ties favor locations closer to center. Neither selector uses the detector’s predictions or the image labels.

| Selection | Patches moved from center | Mean entropy (bits) | Mean texture |
| --- | ---: | ---: | ---: |""")
for key, r in results.items():
    parts.append(
        f"| {labels[key]} | {r['n_different_from_center']:,} | {r['mean_entropy']:.3f} | {r['mean_texture']:.3f} |"
    )
parts.append(f"""
## Interpretation limits and verification

- The original checkpoints were selected on this same validation split using center crops. These results are exploratory. No model was trained and no calibration or test images were scored.
- Each threshold was previously selected for 1% false positives on a separate real-image calibration set using the center policy. A different selection rule can change both operating rates. The reported rates measure what would happen if the existing thresholds stayed in place.
- The {m['draws']:,} paired bootstrap samples resample real images and each generator family separately. Every validation group occurs once. The intervals condition on the fitted models and the fixed random crop draw. They exclude uncertainty from training, threshold selection, and multiple comparisons.
- Every validation file passed its manifest checksum. All center patches matched the standard preprocessing pixel for pixel. The maximum absolute score difference from archived center predictions was {max_diff:.2g}. The maximum difference between global scores across crops was {m['max_global_difference']:.2g}. All checkpoint and threshold checksums were verified.
- [PatchCraft](https://arxiv.org/abs/2311.12397) studies contrast between rich and poor texture regions. This experiment tests single-patch selection with an existing detector.

## Reproduce

From the repository root, use the existing virtual environment, validation images, checkpoints and archived threshold files. The following commands regenerate the files in this directory.

```bash
PYTHONPATH=. .venv/bin/python outputs/patch-selection-validation/run.py
.venv/bin/python outputs/patch-selection-validation/analyze.py
.venv/bin/python outputs/patch-selection-validation/report.py
```

[Run manifest](manifest.json) · [All metrics](metrics.json) · [Coordinates and predictions](predictions.jsonl)
""")
(OUT / "report.md").write_text("\n".join(parts))
