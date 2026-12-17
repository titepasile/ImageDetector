# Residual patch attention

[Report](report.md) · [Sweep](sweep.png) · [Plan](plan.json) · [Validation](validation.json) · [Cutoffs](thresholds.json) · [Scoring record](scored.json) · [All metrics](metrics.json)

This evaluation reuses the frozen [attention modules](../attention/README.md),
detectors and patch locations. No training or new encoding is required.
Detector seeds are 17, 29 and 43. The main full and content heads use
initialization 2026. Two full-attention repeats use 2027 and 2028.
Full attention includes entropy and normalized coordinates. Both heads see
the patch and global embeddings, classification margins and their absolute
difference. The same center, high entropy and overlap-penalized locations
are used for every comparison.

## Blending

For each valid patch i, the final weight is (1 − α)/n + α wᵢ, where n
counts the valid selections and wᵢ is the original softmax attention weight.
Padding receives zero. The weighted mean of projected local features goes
through the unchanged nonlinear fusion head alongside the global vector.
At α = 0.5 and n = 3, every patch gets at least 1/6 and at most 2/3.
Single-location scores are invariant. All scored endpoints reproduce
the original attention study exactly.

## Selection and measurement

1. Sweep 13 fractions from zero to one, including quarters and every
   tenth. Calculate standardized partial AUROC through 5% FPR on all
   2,329 development validation images. First score each detector
   separately and then average the three results.
2. Pick the smallest α achieving 80% of each variant’s validation gain
   from equal averaging to unblended attention. Pick zero if the gain
   is nonpositive. The rule favors limited concentration. The 80% target
   is an experimental choice. Both heads selected 0.5. Use the full
   head’s choice unchanged for its initialization repeats.
3. Independently calibrate every configuration to 10 false positives
   on the same 1,000 real calibration images. Freeze choices and
   thresholds before computing the new test scores. The equal endpoint
   is shared. The two repeats are checked at 50% and 100%. This gives
   29 configurations per detector and 87 frozen cutoffs.
4. Evaluate four previously opened, overlapping suites from four cohorts
   of 1,000 images. The 722 unused Midjourney images remain outside the
   experiment. All reported means average separate detector metrics.
   Per-image predictions stay local.

The primary question is whether the selected full blend improves partial
AUROC over the equal mean and reduces the number of generated scores below
0.01 relative to unblended attention on COCO and Midjourney. The latter is a
descriptive measure of low-scoring misses from the earlier study. It is
distinct from the classification cutoff. Detector scores are uncalibrated.

The paired bootstrap uses 1,000 draws of unique image groups with replacement
within each class, shared across detectors and pooling methods. Reported
detection and FPR intervals also resample calibration. Estimates are
conditional on these trained models, selected fractions and generator.
The metrics file includes rates using each detector’s unchanged equal-mean
cutoff, transitions between classifications, and additional counts below 0.10.

## Reproduction

Run from the repository root in the project environment after completing
the [attention study](../attention/README.md). The CPU scripts read its
frozen weights, features, and original endpoint scores. Separate output
files are written to `outputs/patch-residual/`. Use an empty directory
for a fresh run. The report script archives the aggregate evidence here.

```bash
.venv/bin/python -m unittest doc.patch_selection.residual.test_residual
.venv/bin/python -m doc.patch_selection.residual.evaluate
.venv/bin/python -m doc.patch_selection.residual.analyze
.venv/bin/python -m doc.patch_selection.residual.report
```
