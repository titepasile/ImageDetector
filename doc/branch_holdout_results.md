# Branch pretraining: holdout findings

All 24 validation-selected checkpoints were evaluated on the existing Midjourney/COCO benchmark. Thresholds were fixed on 1,000 separate real calibration images per model before any test scoring. Each threshold produced a calibration FPR of 1%.

These are three-seed averages of individual models, not ensemble predictions. The same 4,000 test images provide four overlapping 2,000-image suites. This benchmark had already been opened in the preceding experiment.

## Main results

| Recipe | LR | ID AUROC | COCO / Midjourney AUROC ± seed SD | COCO FPR | Midjourney TPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.001 | 0.8826 | 0.7887 ± 0.1823 | 1.33% | 23.83% |
| Supervised warmup | 0.001 | 0.7705 | 0.6527 ± 0.0860 | 0.80% | 3.40% |
| Masked reconstruction | 0.001 | 0.9884 | 0.9280 ± 0.0041 | 1.77% | 36.07% |
| Masked + spectral | 0.001 | 0.9872 | 0.9226 ± 0.0085 | 2.03% | 37.87% |
| Scratch | 0.0003 | 0.9928 | 0.9443 ± 0.0103 | 2.67% | 53.97% |
| Supervised warmup | 0.0003 | 0.9923 | 0.9445 ± 0.0113 | 2.27% | 50.90% |
| Masked reconstruction | 0.0003 | 0.9786 | 0.8986 ± 0.0249 | 1.47% | 23.67% |
| Masked + spectral | 0.0003 | 0.9748 | 0.8859 ± 0.0191 | 1.57% | 20.00% |

## Accuracy at the frozen thresholds

Both suites contain 1,000 real and 1,000 generated images, so accuracy equals
balanced accuracy: `(1 - FPR + TPR) / 2`. These are means across the three seeds
at the same calibration-selected thresholds used above, not at a default score
threshold of 0.5 or a threshold optimized on test accuracy.

| Recipe | LR | ID accuracy | COCO / Midjourney accuracy |
| --- | ---: | ---: | ---: |
| Scratch | 0.001 | 71.45% | 61.25% |
| Supervised warmup | 0.001 | 56.90% | 51.30% |
| Masked reconstruction | 0.001 | 87.95% | 67.15% |
| Masked + spectral | 0.001 | 87.35% | 67.92% |
| Scratch | 0.0003 | 93.83% | 75.65% |
| Supervised warmup | 0.0003 | 94.08% | 74.32% |
| Masked reconstruction | 0.0003 | 81.07% | 61.10% |
| Masked + spectral | 0.0003 | 79.52% | 59.22% |

Lower-LR scratch has ID recall 89.60% with 1.93% FPR, versus Midjourney recall
53.97% with 2.67% COCO FPR. AUROC measures ranking across thresholds; a high
AUROC does not guarantee high recall at the strict calibration-selected
operating point. Lowering the threshold would increase recall and false positives.

## Interpretation

**Reducing LR to 0.0003 is the strongest simple intervention in this fixed-budget comparison.** Scratch improves from 0.7887 to 0.9443 combined-holdout AUROC and reduces seed SD from 0.1823 to 0.0103. Supervised warmup at the lower LR reaches 0.9445; its point estimate is effectively tied with lower-LR scratch.

The paired 95% group-bootstrap interval for low-LR supervised warmup minus
low-LR scratch is **[-0.0045, +0.0047] AUROC**: no clear advantage is established.
Low-LR scratch exceeds high-LR scratch by **0.1556 AUROC**, with a conditional
95% interval of **[0.1440, 0.1674]**. It exceeds masked reconstruction at LR 0.001
by **0.0163**, with interval **[0.0088, 0.0236]**. These intervals describe image
sampling uncertainty conditional on the three fitted seeds and thresholds.

Masked reconstruction at LR 0.001 reaches 0.9280 ± 0.0041, substantially improving the unstable high-LR scratch result. Reconstruction is therefore useful under that optimization setting. At LR 0.0003 it reaches 0.8986, below scratch. The spectral-loss addition does not improve mean AUROC over spatial reconstruction at either LR. These results concern the tested objectives, phase lengths, and transfer recipe; they do not establish that pretraining is generally ineffective.

The operating point does not transfer at exactly 1% FPR. Lower-LR scratch detects 53.97% of Midjourney images with 2.67% false positives on COCO. Supervised warmup detects 50.90% at 2.27% COCO FPR. Differences in detection rate must be read alongside the different observed false-positive rates; thresholds were not retuned on COCO.

## Scope and evidence

The full four-suite report, per-seed and per-generator metrics, matched-subset coverage, and bootstrap intervals are archived in [report.json](branch_holdout_results/report.json). [Evaluation protocol](branch_holdout_evaluation.md) documents selection, calibration, and the no-test-before-calibration barrier.

Evaluation finished on **2026-12-12 at 23:45:41 CET**, after 24 calibration and
24 test passes. All **192 inference artifacts** passed checksum verification;
all thresholds were frozen before test scoring; the original training
checkpoints remained unchanged. Independently recomputed point estimates agree
with the final report. [Verification evidence](branch_holdout_results/evidence.json)
and the [reproduction/plotting script](branch_holdout_results/analyze.py) are archived.

![Holdout comparison](branch_holdout_results/results.png)

Existing source/content/resolution/compression confounds remain. A follow-up on an already opened benchmark is not a new untouched-holdout claim. The paired group-bootstrap intervals condition on the fitted models and thresholds, and do not resample calibration uncertainty. Three seeds provide only limited evidence about the frequency of training failures.
