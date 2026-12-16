# Does the local branch benefit from a more informative patch?

**Highest entropy improved detection at the existing thresholds.** The detection rate changed by +1.07 percentage points (95% paired interval +0.14 to +1.99). The false positive rate changed by -0.04 points (-0.54 to +0.50). The AUROC differences for both the local and fused heads were too small to establish a ranking advantage. This makes maximum entropy worth checking at a matched false positive rate on independent data before changing the default.

This comparison uses 2,329 development validation images, including 870 real images and 1,459 generated images from six families. All three previously fitted dual-resolution detectors used the scratch recipe with learning rate 0.0003. Each run used the same 128×128 global view and one 128×128 native RGB patch. Only the location of that patch changed.

## Validation results

Each AUROC is the mean across generator families and then across seeds. Higher is better. The intervals are paired 95% bootstrap intervals for the fused AUROC difference from center. False positive rate (FPR) is the fraction of real images flagged as generated. True positive rate (TPR) is the fraction of generated images detected. Rates use each checkpoint’s existing center-crop threshold.

| Selection | Local AUROC | Fused AUROC | Fused change | 95% interval | FPR | TPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Center | 0.99378 | 0.99568 | — | — | 1.46% | 90.59% |
| Random | 0.99062 | 0.99332 | -0.00236 | [-0.00373, -0.00103] | 1.88% | 89.65% |
| Highest entropy | 0.99391 | 0.99550 | -0.00018 | [-0.00133, +0.00092] | 1.42% | 91.66% |
| Lowest entropy | 0.97799 | 0.98712 | -0.00856 | [-0.01170, -0.00600] | 2.91% | 86.68% |
| Most texture | 0.99214 | 0.99445 | -0.00123 | [-0.00274, +0.00016] | 1.99% | 91.02% |
| Least texture | 0.97623 | 0.98643 | -0.00925 | [-0.01194, -0.00679] | 2.87% | 85.45% |

## What changed at the existing thresholds?

The counts below use the same validation images for every row. A positive decision means the image was classified as generated.

| Seed | Threshold | Center detections | Highest entropy detections | Center false positives | Highest entropy false positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17 | 0.73539 | 1355 | 1372 | 14 | 18 |
| 29 | 0.70436 | 1336 | 1352 | 16 | 12 |
| 43 | 0.93931 | 1274 | 1288 | 8 | 7 |

## Fused AUROC by checkpoint and generator

Each seed column is a macro average. Each generator column compares that family against the same real images and averages the three seeds.

| Selection | Seed 17 | Seed 29 | Seed 43 |
| --- | ---: | ---: | ---: |
| Center | 0.99594 | 0.99536 | 0.99574 |
| Random | 0.99305 | 0.99328 | 0.99363 |
| Highest entropy | 0.99498 | 0.99570 | 0.99582 |
| Lowest entropy | 0.98622 | 0.98741 | 0.98772 |
| Most texture | 0.99423 | 0.99439 | 0.99475 |
| Least texture | 0.98549 | 0.98572 | 0.98808 |

| Selection | ADM | BigGAN | GLIDE | SD15 | VQDM | Wukong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Center | 0.98924 | 0.99856 | 0.99885 | 0.99594 | 0.99525 | 0.99625 |
| Random | 0.98436 | 0.99811 | 0.99786 | 0.99304 | 0.99353 | 0.99303 |
| Highest entropy | 0.98809 | 0.99849 | 0.99839 | 0.99684 | 0.99535 | 0.99584 |
| Lowest entropy | 0.97331 | 0.99683 | 0.99526 | 0.98539 | 0.98598 | 0.98594 |
| Most texture | 0.98567 | 0.99811 | 0.99822 | 0.99529 | 0.99397 | 0.99547 |
| Least texture | 0.97084 | 0.99700 | 0.99574 | 0.98312 | 0.98579 | 0.98608 |

## How patches were chosen

The candidate grid covered the checkpoint’s usual shared square after border trimming. It included the center and up to 24 other locations. Offsets were multiples of eight pixels to keep JPEG block alignment fixed. For 244 images only the center was available on this grid. The random control selected one location uniformly using a hash of the sample ID, with the same choice across seeds.

Shannon entropy uses the histogram of 256 grayscale levels within each patch. Texture is the mean absolute difference between horizontally and vertically adjacent grayscale pixels. A smooth brightness gradient can have high entropy and little texture. Ties favor locations closer to center. Neither selector uses the detector’s predictions or the image labels.

| Selection | Patches moved from center | Mean entropy (bits) | Mean texture |
| --- | ---: | ---: | ---: |
| Center | 0 | 6.909 | 10.170 |
| Random | 1,999 | 6.735 | 9.173 |
| Highest entropy | 1,953 | 7.354 | 11.634 |
| Lowest entropy | 2,031 | 5.752 | 6.180 |
| Most texture | 1,921 | 7.145 | 14.048 |
| Least texture | 2,040 | 6.005 | 5.185 |

## Interpretation limits and verification

- The original checkpoints were selected on this same validation split using center crops. These results are exploratory. No model was trained and no calibration or test images were scored.
- Each threshold was previously selected for 1% false positives on a separate real-image calibration set using the center policy. A different selection rule can change both operating rates. The reported rates measure what would happen if the existing thresholds stayed in place.
- The 4,000 paired bootstrap samples resample real images and each generator family separately. Every validation group occurs once. The intervals condition on the fitted models and the fixed random crop draw. They exclude uncertainty from training, threshold selection, and multiple comparisons.
- Every validation file passed its manifest checksum. All center patches matched the standard preprocessing pixel for pixel. The maximum absolute score difference from archived center predictions was 5e-06. The maximum difference between global scores across crops was 1.2e-07. All checkpoint and threshold checksums were verified.
- [PatchCraft](https://arxiv.org/abs/2311.12397) studies contrast between rich and poor texture regions. This experiment tests single-patch selection with an existing detector.

## Reproduce

From the repository root, use the existing virtual environment, validation images, checkpoints and archived threshold files. The following commands regenerate the files in this directory.

```bash
mkdir -p outputs/patch-selection-validation
cp doc/patch_selection/validation/*.py outputs/patch-selection-validation/
PYTHONPATH=. .venv/bin/python outputs/patch-selection-validation/run.py
.venv/bin/python outputs/patch-selection-validation/analyze.py
.venv/bin/python outputs/patch-selection-validation/report.py
```

[Run manifest](manifest.json) · [All metrics](metrics.json) · Per-image results stay in the local run directory.
