# Local patch selection on the Midjourney and COCO holdouts

**Choose the highest-entropy patch for single-crop inference.** It improved mean fused AUROC over the center crop on all four suites. With the original thresholds, Midjourney detection rose from 53.97% to 57.70% and COCO false positives fell from 2.67% to 2.47%. Lowest entropy reduced AUROC across all four suites.

**For two crops, average center and highest-entropy features and recalibrate.** On COCO and Midjourney, this raised fused AUROC by 0.0128 over center alone and by 0.0051 over center plus random. It improved AUROC over center on all three seeds. Detection reached 62.10% with new thresholds, compared with 54.50% if the center thresholds were retained. The change in false positives relative to center alone was uncertain.

Three frozen scratch models trained at learning rate 0.0003 were evaluated with the same global input. Only local patch selection changed. The tables average metrics over seeds 17, 29 and 43. Each model made an independent prediction.

## COCO and Midjourney

The primary comparison pairs 1,000 COCO images with 1,000 Midjourney images. The local column uses the auxiliary local classifier. The other columns use the fused detector. Each method and seed received its own threshold using the same calibration set.

| Patch selection | Local AUROC | Fused AUROC ± seed SD | Detection | False positives | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Center | 0.9504 | 0.9443 ± 0.0103 | 53.97% | 2.67% | 75.65% |
| Highest entropy | 0.9575 | 0.9523 ± 0.0079 | 60.27% | 2.40% | 78.93% |
| Lowest entropy | 0.9205 | 0.9037 ± 0.0128 | 20.77% | 2.07% | 59.35% |
| Center + highest entropy | 0.9634 | 0.9571 ± 0.0075 | 62.10% | 2.83% | 79.63% |
| Random | 0.9461 | 0.9349 ± 0.0095 | 40.80% | 2.27% | 69.27% |
| Center + random | 0.9609 | 0.9520 ± 0.0088 | 52.03% | 2.27% | 74.88% |

![Paired differences from center](results.png)

### Paired differences on COCO and Midjourney

Each entry gives the mean change and its 95% interval. Rates are in percentage points. A lower false positive rate is preferable.

| Comparison | Fused AUROC | Detection | False positives |
| --- | ---: | ---: | ---: |
| Highest entropy minus center | +0.0080 [+0.0021, +0.0140] | +6.30 [+4.13, +8.27] | -0.27 [-0.90, +0.40] |
| Lowest entropy minus center | -0.0406 [-0.0509, -0.0305] | -33.20 [-35.84, -30.73] | -0.60 [-1.33, +0.13] |
| Center + highest entropy minus center | +0.0128 [+0.0095, +0.0162] | +8.13 [+6.70, +9.67] | +0.17 [-0.20, +0.53] |
| Center + highest entropy minus center + random | +0.0051 [+0.0017, +0.0087] | +10.07 [+8.53, +11.70] | +0.57 [+0.10, +1.07] |
| Center + highest entropy minus highest entropy | +0.0048 [+0.0019, +0.0080] | +1.83 [+0.30, +3.40] | +0.43 [-0.03, +0.90] |
| Random minus center | -0.0094 [-0.0170, -0.0017] | -13.17 [-15.80, -10.70] | -0.40 [-1.07, +0.33] |
| Center + random minus center | +0.0077 [+0.0041, +0.0115] | -1.93 [-3.30, -0.60] | -0.40 [-0.90, +0.07] |

## All four suites

Each suite has 1,000 real and 1,000 generated images. The four suites reuse the same four cohorts, for 4,000 unique test images. Known generators are ADM, BigGAN, GLIDE, SD15, VQDM and Wukong.

### Fused AUROC

| Patch selection | In-domain | Known real / Midjourney | COCO / known generators | COCO / Midjourney |
| --- | ---: | ---: | ---: | ---: |
| Center | 0.9928 | 0.9528 | 0.9885 | 0.9443 |
| Highest entropy | 0.9945 | 0.9581 | 0.9923 | 0.9523 |
| Lowest entropy | 0.9863 | 0.9286 | 0.9791 | 0.9037 |
| Center + highest entropy | 0.9953 | 0.9649 | 0.9923 | 0.9571 |
| Random | 0.9926 | 0.9454 | 0.9882 | 0.9349 |
| Center + random | 0.9948 | 0.9615 | 0.9909 | 0.9520 |

### Thresholds calibrated for each method

Every method flagged exactly 10 of the 1,000 separate real calibration images per seed. The test false positive rates can differ from this 1% target. Each rate depends on a single cohort and therefore repeats across the two suites that use it.

| Patch selection | Known generator detection | Midjourney detection | In-domain false positives | COCO false positives |
| --- | ---: | ---: | ---: | ---: |
| Center | 89.60% | 53.97% | 1.93% | 2.67% |
| Highest entropy | 93.53% | 60.27% | 1.77% | 2.40% |
| Lowest entropy | 78.50% | 20.77% | 1.13% | 2.07% |
| Center + highest entropy | 95.00% | 62.10% | 1.63% | 2.83% |
| Random | 86.73% | 40.80% | 1.40% | 2.27% |
| Center + random | 91.47% | 52.03% | 1.67% | 2.27% |

### Keeping the original center thresholds

This comparison changes the patch policy without changing the original decision threshold for each seed. AUROC is independent of these thresholds. Each rate depends on a single cohort and therefore repeats across the two suites that use it.

| Patch selection | Known generator detection | Midjourney detection | In-domain false positives | COCO false positives |
| --- | ---: | ---: | ---: | ---: |
| Center | 89.60% | 53.97% | 1.93% | 2.67% |
| Highest entropy | 92.23% | 57.70% | 1.63% | 2.47% |
| Lowest entropy | 87.40% | 38.27% | 2.63% | 4.40% |
| Center + highest entropy | 91.77% | 54.50% | 1.20% | 2.17% |
| Random | 89.80% | 49.63% | 1.97% | 3.03% |
| Center + random | 90.83% | 50.90% | 1.60% | 2.20% |

### Per-seed results on COCO and Midjourney

Each cell lists fused AUROC, detection rate and false positive rate with method-specific thresholds.

| Patch selection | Seed 17 | Seed 29 | Seed 43 |
| --- | ---: | ---: | ---: |
| Center | 0.9334 / 59.5% / 3.2% | 0.9458 / 58.7% / 2.8% | 0.9537 / 43.7% / 2.0% |
| Highest entropy | 0.9439 / 61.2% / 2.5% | 0.9536 / 65.7% / 2.8% | 0.9595 / 53.9% / 1.9% |
| Lowest entropy | 0.8892 / 18.4% / 2.0% | 0.9088 / 27.1% / 2.8% | 0.9132 / 16.8% / 1.4% |
| Center + highest entropy | 0.9492 / 64.1% / 3.3% | 0.9579 / 64.1% / 2.5% | 0.9643 / 58.1% / 2.7% |
| Random | 0.9244 / 40.8% / 2.2% | 0.9373 / 39.3% / 2.1% | 0.9430 / 42.3% / 2.5% |
| Center + random | 0.9426 / 51.6% / 2.5% | 0.9533 / 59.4% / 2.7% | 0.9601 / 45.1% / 1.6% |

## How the comparison works

The detector sees the checkpoint’s standard shared square, with two border pixels trimmed when possible. Each candidate is a native 128×128 RGB patch. The same grid used in validation has up to 25 positions, including the center. Offsets in multiples of eight keep JPEG block alignment fixed. A 256-bin grayscale histogram supplies Shannon entropy. Ties favor positions nearer the center. Random controls use a single deterministic draw from the grid per image, shared across seeds.

For two crops, the detector averages the two projected local feature vectors before fusion. If a selector returns the center again, the same feature is used once. The two-crop random control distinguishes a second view from deliberate high-entropy selection.

| Cohort | Only one candidate | Highest entropy moved | Lowest entropy moved | Random moved |
| --- | ---: | ---: | ---: | ---: |
| Calibration | 0 | 926 | 983 | 957 |
| In-domain real | 0 | 937 | 973 | 971 |
| COCO | 0 | 931 | 982 | 961 |
| Known generators | 167 | 773 | 810 | 801 |
| Midjourney | 0 | 851 | 985 | 950 |

## Verification and scope

- All 18 thresholds were frozen at 2026-12-16T19:53:36.765232+00:00 before test inference began at 2026-12-16T19:53:37.018527+00:00. All 5,000 images passed checksum verification. The original checkpoints were unchanged.
- The largest absolute difference from the previous center-crop test scores was 4.9e-06. Cached feature reuse was checked against the model’s forward pass on the first batch of each stage.
- The intervals use 1,000 paired group bootstrap samples stratified by class. Each image has a distinct group. All methods and seeds share the same resamples. The intervals condition on these fitted models, calibration thresholds and random patch draws. They exclude training and calibration uncertainty and are unadjusted for multiple comparisons.
- This benchmark has been evaluated before. Results are exploratory and cover one held-out generator. Image sources, content, resolution and compression history can influence performance.
- Exact matching on codec, JPEG quality, sampling and resolution yielded no matched pairs for COCO and Midjourney. This comparison cannot separate those differences from generator effects.

[Complete metrics and diagnostic subsets](metrics.json) · [Plan](plan.json) · [Frozen thresholds](thresholds-frozen.json) · [Independent checks](verified.json)

## Reproduction

From the repository root with the original manifests, images, checkpoints and archived baseline evaluation available, run the following commands. Completed inference stages are verified and reused.

```bash
mkdir -p outputs/patch-selection-holdout
cp doc/patch_selection/holdout/*.py outputs/patch-selection-holdout/
PYTHONPATH=. .venv/bin/python outputs/patch-selection-holdout/run.py
PYTHONPATH=. .venv/bin/python outputs/patch-selection-holdout/analyze.py
.venv/bin/python outputs/patch-selection-holdout/report.py
.venv/bin/python outputs/patch-selection-holdout/verify.py
```
