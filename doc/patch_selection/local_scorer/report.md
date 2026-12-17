# Local patch scoring with residual pooling

**Validation selected 60% learned weights and 40% equal weights.** I'd keep this as the candidate for a fresh evaluation. On COCO and Midjourney, all three detectors improved their ranking at low FPR. The magnitude of the detection gain depended heavily on the detector seed.

![Overall AUROC peaks near 60%, while partial AUROC and the number of very low generated scores rise with learned weight.](sweep.png)

## What the extra weight buys

Averages over detector seeds 17, 29 and 43. Each detector uses its own scorer and cutoff. Partial AUROC is standardized over 0–5% FPR. The last column counts Midjourney images with a generated score below 0.01 per 1,000. A smaller count means fewer extreme misses. Scores are uncalibrated.

| Pooling | AUROC | Partial AUROC | Detection | FPR | Log loss | Below 0.01 |
|---|---:|---:|---:|---:|---:|---:|
| Equal | 0.96073 | 0.76350 | 66.97% | 3.23% | 0.4232 | 30.3 |
| Prior content scorer 50% | 0.96161 | 0.77163 | 69.07% | 3.33% | 0.4483 | 41.3 |
| Local scorer 50% | 0.96217 | 0.77450 | 68.90% | 3.20% | 0.4362 | 38.3 |
| **Local scorer 60%** | **0.96221** | **0.77638** | **69.17%** | **3.17%** | **0.4402** | **40.7** |
| Local scorer 100% | 0.96125 | 0.78190 | 69.33% | 3.10% | 0.4605 | 51.0 |

- **Compared with equal pooling**, 60% detected 22 more generated images per 1,000 on average. The partial AUROC gain was 0.01289 with a 95% paired interval of 0.00535 to 0.02165. The FPR change was inconclusive. Log loss rose, and an additional 10.3 generated images per 1,000 scored below 0.01.
- **Compared with 50% local weighting**, 60% improved partial AUROC by 0.00188 [0.00072, 0.00324]. The overall AUROC change of 0.00004 and detection change of 0.27 percentage points both had intervals spanning zero. At 50%, about two fewer generated images per 1,000 fell below 0.01.
- **At 100%**, partial AUROC improved further. The detection gain over 60% was just 0.17 percentage points at the chosen operating points, while another 10.3 images per 1,000 fell below 0.01. The value of stronger attention depends on which part of the ROC curve matters and the cost of low-scoring misses.

[All 13 weights, paired intervals and results by seed](tables.md) · [Detailed metrics](metrics.json)

## How consistent was the improvement?

| Detector | Change in partial AUROC vs equal | Newly detected | Newly missed | Net detections per 1,000 | Change in COCO false positives per 1,000 |
|---|---:|---:|---:|---:|---:|
| 17 | +0.01308 | 27 | 17 | +10 | −3 |
| 29 | +0.01239 | 60 | 5 | +55 | +4 |
| 43 | +0.01319 | 15 | 14 | +1 | −3 |

With the equal-pooling cutoffs held fixed, the 60% blend detected 68.57% on average, up from 66.97%. Recalibrating each detector brought the mean to 69.17%. Seed 29 accounts for most of that difference too. Repeating the scorer initialization with the blend fixed gave partial AUROCs of 0.77619 and 0.77614, close to the primary run's 0.77638.

## All four suites

The same four cohorts of 1,000 images are reused in pairs. The calibration target of 1% FPR applies to the independent calibration set. Neither real-image test cohort achieved that rate.

| Real cohort | Generated cohort | Equal AUROC | 60% AUROC | Equal partial AUROC | 60% partial AUROC | 60% detection | 60% FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| ID | ID | 0.99587 | 0.99612 | 0.96644 | 0.96809 | 96.83% | 1.90% |
| ID | Midjourney | 0.96827 | 0.96837 | 0.83077 | 0.83721 | 69.17% | 1.90% |
| COCO | ID | 0.99287 | 0.99342 | 0.93651 | 0.94083 | 96.83% | 3.17% |
| COCO | Midjourney | 0.96073 | 0.96221 | 0.76350 | 0.77638 | 69.17% | 3.17% |

## Selection and uncertainty

The [previous study](../gating/report.md) motivated the choice of scorer. We reused the [residual sweep rule](../residual/README.md) on 2,329 ID validation images. Choose the smallest tested share retaining at least 80% of the full scorer’s gain in mean partial AUROC over equal pooling. At 50% the fraction retained was 79.66%. At 60% it was 89.18%. The small difference from the cutoff makes the precise choice sensitive to the rule. The primary initialization was 2026. Both repeats would independently have selected 60%.

The [plan](plan.json), [validation choice](validation.json) and [cutoffs](thresholds.json) were recorded before [test scoring](scored.json) for this sweep. The four suites have been used in earlier experiments, and only one held-out generator is represented. These are exploratory results. We left the 722 reserved Midjourney images unused.

The 1,000 paired bootstrap draws resampled image groups within class, sharing draws across all methods and detector seeds. Rate intervals also resampled calibration groups. Intervals condition on these trained models and omit adjustment for multiple comparisons or selection of the scorer family.

[Inference instructions and CPU replay](README.md)
