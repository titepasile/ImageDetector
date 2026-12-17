# Global guidance for patch attention

**The global scalar gate behaved like a fixed blend.** Its fixed control made identical decisions on every COCO and Midjourney image on all three detectors. A global query reduced partial AUROC relative to a shared query. The local scorer is the strongest candidate for a follow-up at the 50% blend.

The unchanged global vector and the weighted mean of the local vectors are concatenated before the original frozen classifier in every method. Removing global conditioning from a scorer leaves the global branch in final classification.

![Gate distributions and changes from paired controls](comparison.png)

## COCO and Midjourney

Means across three detector seeds on 1,000 COCO photos and 1,000 Midjourney images. Standardized partial AUROC covers 0–5% FPR. Detection and FPR use independently frozen cutoffs at 1% FPR on a separate calibration cohort. The last column counts generated images scoring below 0.01 per 1,000. This measures very low scores on misses. Scores are uncalibrated.

| Weighting method | AUROC | Partial AUROC | Detection | FPR | Log loss | Below 0.01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal mean | 0.96073 | 0.76350 | 66.97% | 3.23% | 0.4232 | 30.3 |
| Original 50/50 | 0.96161 | 0.77163 | 69.07% | 3.33% | 0.4483 | 41.3 |
| Original 100% | 0.95979 | 0.77538 | 70.27% | 3.23% | 0.4861 | 55.7 |
| Agreement rule | 0.96159 | 0.76851 | 68.43% | 3.40% | 0.4347 | 34.7 |
| Learned constant | 0.96112 | 0.77382 | 70.07% | 3.27% | 0.4651 | 48.0 |
| Learned spread gate | 0.96089 | 0.77402 | 70.10% | 3.30% | 0.4682 | 49.7 |
| Global scalar gate | 0.96095 | 0.77422 | 70.10% | 3.30% | 0.4686 | 50.3 |
| Joint scalar gate | 0.96095 | 0.77418 | 70.07% | 3.30% | 0.4686 | 50.0 |

The original 50/50 control uses the frozen content attention scorer from the previous study. Its patch weights already depend on the global vector. The scalar gates change the share of those weights used for the whole image. The agreement rule lowers that share when the local margins disagree.

### Direct global conditioning of individual patch scores

| Weighting method | AUROC | Partial AUROC | Detection | FPR | Log loss | Below 0.01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared query 50% | 0.96224 | 0.77348 | 69.17% | 3.23% | 0.4397 | 38.7 |
| Global query 50% | 0.96126 | 0.76892 | 68.50% | 3.40% | 0.4479 | 38.7 |
| Local scorer 50% | 0.96217 | 0.77450 | 68.90% | 3.20% | 0.4362 | 38.3 |
| Global channel gate 50% | 0.96172 | 0.77323 | 68.77% | 3.13% | 0.4445 | 40.7 |
| Shared query 100% | 0.96127 | 0.77960 | 69.97% | 3.10% | 0.4674 | 52.0 |
| Global query 100% | 0.95941 | 0.77006 | 69.03% | 3.30% | 0.4830 | 52.3 |
| Local scorer 100% | 0.96125 | 0.78190 | 69.33% | 3.10% | 0.4605 | 51.0 |
| Global channel gate 100% | 0.95998 | 0.77874 | 68.97% | 3.07% | 0.4785 | 54.3 |

The global query and global channel gate use the image embedding to score individual patches. Their controls keep the query or channel gate shared across images. At 50%, each scorer mixes its weights with the equal mean. At 100%, it uses its learned weights directly. The local scorer at 100% gave the highest mean partial AUROC, with more very low Midjourney scores than the 50% version.

## Does adaptation itself help?

Each scalar gate is compared with a constant set to that gate’s mean on validation images with a choice of patches, separately per detector. The last two rows compare the 50% versions of the patch scorers. Positive changes favor the named method for AUROC, partial AUROC and detection. For the very low score count, fewer is better.

| Paired comparison | Partial AUROC | AUROC | Detection, pp | Below 0.01 |
| --- | ---: | ---: | ---: | ---: |
| Agreement rule vs matched constant | -0.00343 [-0.00835, +0.00009] | +0.00004 [-0.00061, +0.00062] | -0.73 [-1.23, +0.67] | -7.0 [-11.0, -3.7] |
| Learned spread gate vs matched constant | +0.00013 [-0.00015, +0.00047] | -0.00017 [-0.00028, -0.00007] | +0.00 [-0.20, +0.13] | +1.3 [+0.3, +3.0] |
| Global scalar gate vs matched constant | +0.00009 [-0.00021, +0.00042] | +0.00002 [-0.00003, +0.00007] | +0.00 [-0.10, +0.23] | +0.0 [-1.0, +1.0] |
| Joint scalar gate vs matched constant | +0.00006 [-0.00024, +0.00035] | +0.00003 [-0.00001, +0.00008] | -0.03 [-0.13, +0.23] | +0.0 [-1.0, +1.0] |
| Global query 50% vs Shared query 50% | -0.00456 [-0.00704, -0.00201] | -0.00099 [-0.00148, -0.00058] | -0.67 [-1.27, +1.43] | +0.0 [-2.0, +2.0] |
| Global channel gate 50% vs Local scorer 50% | -0.00127 [-0.00269, +0.00038] | -0.00045 [-0.00071, -0.00019] | -0.13 [-0.67, +1.17] | +2.3 [+0.7, +4.7] |
| Local scorer 50% vs Original 50/50 | +0.00287 [+0.00086, +0.00465] | +0.00056 [+0.00027, +0.00084] | -0.17 [-1.53, +1.27] | -3.0 [-6.0, -0.7] |
| Agreement rule vs Original 50/50 | -0.00312 [-0.00767, +0.00024] | -0.00002 [-0.00062, +0.00051] | -0.63 [-1.17, +0.63] | -6.7 [-10.7, -3.7] |

Intervals are unadjusted 95% paired bootstrap intervals with 1,000 draws. Detection intervals include calibration resampling. They condition on these trained networks. This is exploratory work on previously inspected data with one held-out generator. The 722 reserve images remain unused.

### How much did each gate vary?

| Gate and detector | Fixed validation mean | Test mean | Test p10 / p50 / p90 | Different decisions per 2,000 |
| --- | ---: | ---: | ---: | ---: |
| Agreement rule · 17 | 52.8% | 46.4% | 24.6% / 44.9% / 71.1% | 9 |
| Agreement rule · 29 | 51.1% | 45.2% | 25.2% / 42.8% / 69.0% | 17 |
| Agreement rule · 43 | 53.9% | 46.0% | 26.2% / 44.1% / 69.8% | 15 |
| Learned spread gate · 17 | 96.7% | 97.0% | 95.8% / 96.9% / 98.4% | 0 |
| Learned spread gate · 29 | 92.7% | 92.9% | 92.2% / 92.8% / 93.8% | 0 |
| Learned spread gate · 43 | 64.2% | 64.9% | 63.0% / 64.5% / 67.3% | 0 |
| Global scalar gate · 17 | 99.1% | 99.1% | 99.0% / 99.1% / 99.1% | 0 |
| Global scalar gate · 29 | 94.1% | 94.2% | 91.5% / 95.1% / 95.9% | 0 |
| Global scalar gate · 43 | 68.7% | 68.3% | 65.7% / 68.4% / 70.7% | 0 |
| Joint scalar gate · 17 | 99.0% | 99.0% | 99.0% / 99.1% / 99.1% | 0 |
| Joint scalar gate · 29 | 93.1% | 92.9% | 89.0% / 94.1% / 95.3% | 1 |
| Joint scalar gate · 43 | 69.0% | 68.7% | 66.3% / 68.9% / 70.9% | 0 |

## Robustness

Partial AUROC on COCO and Midjourney. The first three values use initialization 2026. The last three each average over the three detector seeds for one module initialization. No ensemble was used.

| Method | Detector 17 | Detector 29 | Detector 43 | Init 2026 | Init 2027 | Init 2028 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Global scalar gate | 0.76815 | 0.77761 | 0.77690 | 0.77422 | 0.77422 | 0.77419 |
| Joint scalar gate | 0.76815 | 0.77738 | 0.77701 | 0.77418 | 0.77425 | 0.77421 |
| Global query 50% | 0.76118 | 0.77405 | 0.77154 | 0.76892 | 0.77071 | 0.76951 |
| Shared query 50% | 0.76783 | 0.77671 | 0.77591 | 0.77348 | 0.77324 | 0.77359 |
| Global channel gate 50% | 0.76721 | 0.77841 | 0.77406 | 0.77323 | 0.77289 | 0.77284 |
| Local scorer 50% | 0.76912 | 0.77837 | 0.77602 | 0.77450 | 0.77449 | 0.77439 |

## In-domain and mixed suites

The four overlapping suites reuse four cohorts of 1,000 images. The last two columns give overall AUROC for mixed suites.

| Method | ID AUROC | ID partial | ID TPR | ID FPR | Known real / MJ | COCO / known generators |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Agreement rule | 0.99604 | 0.96773 | 96.77% | 1.90% | 0.96870 | 0.99310 |
| Global channel gate 50% | 0.99612 | 0.96822 | 96.77% | 1.87% | 0.96815 | 0.99336 |
| Global query 50% | 0.99609 | 0.96801 | 96.80% | 1.93% | 0.96783 | 0.99321 |
| Global scalar gate | 0.99607 | 0.96790 | 96.97% | 2.07% | 0.96660 | 0.99321 |
| Original 50/50 | 0.99608 | 0.96789 | 96.80% | 1.93% | 0.96803 | 0.99322 |
| Joint scalar gate | 0.99607 | 0.96792 | 96.97% | 2.03% | 0.96661 | 0.99321 |
| Local scorer 50% | 0.99610 | 0.96792 | 96.80% | 1.87% | 0.96856 | 0.99336 |
| Shared query 50% | 0.99610 | 0.96788 | 96.67% | 1.87% | 0.96863 | 0.99328 |

## Live checks

Two CPU threads, batch one, 48 COCO and 48 Midjourney images per detector, randomized method order. All 2,304 timed predictions reproduced the cached selections. Maximum absolute differences were 4.8e-06 for scores and 2.8e-06 for weights. Small latency differences can reflect load.

| Method | Mean ms | Median ms | p90 ms |
| --- | ---: | ---: | ---: |
| Agreement rule | 33.85 | 33.19 | 42.13 |
| Global channel gate 50% | 34.04 | 34.00 | 42.06 |
| Global query 50% | 33.90 | 33.92 | 42.08 |
| Global scalar gate | 34.05 | 33.82 | 42.63 |
| Original 50/50 | 33.76 | 32.41 | 41.77 |
| Joint scalar gate | 33.95 | 33.95 | 42.14 |
| Local scorer 50% | 33.84 | 33.48 | 41.51 |
| Shared query 50% | 33.71 | 32.91 | 42.38 |

[Methods and reproduction](README.md) · [All metrics](metrics.json) · [Gate measurements](gate-behavior.json) · [Calibration](thresholds.json) · [CPU measurements](latency.json)
