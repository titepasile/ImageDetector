# Residual attention over three fixed patches

**Validation selected a 50/50 blend for both heads.** The full-attention blend kept about two thirds of the partial AUROC gain on COCO and Midjourney and reduced very low Midjourney scores from 60 to 41 per 1,000. Equal averaging still produced the fewest scores below 0.01 and the lowest log loss.

The comparison uses frozen detector seeds 17, 29 and 43 with the existing weights and locations. Each row averages the three detectors on the same images. Each head and blend received a separate 1% FPR cutoff on 1,000 independent calibration photos. These four suites were previously inspected. The 722 reserved images remain unused.

![Results across the complete blend sweep](sweep.png)

## COCO and Midjourney

Each suite contains 1,000 photos and 1,000 generated images. Partial AUROC covers 0–5% FPR and is standardized to 0.5 at chance. The last column counts generated images whose detector score was below 0.01. Scores are uncalibrated. This cutoff describes the severity of misses.

| Pooling | AUROC | Partial AUROC | Detection | FPR | Log loss | Below 0.01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal mean | 0.96073 | 0.76350 | 66.97% | 3.23% | 0.4232 | 30.3 |
| Full 50% | 0.96136 | 0.77175 | 68.63% | 3.27% | 0.4513 | 41.0 |
| Full 100% | 0.95909 | 0.77590 | 68.90% | 3.10% | 0.4927 | 60.0 |
| Content 50% | 0.96161 | 0.77163 | 69.07% | 3.33% | 0.4483 | 41.3 |
| Content 100% | 0.95979 | 0.77538 | 70.27% | 3.23% | 0.4861 | 55.7 |

Full attention uses both branches’ embeddings and margins, disagreement, entropy and normalized coordinates. Content attention omits entropy and coordinates from weighting. Patch acquisition is identical. The 50% full blend detected 67.90% using the equal-mean cutoff and 68.63% after separate calibration.

## Paired changes for the 50% blend

Each row subtracts the stated reference from the selected blend for that head. Intervals use 1,000 paired group bootstrap draws shared across detector seeds. Detection and FPR differences are percentage points and include calibration resampling. Intervals condition on the trained models and selected fraction. They are unadjusted for multiple comparisons.

| Full attention | vs equal mean | vs 100% learned |
| --- | ---: | ---: |
| AUROC | +0.00063 [-0.00032, +0.00164] | +0.00227 [+0.00100, +0.00362] |
| Partial AUROC | +0.00826 [+0.00235, +0.01502] | -0.00414 [-0.00822, +0.00029] |
| Detection | +1.67 [-0.20, +3.43] | -0.27 [-2.70, +0.40] |
| FPR | +0.03 [-0.40, +0.30] | +0.17 [-0.23, +0.37] |
| Below 0.01 per 1,000 | +10.7 [+6.7, +15.7] | -19.0 [-25.3, -13.3] |
| Log loss | +0.0281 [+0.0191, +0.0372] | -0.0414 [-0.0510, -0.0322] |

| Content attention | vs equal mean | vs 100% learned |
| --- | ---: | ---: |
| AUROC | +0.00088 [-0.00003, +0.00185] | +0.00182 [+0.00066, +0.00302] |
| Partial AUROC | +0.00814 [+0.00209, +0.01507] | -0.00375 [-0.00758, +0.00081] |
| Detection | +2.10 [-0.10, +3.73] | -1.20 [-2.90, +0.43] |
| FPR | +0.10 [-0.40, +0.30] | +0.10 [-0.33, +0.37] |
| Below 0.01 per 1,000 | +11.0 [+6.7, +15.7] | -14.3 [-19.3, -9.7] |
| Log loss | +0.0250 [+0.0170, +0.0336] | -0.0378 [-0.0467, -0.0297] |

## Sensitivity to detector and head seed

| Pooling | AUROC | Partial AUROC | Detection | FPR | Log loss | Below 0.01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 · Equal mean | 0.95311 | 0.75789 | 66.20% | 3.40% | 0.4712 | 40.0 |
| 17 · Full 50% | 0.95489 | 0.76610 | 66.60% | 3.10% | 0.4938 | 51.0 |
| 17 · Full 100% | 0.95410 | 0.76864 | 67.10% | 2.90% | 0.5263 | 63.0 |
| 17 · Content 50% | 0.95473 | 0.76608 | 66.70% | 3.10% | 0.4967 | 53.0 |
| 17 · Content 100% | 0.95379 | 0.76819 | 66.90% | 2.90% | 0.5320 | 65.0 |
| 29 · Equal mean | 0.96050 | 0.76787 | 68.60% | 3.30% | 0.4480 | 34.0 |
| 29 · Full 50% | 0.96126 | 0.77506 | 72.70% | 3.60% | 0.4509 | 40.0 |
| 29 · Full 100% | 0.95987 | 0.77941 | 71.70% | 3.50% | 0.4682 | 57.0 |
| 29 · Content 50% | 0.96211 | 0.77454 | 73.60% | 3.80% | 0.4372 | 38.0 |
| 29 · Content 100% | 0.96209 | 0.77794 | 76.00% | 3.90% | 0.4380 | 42.0 |
| 43 · Equal mean | 0.96858 | 0.76474 | 66.10% | 3.00% | 0.3505 | 17.0 |
| 43 · Full 50% | 0.96791 | 0.77410 | 66.60% | 3.10% | 0.4092 | 32.0 |
| 43 · Full 100% | 0.96329 | 0.77965 | 67.90% | 2.90% | 0.4838 | 60.0 |
| 43 · Content 50% | 0.96798 | 0.77428 | 66.90% | 3.10% | 0.4109 | 33.0 |
| 43 · Content 100% | 0.96348 | 0.78002 | 67.90% | 2.90% | 0.4883 | 60.0 |

| Full attention at 50% | AUROC | Partial AUROC | Detection | FPR | Log loss | Below 0.01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026 | 0.96136 | 0.77175 | 68.63% | 3.27% | 0.4513 | 41.0 |
| 2027 | 0.96127 | 0.77065 | 68.77% | 3.33% | 0.4515 | 40.3 |
| 2028 | 0.96134 | 0.77096 | 68.73% | 3.30% | 0.4499 | 40.7 |

## In-domain and mixed suites

| Pooling | AUROC | Partial AUROC | Detection | FPR | Log loss | Below 0.01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal mean | 0.99587 | 0.96644 | 96.57% | 1.90% | 0.0745 | 1.3 |
| Full 50% | 0.99608 | 0.96789 | 96.73% | 1.87% | 0.0722 | 2.0 |
| Full 100% | 0.99607 | 0.96798 | 96.80% | 1.90% | 0.0728 | 2.7 |
| Content 50% | 0.99608 | 0.96789 | 96.80% | 1.93% | 0.0725 | 2.0 |
| Content 100% | 0.99605 | 0.96791 | 96.97% | 2.03% | 0.0735 | 2.7 |

| Pooling | ID real / Midjourney AUROC | COCO / ID generated AUROC |
| --- | ---: | ---: |
| Equal mean | 0.96827 | 0.99287 |
| Full 50% | 0.96778 | 0.99325 |
| Full 100% | 0.96431 | 0.99323 |
| Content 50% | 0.96803 | 0.99322 |
| Content 100% | 0.96503 | 0.99319 |

## Complete sweep

The fraction was locked using development validation. Holdout values here describe the curve. The selection target was 80% of the validation partial AUROC gain over equal averaging. It does not guarantee the same fraction transfers to unseen sources.

### Full attention

| Learned share | Validation partial | AUROC | Partial AUROC | Detection | FPR | Log loss | Below 0.01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 0.973423 | 0.96073 | 0.76350 | 66.97% | 3.23% | 0.4232 | 30.3 |
| 10% | 0.973894 | 0.96107 | 0.76544 | 67.20% | 3.30% | 0.4275 | 32.7 |
| 20% | 0.974262 | 0.96125 | 0.76708 | 67.67% | 3.40% | 0.4325 | 34.3 |
| 25% | 0.974324 | 0.96132 | 0.76802 | 67.97% | 3.43% | 0.4353 | 35.0 |
| 30% | 0.974441 | 0.96139 | 0.76901 | 68.23% | 3.40% | 0.4382 | 35.7 |
| 40% | 0.974665 | 0.96144 | 0.77054 | 68.60% | 3.33% | 0.4445 | 39.3 |
| 50% | 0.974859 | 0.96136 | 0.77175 | 68.63% | 3.27% | 0.4513 | 41.0 |
| 60% | 0.975003 | 0.96117 | 0.77298 | 68.77% | 3.23% | 0.4587 | 45.3 |
| 70% | 0.975038 | 0.96088 | 0.77411 | 68.83% | 3.17% | 0.4665 | 48.3 |
| 75% | 0.975059 | 0.96069 | 0.77452 | 68.87% | 3.17% | 0.4706 | 49.3 |
| 80% | 0.975030 | 0.96042 | 0.77497 | 68.83% | 3.13% | 0.4749 | 51.7 |
| 90% | 0.975036 | 0.95983 | 0.77549 | 68.83% | 3.13% | 0.4836 | 56.0 |
| 100% | 0.974977 | 0.95909 | 0.77590 | 68.90% | 3.10% | 0.4927 | 60.0 |

### Content attention

| Learned share | Validation partial | AUROC | Partial AUROC | Detection | FPR | Log loss | Below 0.01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 0.973423 | 0.96073 | 0.76350 | 66.97% | 3.23% | 0.4232 | 30.3 |
| 10% | 0.973843 | 0.96110 | 0.76542 | 67.10% | 3.30% | 0.4269 | 32.3 |
| 20% | 0.974187 | 0.96135 | 0.76691 | 67.50% | 3.37% | 0.4314 | 33.3 |
| 25% | 0.974265 | 0.96144 | 0.76789 | 67.83% | 3.37% | 0.4338 | 35.3 |
| 30% | 0.974340 | 0.96152 | 0.76879 | 68.03% | 3.37% | 0.4365 | 35.7 |
| 40% | 0.974506 | 0.96163 | 0.77041 | 68.43% | 3.30% | 0.4421 | 39.0 |
| 50% | 0.974630 | 0.96161 | 0.77163 | 69.07% | 3.33% | 0.4483 | 41.3 |
| 60% | 0.974803 | 0.96147 | 0.77253 | 69.47% | 3.33% | 0.4549 | 44.0 |
| 70% | 0.974817 | 0.96120 | 0.77345 | 69.50% | 3.30% | 0.4621 | 46.7 |
| 75% | 0.974828 | 0.96107 | 0.77391 | 69.43% | 3.23% | 0.4658 | 48.3 |
| 80% | 0.974849 | 0.96088 | 0.77436 | 69.83% | 3.23% | 0.4697 | 49.3 |
| 90% | 0.974857 | 0.96039 | 0.77490 | 70.13% | 3.27% | 0.4777 | 52.3 |
| 100% | 0.974836 | 0.95979 | 0.77538 | 70.27% | 3.23% | 0.4861 | 55.7 |

[Method and reproduction](README.md) · [Validation](validation.json) · [Thresholds](thresholds.json) · [Detailed measurements](metrics.json)
