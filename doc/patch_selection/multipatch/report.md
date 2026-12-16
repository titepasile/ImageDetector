# Multipatch holdout results

**Three deliberately chosen patches came close to the best ranking.** Center, the best remaining patch and an overlap-penalized third patch reached 0.96073 AUROC. Eight patches with the same penalty ranked first on all four suites, but the COCO and Midjourney advantage over this triple was only 0.00048. The paired interval includes zero.

**The choice of third patch mattered.** A random third patch changed AUROC by only +0.00006 relative to the same two starting patches. Choosing the next highest entropy instead gave 0.96050 AUROC with 2.77% false positives. Applying the overlap penalty to that third selection gave 66.97% detection with 3.23% false positives. The small AUROC difference between those triples is uncertain.

**Overlap fell substantially.** For the two top-ranked patches the penalty reduced average shared area from 12.4% to 1.6%. The AUROC change was +0.00031. All six planned AUROC comparisons include zero after adjustment. Treat the promising three-patch variants as exploratory.

The primary comparison pairs 1,000 COCO photos with 1,000 Midjourney images. All results average three frozen scratch detectors trained at learning rate 0.0003. Each seed uses its own threshold for each method. The threshold targets 1% false positives on a separate calibration set of 1,000 real images.

![Patch count and overlap](results.png)

## COCO and Midjourney

The previous center plus highest method uses one patch if the center ranks first. Best distinct always takes the highest-ranked remaining patch. Spaced selection subtracts the largest fraction of patch area shared with any previous selection from entropy in bits. The full grid averages all distinct candidates.

| Selection | Fused AUROC ± seed SD | Local AUROC | Detection | False positives | Accuracy | Pair overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Center | 0.94430 ± 0.0103 | 0.9504 | 53.97% | 2.67% | 75.65% | — |
| Highest entropy | 0.95233 ± 0.0079 | 0.9575 | 60.27% | 2.40% | 78.93% | — |
| Center + highest (previous) | 0.95714 ± 0.0075 | 0.9634 | 62.10% | 2.83% | 79.63% | 7.3% |
| Center + best distinct | 0.95797 ± 0.0078 | 0.9644 | 62.23% | 2.67% | 79.78% | 7.5% |
| Center + best + random | 0.95803 ± 0.0088 | 0.9653 | 60.77% | 2.83% | 78.97% | 5.6% |
| Center + top two | 0.96050 ± 0.0076 | 0.9671 | 62.77% | 2.77% | 80.00% | 9.0% |
| Center + best + spaced | 0.96073 ± 0.0077 | 0.9673 | 66.97% | 3.23% | 81.87% | 3.9% |
| Center + best + two spaced | 0.96054 ± 0.0077 | 0.9672 | 65.90% | 3.20% | 81.35% | 3.8% |
| Full grid | 0.95953 ± 0.0079 | 0.9700 | 56.50% | 2.50% | 77.00% | 4.3% |
| Top 2 | 0.95847 ± 0.0075 | 0.9640 | 62.70% | 2.80% | 79.95% | 12.4% |
| Spaced 2 | 0.95878 ± 0.0077 | 0.9648 | 64.60% | 3.10% | 80.75% | 1.6% |
| Random 2 | 0.94471 ± 0.0124 | 0.9555 | 47.87% | 2.30% | 72.78% | 4.4% |
| Top 3 | 0.95888 ± 0.0076 | 0.9653 | 63.53% | 3.03% | 80.25% | 10.5% |
| Spaced 3 | 0.95886 ± 0.0080 | 0.9654 | 65.93% | 3.20% | 81.37% | 2.8% |
| Random 3 | 0.94896 ± 0.0106 | 0.9597 | 50.93% | 2.53% | 74.20% | 4.4% |
| Top 4 | 0.95988 ± 0.0077 | 0.9663 | 64.23% | 3.07% | 80.58% | 9.6% |
| Spaced 4 | 0.95940 ± 0.0081 | 0.9660 | 62.60% | 2.70% | 79.95% | 3.8% |
| Random 4 | 0.95371 ± 0.0098 | 0.9639 | 52.57% | 2.37% | 75.10% | 4.3% |
| Top 8 | 0.96101 ± 0.0077 | 0.9678 | 66.77% | 3.20% | 81.78% | 7.3% |
| Spaced 8 | 0.96121 ± 0.0079 | 0.9682 | 64.47% | 2.90% | 80.78% | 5.6% |
| Random 8 | 0.95750 ± 0.0085 | 0.9676 | 54.90% | 2.33% | 76.28% | 4.2% |

Accuracy equals balanced accuracy on these balanced suites. Pair overlap first averages all distinct pairs within an image, then averages images with at least two patches.

## Planned comparisons

Changes use the first method minus the second. The AUROC intervals use paired 95% bootstraps and a separate Bonferroni adjustment across the six planned contrasts. Rate changes are in percentage points.

| Comparison | AUROC change | 95% interval | Adjusted interval | Detection | False positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Top 2 vs Center + highest (previous) | +0.00133 | [-0.00151, +0.00420] | [-0.00261, +0.00511] | +0.60 | -0.03 |
| Spaced 2 vs Top 2 | +0.00031 | [-0.00076, +0.00154] | [-0.00125, +0.00189] | +1.90 | +0.30 |
| Center + best + random vs Center + best distinct | +0.00006 | [-0.00169, +0.00181] | [-0.00244, +0.00238] | -1.47 | +0.17 |
| Spaced 3 vs Spaced 2 | +0.00009 | [-0.00179, +0.00185] | [-0.00231, +0.00225] | +1.33 | +0.10 |
| Spaced 4 vs Spaced 3 | +0.00053 | [-0.00063, +0.00179] | [-0.00096, +0.00205] | -3.33 | -0.50 |
| Spaced 8 vs Spaced 4 | +0.00181 | [+0.00036, +0.00333] | [-0.00003, +0.00383] | +1.87 | +0.20 |

## Additional comparisons on COCO and Midjourney

These exploratory 95% intervals are unadjusted. Rate intervals include resampling the calibration set as well as the test images. Units for rate changes are percentage points.

| Comparison | AUROC change and interval | Detection change and interval | False positive change and interval |
| --- | ---: | ---: | ---: |
| Center + top two vs Center + best + random | +0.00247 [+0.00054, +0.00438] | +2.00 [-2.77, +7.17] | -0.07 [-0.47, +0.73] |
| Center + best + spaced vs Center + best + random | +0.00270 [+0.00083, +0.00457] | +6.20 [+0.76, +11.54] | +0.40 [-0.10, +1.17] |
| Center + best + spaced vs Center + top two | +0.00023 [-0.00044, +0.00096] | +4.20 [+0.67, +7.87] | +0.47 [+0.00, +0.93] |
| Center + best + spaced vs Center + highest (previous) | +0.00359 [+0.00150, +0.00577] | +4.87 [-0.37, +9.41] | +0.40 [-0.43, +0.97] |
| Center + best + two spaced vs Center + best + spaced | -0.00019 [-0.00142, +0.00098] | -1.07 [-3.43, +2.43] | -0.03 [-0.57, +0.53] |
| Spaced 8 vs Center + best + spaced | +0.00048 [-0.00157, +0.00238] | -2.50 [-6.33, +1.23] | -0.33 [-0.97, +0.13] |
| Spaced 8 vs Top 8 | +0.00020 [-0.00029, +0.00074] | -2.30 [-5.17, +1.60] | -0.30 [-0.67, +0.13] |
| Full grid vs Spaced 8 | -0.00168 [-0.00381, +0.00042] | -7.97 [-11.37, -0.40] | -0.40 [-1.00, +0.30] |

## All four suites

Fused AUROC for each pairing of real and generated cohorts. The suites overlap and contain 4,000 unique images in total.

| Selection | In-domain | In-domain real / Midjourney | COCO / known generators | COCO / Midjourney |
| --- | ---: | ---: | ---: | ---: |
| Center | 0.99283 | 0.95278 | 0.98852 | 0.94430 |
| Highest entropy | 0.99452 | 0.95806 | 0.99233 | 0.95233 |
| Center + highest (previous) | 0.99529 | 0.96488 | 0.99232 | 0.95714 |
| Center + best distinct | 0.99540 | 0.96543 | 0.99252 | 0.95797 |
| Center + best + random | 0.99573 | 0.96648 | 0.99269 | 0.95803 |
| Center + top two | 0.99577 | 0.96814 | 0.99273 | 0.96050 |
| Center + best + spaced | 0.99587 | 0.96827 | 0.99287 | 0.96073 |
| Center + best + two spaced | 0.99592 | 0.96833 | 0.99299 | 0.96054 |
| Full grid | 0.99600 | 0.96827 | 0.99286 | 0.95953 |
| Top 2 | 0.99548 | 0.96532 | 0.99257 | 0.95847 |
| Spaced 2 | 0.99557 | 0.96594 | 0.99279 | 0.95878 |
| Random 2 | 0.99451 | 0.95472 | 0.99054 | 0.94471 |
| Top 3 | 0.99560 | 0.96539 | 0.99283 | 0.95888 |
| Spaced 3 | 0.99577 | 0.96634 | 0.99281 | 0.95886 |
| Random 3 | 0.99539 | 0.96011 | 0.99152 | 0.94896 |
| Top 4 | 0.99584 | 0.96632 | 0.99302 | 0.95988 |
| Spaced 4 | 0.99589 | 0.96685 | 0.99295 | 0.95940 |
| Random 4 | 0.99566 | 0.96328 | 0.99219 | 0.95371 |
| Top 8 | 0.99604 | 0.96777 | 0.99314 | 0.96101 |
| Spaced 8 | 0.99612 | 0.96858 | 0.99320 | 0.96121 |
| Random 8 | 0.99595 | 0.96673 | 0.99267 | 0.95750 |

## COCO and Midjourney by training seed

Each entry lists fused AUROC, detection rate and false positive rate.

| Selection | Seed 17 | Seed 29 | Seed 43 |
| --- | ---: | ---: | ---: |
| Center | 0.9334 / 59.5% / 3.2% | 0.9458 / 58.7% / 2.8% | 0.9537 / 43.7% / 2.0% |
| Highest entropy | 0.9439 / 61.2% / 2.5% | 0.9536 / 65.7% / 2.8% | 0.9595 / 53.9% / 1.9% |
| Center + highest (previous) | 0.9492 / 64.1% / 3.3% | 0.9579 / 64.1% / 2.5% | 0.9643 / 58.1% / 2.7% |
| Center + best distinct | 0.9499 / 62.4% / 2.6% | 0.9586 / 66.3% / 2.9% | 0.9654 / 58.0% / 2.5% |
| Center + best + random | 0.9487 / 65.6% / 3.2% | 0.9590 / 66.1% / 2.9% | 0.9663 / 50.6% / 2.4% |
| Center + top two | 0.9530 / 65.9% / 3.2% | 0.9605 / 64.5% / 2.7% | 0.9681 / 57.9% / 2.4% |
| Center + best + spaced | 0.9531 / 66.2% / 3.4% | 0.9605 / 68.6% / 3.3% | 0.9686 / 66.1% / 3.0% |
| Center + best + two spaced | 0.9528 / 64.6% / 3.2% | 0.9607 / 68.6% / 3.2% | 0.9682 / 64.5% / 3.2% |
| Full grid | 0.9512 / 57.7% / 2.8% | 0.9603 / 62.6% / 2.7% | 0.9671 / 49.2% / 2.0% |
| Top 2 | 0.9512 / 62.2% / 2.7% | 0.9581 / 67.2% / 3.2% | 0.9662 / 58.7% / 2.5% |
| Spaced 2 | 0.9511 / 64.8% / 3.4% | 0.9588 / 66.5% / 3.1% | 0.9665 / 62.5% / 2.8% |
| Random 2 | 0.9314 / 46.7% / 2.8% | 0.9470 / 55.2% / 2.7% | 0.9558 / 41.7% / 1.4% |
| Top 3 | 0.9513 / 66.0% / 3.3% | 0.9589 / 64.6% / 3.1% | 0.9665 / 60.0% / 2.7% |
| Spaced 3 | 0.9507 / 67.4% / 3.5% | 0.9592 / 65.1% / 3.0% | 0.9667 / 65.3% / 3.1% |
| Random 3 | 0.9379 / 47.0% / 2.8% | 0.9499 / 54.1% / 2.8% | 0.9590 / 51.7% / 2.0% |
| Top 4 | 0.9526 / 67.0% / 3.3% | 0.9591 / 64.1% / 2.9% | 0.9679 / 61.6% / 3.0% |
| Spaced 4 | 0.9514 / 61.9% / 2.8% | 0.9591 / 63.0% / 2.4% | 0.9676 / 62.9% / 2.9% |
| Random 4 | 0.9433 / 47.0% / 2.5% | 0.9553 / 59.1% / 2.5% | 0.9626 / 51.6% / 2.1% |
| Top 8 | 0.9537 / 61.7% / 2.8% | 0.9603 / 72.4% / 3.6% | 0.9690 / 66.2% / 3.2% |
| Spaced 8 | 0.9536 / 61.7% / 2.7% | 0.9607 / 65.7% / 2.9% | 0.9694 / 66.0% / 3.1% |
| Random 8 | 0.9485 / 53.7% / 2.5% | 0.9588 / 61.6% / 2.7% | 0.9652 / 49.4% / 1.8% |

## Sensitivity to calibration

Changes in percentage points relative to the previous center plus highest method. The first interval holds the cutoffs fixed. The second also resamples the real calibration images and recomputes the cutoffs. All intervals in this table are paired, unadjusted 95% intervals.

| Selection | Detection change | Fixed | With calibration | False positive change | Fixed | With calibration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Center | -8.13 | [-9.67, -6.70] | [-17.80, -2.47] | -0.17 | [-0.53, +0.20] | [-1.47, +0.43] |
| Highest entropy | -1.83 | [-3.40, -0.30] | [-6.97, +3.13] | -0.43 | [-0.90, +0.03] | [-1.27, +0.47] |
| Center + best distinct | +0.13 | [-0.57, +0.80] | [-2.67, +3.23] | -0.17 | [-0.43, +0.07] | [-0.57, +0.23] |
| Center + best + random | -1.33 | [-2.50, -0.20] | [-6.97, +3.67] | -0.00 | [-0.33, +0.30] | [-0.97, +0.43] |
| Center + top two | +0.67 | [-0.47, +1.77] | [-3.43, +4.57] | -0.07 | [-0.37, +0.20] | [-0.83, +0.47] |
| Center + best + spaced | +4.87 | [+3.57, +6.07] | [-0.37, +9.41] | +0.40 | [+0.03, +0.77] | [-0.43, +0.97] |
| Center + best + two spaced | +3.80 | [+2.50, +5.13] | [-1.13, +9.03] | +0.37 | [-0.07, +0.83] | [-0.53, +1.03] |
| Full grid | -5.60 | [-7.27, -3.90] | [-11.83, +3.24] | -0.33 | [-0.87, +0.17] | [-1.53, +0.57] |
| Top 2 | +0.60 | [-0.83, +2.07] | [-4.97, +4.73] | -0.03 | [-0.43, +0.43] | [-1.00, +0.53] |
| Spaced 2 | +2.50 | [+1.03, +3.97] | [-3.13, +8.10] | +0.27 | [-0.17, +0.70] | [-0.77, +0.97] |
| Random 2 | -14.23 | [-16.40, -12.20] | [-23.37, -6.76] | -0.53 | [-1.10, +0.00] | [-2.00, +0.27] |
| Top 3 | +1.43 | [+0.07, +2.90] | [-4.44, +5.64] | +0.20 | [-0.20, +0.60] | [-0.77, +0.80] |
| Spaced 3 | +3.83 | [+2.40, +5.30] | [-1.23, +9.67] | +0.37 | [-0.07, +0.80] | [-0.50, +1.13] |
| Random 3 | -11.17 | [-13.30, -9.13] | [-21.80, -1.43] | -0.30 | [-0.87, +0.27] | [-1.73, +0.67] |
| Top 4 | +2.13 | [+0.60, +3.70] | [-1.97, +6.84] | +0.23 | [-0.23, +0.73] | [-0.57, +0.83] |
| Spaced 4 | +0.50 | [-0.97, +2.00] | [-3.87, +8.40] | -0.13 | [-0.57, +0.30] | [-0.87, +0.83] |
| Random 4 | -9.53 | [-11.50, -7.60] | [-19.13, +0.10] | -0.47 | [-1.03, +0.07] | [-1.83, +0.53] |
| Top 8 | +4.67 | [+3.10, +6.23] | [-2.40, +9.03] | +0.37 | [-0.07, +0.83] | [-0.67, +0.90] |
| Spaced 8 | +2.37 | [+0.73, +3.90] | [-4.10, +7.63] | +0.07 | [-0.33, +0.47] | [-0.97, +0.67] |
| Random 8 | -7.20 | [-9.03, -5.40] | [-15.64, +1.20] | -0.50 | [-1.00, -0.03] | [-1.77, +0.40] |

## Operating rates by cohort

The last two columns show a secondary check that keeps the original **single center** threshold for each seed. Other columns use separate calibration for every method.

| Selection | Known generator detection | Midjourney detection | In-domain false positives | COCO false positives | Original Midjourney detection | Original COCO false positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Center | 89.60% | 53.97% | 1.93% | 2.67% | 53.97% | 2.67% |
| Highest entropy | 93.53% | 60.27% | 1.77% | 2.40% | 57.70% | 2.47% |
| Center + highest (previous) | 95.00% | 62.10% | 1.63% | 2.83% | 54.50% | 2.17% |
| Center + best distinct | 94.97% | 62.23% | 1.60% | 2.67% | 54.33% | 2.07% |
| Center + best + random | 94.83% | 60.77% | 1.70% | 2.83% | 51.77% | 1.90% |
| Center + top two | 95.20% | 62.77% | 1.67% | 2.77% | 54.30% | 2.13% |
| Center + best + spaced | 96.57% | 66.97% | 1.90% | 3.23% | 54.30% | 2.07% |
| Center + best + two spaced | 96.03% | 65.90% | 1.83% | 3.20% | 53.67% | 1.90% |
| Full grid | 94.90% | 56.50% | 1.53% | 2.50% | 47.43% | 1.80% |
| Top 2 | 94.80% | 62.70% | 1.80% | 2.80% | 56.47% | 2.40% |
| Spaced 2 | 95.57% | 64.60% | 1.77% | 3.10% | 56.47% | 2.37% |
| Random 2 | 91.00% | 47.87% | 1.33% | 2.30% | 48.17% | 2.43% |
| Top 3 | 95.30% | 63.53% | 1.97% | 3.03% | 55.23% | 2.17% |
| Spaced 3 | 96.17% | 65.93% | 1.87% | 3.20% | 55.23% | 2.20% |
| Random 3 | 92.47% | 50.93% | 1.20% | 2.53% | 47.10% | 2.37% |
| Top 4 | 95.73% | 64.23% | 1.87% | 3.07% | 54.63% | 2.10% |
| Spaced 4 | 95.20% | 62.60% | 1.60% | 2.70% | 54.63% | 2.10% |
| Random 4 | 93.47% | 52.57% | 1.57% | 2.37% | 47.10% | 2.03% |
| Top 8 | 96.37% | 66.77% | 2.07% | 3.20% | 53.47% | 1.93% |
| Spaced 8 | 95.90% | 64.47% | 1.83% | 2.90% | 53.47% | 1.83% |
| Random 8 | 94.27% | 54.90% | 1.53% | 2.33% | 47.23% | 1.90% |

## Scope and checks

- All 63 thresholds were frozen at 2026-12-16T21:38:39.977965+00:00 before test inference started at 2026-12-16T21:38:42.521020+00:00.
- Of the 1,000 known-generator images, 167 offered only one grid position. Methods use all available positions when a request exceeds the grid size.
- The model averages projected local features before fusion. The global image, normalization and trained weights stay fixed. The same candidates and random draws are used across all three seeds.
- The intervals use 1,000 paired group bootstrap samples per suite, stratified by class. Every image has its own group. Seed and random draw uncertainty are outside these intervals. The adjusted intervals have coarse tail resolution with this resample count.
- The benchmark was previously opened and includes one held-out generator. Source, compression, resolution and content differences remain. More patches increase local encoding cost. This run reused features across methods and did not benchmark deployment latency.

See [the method and reproduction notes](README.md) for the scripts and artifacts.
