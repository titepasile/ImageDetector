# Learned attention over three fixed patches

**Attention improved detection in the low false-positive region on all three detectors.** The primary comparison, overall AUROC, showed no clear gain. Attention also made some Midjourney errors more confident. Keep the equal mean as the general baseline and treat attention as a candidate for low-FPR use.

Each method received exactly the same center, highest remaining entropy and overlap-penalized third patch. All three seed checkpoints stayed frozen. Only the weights for averaging the local vectors changed. This study uses previously inspected suites, one held-out generator and no reserve images.

![Three detector comparisons](comparison.png)

## COCO and Midjourney

The table averages separate results across seeds 17, 29 and 43, each on 1,000 COCO photos and 1,000 Midjourney images. Partial AUROC covers 0–5% FPR and is standardized with chance at 0.5. Thresholds were independently set at 1% FPR on 1,000 separate calibration images. Actual test FPR can differ.

| Pooling | AUROC | Partial AUROC | Detection | False positives | Balanced accuracy | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal mean | 0.96073 | 0.76350 | 66.97% | 3.23% | 81.87% | 0.4232 |
| Fixed slot weights | 0.96079 | 0.76415 | 67.77% | 3.40% | 82.18% | 0.4224 |
| Content attention | 0.95979 | 0.77538 | 70.27% | 3.23% | 83.52% | 0.4861 |
| Full attention | 0.95909 | 0.77590 | 68.90% | 3.10% | 82.90% | 0.4927 |
| Full, init 2027 | 0.95902 | 0.77388 | 68.77% | 3.17% | 82.80% | 0.4926 |
| Full, init 2028 | 0.95931 | 0.77520 | 68.83% | 3.13% | 82.85% | 0.4886 |

Full attention uses global and local embeddings, both margins, their absolute disagreement, entropy and normalized coordinates. Content attention leaves out entropy and coordinates. Fixed slot weights are learned once per detector. The last two rows repeat full attention with different training seeds. Each row represents one pooling module per detector.

### Paired changes from equal averaging

Values in brackets are 95% paired bootstrap intervals with shared draws across methods and detectors. Detection and false-positive intervals also resample calibration. Rate changes are percentage points. Only full attention versus equal mean on overall AUROC was primary. Other comparisons are exploratory, without multiple-testing corrections.

| Pooling | AUROC | Partial AUROC | Detection | False positives |
| --- | ---: | ---: | ---: | ---: |
| Full attention | -0.00164 [-0.00398, +0.00060] | +0.01240 [+0.00255, +0.02301] | +1.93 [+0.10, +5.27] | -0.13 [-0.63, +0.33] |
| Content attention | -0.00094 [-0.00292, +0.00107] | +0.01189 [+0.00155, +0.02253] | +3.30 [+0.57, +5.63] | +0.00 [-0.53, +0.47] |
| Fixed slot weights | +0.00007 [-0.00012, +0.00023] | +0.00066 [-0.00038, +0.00190] | +0.80 [-1.03, +0.80] | +0.17 [-0.27, +0.20] |

### Results by detector

| Seed and method | AUROC | Partial AUROC | Detection | False positives | Balanced accuracy | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 · Equal mean | 0.95311 | 0.75789 | 66.20% | 3.40% | 81.40% | 0.4712 |
| 17 · Full attention | 0.95410 | 0.76864 | 67.10% | 2.90% | 82.10% | 0.5263 |
| 17 · Content attention | 0.95379 | 0.76819 | 66.90% | 2.90% | 82.00% | 0.5320 |
| 29 · Equal mean | 0.96050 | 0.76787 | 68.60% | 3.30% | 82.65% | 0.4480 |
| 29 · Full attention | 0.95987 | 0.77941 | 71.70% | 3.50% | 84.10% | 0.4682 |
| 29 · Content attention | 0.96209 | 0.77794 | 76.00% | 3.90% | 86.05% | 0.4380 |
| 43 · Equal mean | 0.96858 | 0.76474 | 66.10% | 3.00% | 81.55% | 0.3505 |
| 43 · Full attention | 0.96329 | 0.77965 | 67.90% | 2.90% | 82.50% | 0.4838 |
| 43 · Content attention | 0.96348 | 0.78002 | 67.90% | 2.90% | 82.50% | 0.4883 |

### How much came from the threshold?

Midjourney detections out of 1,000. The middle column applies each equal-mean cutoff to the attention scores, an exploratory check that isolates the score change. Added and lost detections compare the two independently calibrated methods.

| Detector | Equal | Attention at old cutoff | Attention recalibrated | Added | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17 | 662 | 669 | 671 | 30 | 21 |
| 29 | 686 | 737 | 717 | 53 | 22 |
| 43 | 661 | 660 | 679 | 39 | 21 |

The gain on seed 43 came from the change in cutoff. On seed 29 recalibration reduced the gain. The partial AUROC comparison is independent of this cutoff choice.

### Which mistakes got worse?

Low scores on generated images are mistakes. The 0.01 boundary is a descriptive check chosen after scoring. Detector scores are uncalibrated. Counts and mean log losses below are averaged across the three detectors.

| Pooling | MJ below 0.01 | MJ below 0.10 | MJ log loss | COCO log loss |
| --- | ---: | ---: | ---: | ---: |
| Equal mean | 30.3 | 95.3 | 0.7353 | 0.1112 |
| Fixed slot weights | 30.7 | 94.7 | 0.7339 | 0.1109 |
| Content attention | 55.7 | 126.7 | 0.8655 | 0.1067 |
| Full attention | 60.0 | 129.0 | 0.8789 | 0.1066 |

### How concentrated were the weights?

Full attention on Midjourney. Each of the 1,000 images per detector had three distinct patches. Average weights look close to uniform even when individual decisions heavily favor one patch.

| Detector | Center | High entropy | Third | Any weight > 50% | Center weight < 10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17 | 35.2% | 32.7% | 32.1% | 43.5% | 7.8% |
| 29 | 32.5% | 34.9% | 32.6% | 62.1% | 17.2% |
| 43 | 33.6% | 33.0% | 33.4% | 44.5% | 9.3% |

## In-domain and mixed holdouts

The four suites reuse two real and two generated cohorts. The first four metrics are for the in-domain suite. The last two are AUROCs for the mixed suites.

| Pooling | ID AUROC | ID partial | ID TPR | ID FPR | Known real / MJ | COCO / known generators |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal mean | 0.99587 | 0.96644 | 96.57% | 1.90% | 0.96827 | 0.99287 |
| Fixed slot weights | 0.99588 | 0.96646 | 96.67% | 1.97% | 0.96820 | 0.99293 |
| Content attention | 0.99605 | 0.96791 | 96.97% | 2.03% | 0.96503 | 0.99319 |
| Full attention | 0.99607 | 0.96798 | 96.80% | 1.90% | 0.96431 | 0.99323 |

## Runtime and checks

Two CPU threads, batch one, 48 COCO and 48 Midjourney images per detector. Timing includes reading the JPEG, computing the grid and entropy, encoding three patches in a batch and fusing. Method and detector order were randomized.

| Pooling | Predictions | Mean ms | Median ms | p90 ms |
| --- | ---: | ---: | ---: | ---: |
| Full attention | 288 | 34.06 | 33.89 | 41.76 |
| Equal mean | 288 | 33.37 | 33.44 | 41.59 |

All 576 timed predictions matched the cached patch coordinates. Maximum score difference was 6.4e-06. The equal mean reproduced AUROC and both operating rates from the earlier multipatch study across all four suites and three detectors.

[Methods and reproduction](README.md) · [All measurements](metrics.json) · [Validation histories](frozen.json) · [Score tails](tails.json) · [Timing](latency.json)
