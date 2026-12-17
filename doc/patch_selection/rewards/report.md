# Patch rewards and oracle study

**Keep the three-patch heuristic for accuracy.** Capping the original adaptive agent at three is a useful speed option. Changing to the threshold reward showed no clear improvement over BCE at three patches. At eight, increasing the price of later patches helped the threshold agent on the low-FPR metric.

All results use the same frozen detector, seed 17, and one PPO seed, 2026. The four previously opened suites share four 1,000-image cohorts. The 722 reserved images stayed untouched. This is exploratory evidence from one held-out generator.

![Oracle and reward comparison](comparison.png)

## How much room is there?

The search scored 2,054,546,382 distinct center-containing sets on 4,000 images. At each budget the oracle uses the label to pick the best signed fused margin among all allowed sets up to that size. The stopping oracle chooses the best prefix of the fixed eight-patch PPO sequence. Both use knowledge unavailable at inference. All oracle rates below use the original pilot’s fixed cutoff of 0.6955.

| Budget | Fixed path AUROC | Best stop AUROC | Best set AUROC | Best set TPR | Best set FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.93337 | 0.93337 | 0.93337 | 61.3% | 3.6% |
| 2 | 0.94977 | 0.96330 | 0.98697 | 76.9% | 1.8% |
| 3 | 0.95331 | 0.97005 | 0.99076 | 81.7% | 1.4% |
| 4 | 0.95479 | 0.97330 | 0.99164 | 83.4% | 1.3% |
| 5 | 0.95556 | 0.97474 | 0.99191 | 83.7% | 1.3% |
| 6 | 0.95618 | 0.97575 | 0.99201 | 83.9% | 1.3% |
| 7 | 0.95640 | 0.97650 | 0.99204 | 84.0% | 1.3% |
| 8 | 0.95571 | 0.97696 | 0.99205 | 84.1% | 1.3% |

### Which patches should contribute to the mean?

These AUROCs use only patches each method actually read on COCO and Midjourney. The three oracle columns use labels to choose a prefix, any subset containing the center, or any nonempty subset including those that omit the center. The last column relaxes the center requirement, so it can exceed the center-constrained search above.

| Acquisition rule | Actual | Best stop | Subset with center | Any subset |
| --- | ---: | ---: | ---: | ---: |
| Three-patch heuristic | 0.95311 | 0.96967 | 0.97217 | 0.98410 |
| Fixed PPO, 3 | 0.95453 | 0.97093 | 0.97290 | 0.98402 |
| Fixed PPO, 8 | 0.95571 | 0.97696 | 0.98438 | 0.99257 |
| Original pilot, ≤8 | 0.94692 | 0.96019 | 0.96407 | 0.97162 |
| Original pilot, capped at 3 | 0.94677 | 0.95696 | 0.95838 | 0.96689 |
| Threshold, ≤3 | 0.94495 | 0.95349 | 0.95453 | 0.96248 |
| Threshold + rising cost, ≤8 | 0.94131 | 0.95164 | 0.95343 | 0.95945 |

A useful follow-up would hold the three heuristic locations fixed and learn how much each patch should contribute. The size of the oracle gap alone cannot establish how much a label-free model can recover.

## Reward comparison

Each of the six new agents used the same validation selection rule. The primary comparison is threshold versus BCE with a three-patch limit. Partial AUROC is standardized over 0–5% FPR, with chance at 0.5. Rates use each method’s own cutoff, fixed at 10 false positives on 1,000 separate calibration images before scoring the new policies. A cap truncates the original trajectory. Training with a smaller budget also changes the observation and decisions.

### COCO and Midjourney

| Policy | AUROC | Partial AUROC | TPR | FPR | Patches | Mean ms | p90 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Center | 0.93337 | 0.72110 | 59.5% | 3.2% | 1.00 | 17.9 | 25.9 |
| Three-patch heuristic | 0.95311 | 0.75789 | 66.2% | 3.4% | 3.00 | 33.3 | 41.7 |
| Fixed PPO, 3 | 0.95453 | 0.75963 | 65.3% | 3.0% | 3.00 | 34.6 | 44.5 |
| Confidence rule | 0.94471 | 0.73876 | 63.7% | 3.0% | 3.34 | 30.9 | 64.2 |
| Original pilot, ≤8 | 0.94692 | 0.74235 | 61.9% | 2.9% | 3.65 | 38.7 | 74.0 |
| Original pilot, capped at 3 | 0.94677 | 0.75111 | 65.6% | 3.0% | 1.88 | 28.9 | 43.8 |
| BCE, ≤3 | 0.94539 | 0.74067 | 63.4% | 3.3% | 1.91 | 28.2 | 42.3 |
| BCE, ≤8 | 0.94844 | 0.74843 | 64.4% | 2.9% | 3.87 | 40.7 | 75.1 |
| Threshold, ≤3 | 0.94495 | 0.74081 | 60.0% | 3.0% | 1.70 | 27.2 | 42.2 |
| Threshold, ≤8 | 0.94232 | 0.73358 | 60.6% | 2.8% | 3.28 | 37.7 | 72.6 |
| Threshold + rising cost, ≤8 | 0.94131 | 0.75273 | 62.8% | 2.5% | 2.86 | 34.4 | 72.5 |
| Rank, ≤8 | 0.93337 | 0.72110 | 59.5% | 3.2% | 1.00 | 23.5 | 32.2 |

CPU timing used two threads and 96 images, 48 per class. All 1,152 timed predictions matched the cached actions. Maximum absolute score difference was 3e-06.

### Paired differences

Each row subtracts the second method from the first. Intervals use 1,000 paired resamples, with calibration resampled for rates. Rate differences are percentage points. Only the first comparison was designated primary. Intervals exclude training variation and do not adjust for multiple comparisons.

| Comparison | Partial AUROC | TPR | FPR | Mean patches |
| --- | ---: | ---: | ---: | ---: |
| Threshold vs BCE, ≤3 | +0.00014 [-0.01181, +0.01101] | -3.4 [-10.7, +3.0] | -0.3 [-1.1, +0.5] | -0.21 [-0.24, -0.19] |
| Threshold vs BCE, ≤8 | -0.01485 [-0.02379, -0.00685] | -3.8 [-12.9, +3.1] | -0.1 [-0.5, +0.8] | -0.59 [-0.67, -0.52] |
| Rising vs flat cost, ≤8 | +0.01915 [+0.00486, +0.03452] | +2.2 [-3.7, +10.9] | -0.3 [-1.1, +0.5] | -0.42 [-0.49, -0.34] |
| Rank vs BCE, ≤8 | -0.02733 [-0.04928, -0.00546] | -4.9 [-19.2, +1.5] | +0.3 [-1.1, +1.6] | -2.87 [-2.98, -2.77] |
| Pilot cap 3 vs cap 8 | +0.00876 [-0.00282, +0.01981] | +3.7 [-5.2, +8.1] | +0.1 [-1.5, +0.6] | -1.77 [-1.85, -1.69] |
| Pilot cap 3 vs heuristic | -0.00678 [-0.02499, +0.00848] | -0.6 [-6.8, +3.9] | -0.4 [-1.3, +0.4] | -1.12 [-1.15, -1.09] |

### In-domain and mixed suites

| Policy | ID AUROC | ID partial | ID TPR | ID FPR | ID patches | ID real / MJ AUROC | COCO / ID generated AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Center | 0.99111 | 0.93783 | 91.3% | 2.6% | 1.00 | 0.94217 | 0.98697 |
| Three-patch heuristic | 0.99537 | 0.96178 | 95.8% | 1.9% | 2.83 | 0.96063 | 0.99260 |
| Fixed PPO, 3 | 0.99541 | 0.96359 | 95.8% | 1.9% | 2.83 | 0.96118 | 0.99287 |
| Confidence rule | 0.99482 | 0.96427 | 95.4% | 1.6% | 2.07 | 0.95306 | 0.99012 |
| Original pilot, ≤8 | 0.99519 | 0.96223 | 95.5% | 1.7% | 1.69 | 0.95522 | 0.99117 |
| Original pilot, capped at 3 | 0.99515 | 0.96216 | 96.0% | 2.0% | 1.33 | 0.95529 | 0.99138 |
| BCE, ≤3 | 0.99444 | 0.96124 | 95.7% | 1.8% | 1.41 | 0.95308 | 0.99097 |
| BCE, ≤8 | 0.99503 | 0.96160 | 96.0% | 1.8% | 1.82 | 0.95548 | 0.99163 |
| Threshold, ≤3 | 0.99457 | 0.96347 | 95.1% | 1.3% | 1.28 | 0.95311 | 0.99039 |
| Threshold, ≤8 | 0.99442 | 0.96218 | 94.6% | 1.5% | 1.60 | 0.95080 | 0.98987 |
| Threshold + rising cost, ≤8 | 0.99434 | 0.96073 | 95.3% | 1.8% | 1.44 | 0.94774 | 0.99084 |
| Rank, ≤8 | 0.99111 | 0.93783 | 91.3% | 2.6% | 1.00 | 0.94217 | 0.98697 |

## What the agents learned

The ranking agent selected only the center. Even perfect ranking could not pay for a second patch on 14,011 of 15,740 training examples with a choice (89.0%). Median possible improvement was 0.000109 with a cost of 0.005. The reward scales differ, so this tests a particular combination of ranking and cost.

| Policy | Second is highest entropy | Extra patch bits | Overlap | Unique area fraction |
| --- | ---: | ---: | ---: | ---: |
| Three-patch heuristic | 100.0% | 7.29 | 5.2% | 96.3% |
| Fixed PPO, 3 | 26.0% | 7.02 | 4.1% | 96.8% |
| Confidence rule | 100.0% | 6.75 | 3.2% | 98.5% |
| Original pilot, ≤8 | 33.9% | 6.42 | 2.0% | 98.9% |
| Original pilot, capped at 3 | 33.9% | 6.87 | 1.1% | 99.6% |
| BCE, ≤3 | 24.3% | 6.74 | 1.1% | 99.6% |
| BCE, ≤8 | 29.5% | 6.45 | 2.6% | 98.6% |
| Threshold, ≤3 | 30.6% | 6.85 | 1.2% | 99.7% |
| Threshold, ≤8 | 20.0% | 6.16 | 1.5% | 99.3% |
| Threshold + rising cost, ≤8 | 32.3% | 6.52 | 0.9% | 99.6% |

The second-patch comparison includes only images where the agent took one. Overlap is the mean maximum fraction of each additional patch shared with any previous patch. Unique area is the union divided by summed patch areas, averaged over images including those that stopped immediately.

### Marginal value of another patch

Original adaptive agent on COCO and Midjourney at its frozen cutoff. The last two columns measure how well the signal ranks currently wrong predictions that a later observed prefix corrects, among currently wrong images that continued. A score of 0.5 is chance. This conditional diagnostic cannot measure images that stopped early.

| Patch added | Continued | Corrected | Corrupted | Disagreement AUROC | Variance AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 947 | 56 | 53 | 0.538 | — |
| 3 | 817 | 54 | 25 | 0.538 | 0.566 |
| 4 | 770 | 19 | 28 | 0.568 | 0.566 |
| 5 | 727 | 16 | 19 | 0.528 | 0.586 |
| 6 | 705 | 16 | 17 | 0.533 | 0.501 |
| 7 | 687 | 11 | 13 | 0.568 | 0.502 |
| 8 | 651 | 11 | 15 | 0.587 | 0.558 |

Among 593 Midjourney images that reached eight patches, 275 were missed after three. A fourth patch chosen with labels could rescue 64. Uniform random selection would rescue 14.0 in expectation. The agent rescued 17 and lost 26 existing detections.

### Can the first stopping score identify a new source?

The original policy’s willingness to continue ranked Midjourney above known generators with AUROC 0.814. After matching grid size and absolute center margin in half-logit bins it scored 0.815. **There were zero generated pairs matched on resolution.** Midjourney images were 1024×1024 and eligible known-generator images were 256×256 or 512×512. Coordinates expose this difference to the policy. The signal cannot be attributed to generator novelty. For real photos, the corresponding AUROCs were 0.469 overall and 0.470 after also matching dimensions.

### Policy selection on development validation

| Policy | Epoch | Partial AUROC | Patches | Selection score |
| --- | ---: | ---: | ---: | ---: |
| BCE, ≤3 | 5 | 0.97881 | 1.45 | 0.97655 |
| BCE, ≤8 | 2 | 0.98153 | 1.91 | 0.97695 |
| Rank, ≤8 | 1 | 0.96822 | 1.00 | 0.96822 |
| Threshold + rising cost, ≤8 | 5 | 0.98034 | 1.50 | 0.97784 |
| Threshold, ≤3 | 2 | 0.97727 | 1.28 | 0.97587 |
| Threshold, ≤8 | 4 | 0.98074 | 1.65 | 0.97748 |

[Methods and reproduction](README.md) · [Metrics](metrics.json) · [Oracle curves](oracle.json) · [Diagnostics](diagnostics.json) · [CPU benchmark](latency.json)
