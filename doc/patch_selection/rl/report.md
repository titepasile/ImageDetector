# Adaptive patch selection on COCO and Midjourney

**Keep the three-patch heuristic for now.** The primary adaptive policy used more patches and had a lower AUROC. Fixed-budget PPO scored slightly higher than the matching heuristics, but both paired intervals include zero.

This pilot uses one frozen detector (seed 17) and one policy seed (2026). The primary comparison was the 0.005-cost PPO agent against center, highest remaining entropy, and a third patch selected with the overlap penalty. All 11 thresholds were frozen on 1,000 separate real images before test encoding. Each gave 1% false positives on calibration.

![Patch allocations and inference cost](results.png)

## Combined holdout

Rates and mean counts cover 1,000 Midjourney and 1,000 COCO images. Timing covers a balanced 96-image subset. Patch counts include the first patch.

| Method | AUROC | Detection | False positives | Balanced accuracy | Patches | Mean ms | p90 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Center | 0.93337 | 59.5% | 3.2% | 78.1% | 1.00 | 16.8 | 23.0 |
| Center + highest remaining | 0.94988 | 62.4% | 2.6% | 79.9% | 2.00 | 25.3 | 33.5 |
| Center + top two | 0.95295 | 65.9% | 3.2% | 81.3% | 3.00 | 32.3 | 40.1 |
| Three-patch heuristic | 0.95311 | 66.2% | 3.4% | 81.4% | 3.00 | 31.9 | 39.6 |
| Eight-patch heuristic | 0.95360 | 61.7% | 2.7% | 79.5% | 8.00 | 66.2 | 74.9 |
| PPO, fixed 3 | 0.95453 | 65.3% | 3.0% | 81.2% | 3.00 | 33.7 | 41.7 |
| PPO, fixed 8 | 0.95571 | 61.5% | 2.7% | 79.4% | 8.00 | 64.1 | 73.6 |
| Confidence rule | 0.94471 | 63.7% | 3.0% | 80.3% | 3.34 | 29.7 | 60.8 |
| PPO, cost 0.001 | 0.95283 | 62.3% | 2.7% | 79.8% | 4.79 | 42.7 | 72.8 |
| PPO, cost 0.005 | 0.94692 | 61.9% | 2.9% | 79.5% | 3.65 | 37.5 | 70.6 |
| PPO, cost 0.020 | 0.94276 | 62.9% | 3.1% | 79.9% | 2.89 | 33.1 | 67.2 |

## Paired comparisons

Deltas subtract the reference from PPO. Intervals are paired, unadjusted 95% bootstrap intervals over 1,000 resamples of independent image groups. Rate intervals also resample calibration. Rate changes are in percentage points. Training variability is outside these intervals.

| Comparison | AUROC change | Detection change | False positive change |
| --- | ---: | ---: | ---: |
| PPO, cost 0.005 vs Three-patch heuristic | -0.00619 [-0.01010, -0.00247] | -4.3 [-7.9, +3.5] | -0.5 [-1.0, +0.7] |
| PPO, cost 0.005 vs Confidence rule | +0.00221 [-0.00009, +0.00485] | -1.8 [-5.7, +4.5] | -0.1 [-0.7, +0.7] |
| PPO, fixed 3 vs Three-patch heuristic | +0.00142 [-0.00137, +0.00433] | -0.9 [-9.7, +2.6] | -0.4 [-1.4, +0.3] |
| PPO, fixed 8 vs Eight-patch heuristic | +0.00211 [-0.00002, +0.00445] | -0.2 [-4.3, +3.5] | +0.0 [-0.7, +0.5] |
| PPO, cost 0.001 vs Eight-patch heuristic | -0.00077 [-0.00471, +0.00306] | +0.6 [-2.8, +5.9] | +0.0 [-0.5, +1.0] |

## Did the reward transfer?

The primary agent beat the three-patch heuristic on validation under its own objective, then lost on the combined holdout. The confidence rule showed a similar reversal. The table uses the same cost for every method, adding 0.005 per extra patch to mean log loss. Lower is better. Compare methods within each split.

| Method | Validation patches | Validation loss + cost | Holdout patches | Holdout loss + cost |
| --- | ---: | ---: | ---: | ---: |
| Center | 1.00 | 0.08754 | 1.00 | 0.56561 |
| Three-patch heuristic | 2.79 | 0.07786 | 3.00 | 0.48118 |
| PPO, fixed 3 | 2.79 | 0.07474 | 3.00 | 0.49017 |
| Confidence rule | 2.16 | 0.06641 | 3.34 | 0.54796 |
| PPO, cost 0.005 | 1.73 | 0.06753 | 3.65 | 0.53050 |

## Where the budget went

The primary agent averaged 1.73 patches on development validation, 1.65 on COCO and 5.66 on Midjourney. The final column shows what the three-patch heuristic detected on the same Midjourney images. These groups are defined by the agent's choices. They cannot establish whether taking more patches caused a miss.

| Agent patches | COCO photos | Midjourney images | PPO detections | Heuristic detections |
| --- | ---: | ---: | ---: | ---: |
| 1 | 817 | 236 | 182 | 183 |
| 2–7 | 125 | 171 | 137 | 136 |
| 8 | 58 | 593 | 300 | 343 |

## All four suites

AUROC on the same four overlapping suites as the earlier study. Each suite has 2,000 images, drawn from four cohorts of 1,000 each.

| Method | In-domain | Known real / Midjourney | COCO / known generators | COCO / Midjourney |
| --- | ---: | ---: | ---: | ---: |
| Center | 0.99111 | 0.94217 | 0.98697 | 0.93337 |
| Center + highest remaining | 0.99478 | 0.95628 | 0.99262 | 0.94988 |
| Center + top two | 0.99520 | 0.96008 | 0.99254 | 0.95295 |
| Three-patch heuristic | 0.99537 | 0.96063 | 0.99260 | 0.95311 |
| Eight-patch heuristic | 0.99556 | 0.96038 | 0.99271 | 0.95360 |
| PPO, fixed 3 | 0.99541 | 0.96118 | 0.99287 | 0.95453 |
| PPO, fixed 8 | 0.99554 | 0.96198 | 0.99260 | 0.95571 |
| Confidence rule | 0.99482 | 0.95306 | 0.99012 | 0.94471 |
| PPO, cost 0.001 | 0.99542 | 0.96017 | 0.99214 | 0.95283 |
| PPO, cost 0.005 | 0.99519 | 0.95522 | 0.99117 | 0.94692 |
| PPO, cost 0.020 | 0.99434 | 0.95186 | 0.98984 | 0.94276 |

## Validation and timing

Two CPU threads, batch size one. Each benchmark times a separate 96-image sample with randomized method order after four warmups. Timing includes reading and decoding the JPEG, candidate measurements as needed, sequential decisions, live local encoding and fusion. Compare methods within each sample. CPU times depend on machine load.

| Method | Validation samples, mean patches | Validation ms | Holdout sample, mean patches | Holdout ms |
| --- | ---: | ---: | ---: | ---: |
| Center | 1.00 | 10.1 | 1.00 | 16.8 |
| Center + highest remaining | 2.00 | 16.2 | 2.00 | 25.3 |
| Center + top two | 3.00 | 21.2 | 3.00 | 32.3 |
| Three-patch heuristic | 3.00 | 21.3 | 3.00 | 31.9 |
| Eight-patch heuristic | 8.00 | 56.5 | 8.00 | 66.2 |
| PPO, fixed 3 | 3.00 | 25.6 | 3.00 | 33.7 |
| PPO, fixed 8 | 8.00 | 55.4 | 8.00 | 64.1 |
| Confidence rule | 2.53 | 19.8 | 3.02 | 29.7 |
| PPO, cost 0.001 | 3.83 | 31.3 | 4.32 | 42.7 |
| PPO, cost 0.005 | 1.96 | 20.0 | 3.51 | 37.5 |
| PPO, cost 0.020 | 1.38 | 16.8 | 2.76 | 33.1 |

## Evidence and limits

- The training set contributed 15,740 examples with more than one valid location. All 2,329 validation images were used for epoch selection.
- The cached and on-demand policies chose identical actions in all 2,112 timed predictions. The largest absolute score difference was 3e-06.
- The five fixed reference methods reproduced their earlier seed-17 AUROC, detection rates and false positive rates on all four suites. The detector checksum was unchanged.
- The earlier benchmark has already been inspected. This is an exploratory single-seed result for one held-out generator. GPU latency and additional detector seeds remain untested.

[Method and reproduction](README.md) · [Detailed metrics](metrics.json) · [Holdout timing](holdout-latency.json) · [Frozen thresholds](thresholds-frozen.json)
