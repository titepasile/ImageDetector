# Which branch drives the frozen detector?

**The local patches carry most of the ranking signal.** On 1,000 COCO
photos and 1,000 Midjourney images, zeroing the pooled local vector cut
AUROC from 0.96221 to 0.60773. Reassigning it to another image brought
AUROC close to chance at 0.53233. Zeroing the global vector barely changed
AUROC on this pair, but it hurt performance on known generators.

The [earlier diagnostic](../../holdout_instability.md) replaced features
with a constant on older checkpoints on development validation. The
[gating study](../gating/report.md) kept both inputs at final fusion.
Here we intervene at fusion on the scratch detectors trained at 0.0003,
using the [selected local scorer](../local_scorer/report.md) with 60%
learned and 40% uniform patch weights. Each number below averages metrics
across seeds 17, 29 and 43 unless indicated otherwise.

## COCO and Midjourney

Partial AUROC is standardized through 5% FPR. Detection and false positives
use each intact detector's exported cutoff throughout.

| Change at fusion | AUROC | Partial AUROC | Detection | False positives |
|---|---:|---:|---:|---:|
| None | 0.96221 | 0.77638 | 69.17% | 3.17% |
| Zero global | 0.96324 | 0.78414 | 70.97% | 3.00% |
| Mean global | 0.96340 | 0.78271 | 70.27% | 2.97% |
| Shuffle global | 0.95341 | 0.75612 | 67.19% | 3.28% |
| Zero local | 0.60773 | 0.50980 | 42.87% | 27.77% |
| Mean local | 0.61646 | 0.51495 | 3.50% | 1.90% |
| Shuffle local | 0.53233 | 0.50756 | 36.60% | 33.89% |

Zeroing local features changed AUROC by −0.35448 (paired 95% interval
−0.37559 to −0.33337). The zero and mean replacements have similar
ranking performance but produce very different scores at the fixed cutoff.

Zeroing global features changed AUROC by +0.00103 (−0.00189 to +0.00398)
and partial AUROC by +0.00775 (−0.01011 to +0.02577). At the fixed cutoffs,
detection rose by 1.80 percentage points (+0.47 to +3.20), while the FPR
change was −0.17 points (−0.60 to +0.23). A mismatched global vector
reduced AUROC more than removing it. The classifier still uses that input.

## Does the result transfer?

| Real images | Generated images | Intact AUROC | Zero global | Zero local | Shuffle global | Shuffle local |
|---|---|---:|---:|---:|---:|---:|
| In-domain | Known | 0.99612 | 0.99479 | 0.70582 | 0.98947 | 0.56403 |
| COCO | Known | 0.99342 | 0.99095 | 0.74310 | 0.98476 | 0.57456 |
| In-domain | Midjourney | 0.96837 | 0.97160 | 0.55892 | 0.96177 | 0.51788 |
| COCO | Midjourney | 0.96221 | 0.96324 | 0.60773 | 0.95341 | 0.53233 |

On the in-domain pair, zeroing global features reduced partial AUROC
from 0.96809 to 0.95411 (change −0.01398, interval −0.02204 to −0.00577).
Detection fell from 96.83% to 95.20%. I would keep the global branch
pending evidence from more unseen generators.

## Patch selection controls on COCO and Midjourney

| Detector and pooling | Intact AUROC | Zero global | Zero local | Shuffle global | Shuffle local |
|---|---:|---:|---:|---:|---:|
| Center, three seeds | 0.94430 | 0.94453 | 0.60773 | 0.93206 | 0.53030 |
| Three entropy/diversity patches, equal weights, three seeds | 0.96073 | 0.96206 | 0.60773 | 0.95171 | 0.53189 |
| Local scorer 60%, seed 17 | 0.95624 | 0.95517 | 0.60070 | 0.94748 | 0.52939 |
| Fixed PPO, 3 patches, seed 17 | 0.95453 | 0.95398 | 0.60070 | 0.94567 | 0.52963 |
| Adaptive PPO pilot, seed 17 | 0.94692 | 0.94574 | 0.60070 | 0.93771 | 0.52864 |
| PPO with BCE reward, up to 3, seed 17 | 0.94539 | 0.94446 | 0.60070 | 0.93640 | 0.52862 |
| PPO with threshold reward, up to 3, seed 17 | 0.94495 | 0.94351 | 0.60070 | 0.93551 | 0.52799 |

The policy saw the original features when choosing patches and deciding
when to stop. This tests the final classifier's dependence on each branch.
It leaves open how a policy would behave if a branch failed during selection.

## One global view and one local patch

**The ratio falls significantly at 1:1, and the local branch still dominates.**
The global branch always receives one resized view of the shared square.
The local branch receives one or three native crops. Each branch supplies
one 128-dimensional vector to fusion in both configurations.

On COCO and Midjourney, the ratio below divides the AUROC loss from
shuffling local features by the loss from shuffling global features.
It measures sensitivity to mismatched features. The two losses need
not add up to the detector's total performance.

| Global views to local patches | Local selection | Intact AUROC | Local shuffle loss | Global shuffle loss | Ratio |
|---|---|---:|---:|---:|---:|
| 1:1 | Center | 0.94430 | 0.41400 | 0.01225 | 33.8× |
| 1:1 | Highest entropy | 0.95233 | 0.42304 | 0.01061 | 39.9× |
| 1:3 | Equal pooling | 0.96073 | 0.42884 | 0.00902 | 47.5× |
| 1:3 | Selected local scorer | 0.96221 | 0.42988 | 0.00880 | 48.9× |

Compared with the selected scorer, the ratio fell by 15.1 (paired 95%
interval 5.5 to 29.8) for the center and 9.0 (1.9 to 21.0) for highest
entropy. Both changes also held against equal pooling. The global loss
is small, so even a small absolute change moves this ratio substantially.

Zeroing confirms the imbalance. With the center patch, removing local
features cost 0.33657 AUROC. Removing global features changed AUROC by
+0.00023 (−0.00316 to +0.00373). The change in the global zeroing effect
between center and the selected scorer was inconclusive. Dividing by
that near-zero effect would give an unstable ratio.

## Method and replay

- Change one 128-dimensional vector after projection and pooling, immediately
  before concatenation. Keep the other vector, original fusion head and
  cutoff fixed. No training, recalibration or fallback to an auxiliary head.
- Mean replacement uses one constant per branch and detector for the whole
  2,000-image suite, mixing both classes. Shuffles average 100 random
  permutations of whole vectors across that suite, excluding self-matches.
  The same permutations apply across branches, methods and detectors.
- Intervals use 1,000 paired group bootstrap draws within class with shared
  draws across seeds. They condition on the fitted models, cutoffs and
  replacement constants. The four suites reuse four cohorts of 1,000
  images. Results are exploratory, with one held-out generator. The 722
  reserved Midjourney images were unused.
- Intact local-scorer, equal-pooling and PPO scores matched the archived
  predictions exactly on replay. Center AUROC and rates matched the prior
  multipatch study within 0.00001.

Run from the repository root with the original attention and PPO feature
caches, local-scorer candidates and study outputs available.

```bash
.venv/bin/python -m doc.patch_selection.intervention.run
.venv/bin/python -m doc.patch_selection.intervention.patch_count
```

[Runner](run.py) · [Per-seed metrics, cutoffs and paired intervals](metrics.json)

The [patch count comparison](patch_count.py) uses the same 2,000 COCO and
Midjourney images, all with three distinct patch locations. It computes
each drop from the intact AUROC for that configuration, averages the drops
across detectors, then divides the local shuffle drop by the global shuffle
drop. Point estimates average 100 shuffles. Each of 1,000 paired bootstrap
draws resamples images within class and reassigns donors within that draw
using 25 permutations shared across branches, methods and seeds.
The [paired intervals](patch_count.json) are exploratory and unadjusted.
