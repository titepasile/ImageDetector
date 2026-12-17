# Selecting native local patches at inference

The first three experiments use the same frozen dual-resolution scratch checkpoints
(seeds 17, 29 and 43, learning rate 0.0003). The PPO studies use seed 17 alone.
The attention studies return to all three detectors.
Selection uses a grid of up to 25 native 128×128 patches in the standard
shared square. The global input stays
fixed. Grayscale Shannon entropy ranks candidates independently of the labels.

- [Development validation](validation/report.md) compares entropy, texture,
  random selection and the center at the original decision thresholds.
- [Holdout comparison](holdout/report.md) evaluates the original center,
  highest and lowest entropy, a random patch, and two ways to average a
  pair of projected local features. Results cover all four overlapping
  Midjourney and COCO suites, with separate calibration and a comparison
  using the original thresholds.
- [Patch count and diversity](multipatch/report.md) compares 21 ways to
  pool local features. On COCO and Midjourney, eight patches selected
  with an overlap penalty reached 0.96121 AUROC. Center plus the best
  remaining patch and a third selected with the penalty reached 0.96073.
  The paired interval for their difference includes zero.
- [Learned patch selection](rl/report.md) compares fixed-budget and adaptive
  PPO with the same heuristics and a confidence-based stopping rule. On
  COCO and Midjourney, the primary adaptive policy used 3.65 patches on
  average and scored 0.94692 AUROC. The three-patch heuristic scored
  0.95311 on the same detector.
- [Reward comparison and oracle search](rewards/report.md) tests six
  adaptive policies and measures how much location selection, stopping
  and pooling could improve if labels were available. The three-patch
  threshold reward and BCE were nearly tied on partial AUROC.
- [Learned patch pooling](attention/report.md) holds the three heuristic
  locations fixed and learns their weights. Full attention improved mean
  partial AUROC through 5% FPR from 0.76350 to 0.77590 on COCO and
  Midjourney. The change in overall AUROC was inconclusive.
- [Residual attention](residual/report.md) mixes learned weights with
  equal weights. Validation selected 50% for both attention variants.
  With the full head, the blend reduced Midjourney scores below 0.01
  from 60 to 41 per 1,000 and reached 0.77175 partial AUROC.
- [Global gates and cross-attention](gating/report.md) tests whether
  the global branch helps choose weights before the original final
  concatenation. The global scalar gate matched its fixed control's
  decisions. A local patch scorer with 50% equal weighting reached
  0.77450 partial AUROC on COCO and Midjourney.
- [Local scorer sweep](local_scorer/report.md) varies the share of
  learned patch weights. Validation selected 60%. This reached 0.96221
  AUROC and 0.77638 partial AUROC on COCO and Midjourney, with 10 more
  generated scores below 0.01 per 1,000 than equal weighting.
  [Opt-in inference](local_scorer/README.md) preserves the final
  concatenation and uses a separate cutoff for each detector.
- [Branch interventions](intervention/report.md) zero, replace or shuffle
  one vector at final fusion. On COCO and Midjourney, zeroing local features
  cut the selected scorer's AUROC from 0.96221 to 0.60773. Zeroing global
  features gave 0.96324 but hurt in-domain ranking.

On COCO and Midjourney, the highest-entropy patch improved fused AUROC
from 0.9443 to 0.9523. Center plus highest entropy reached 0.9571. The
lowest-entropy patch scored 0.9037. This benchmark was previously evaluated,
and the comparison covers one held-out generator.

## Reproduction

The first two reports include commands to copy archived scripts to ignored
run directories and reproduce the corresponding results. Run them in the
project environment with the original data, training runs and
[branch holdout evaluation](../branch_holdout_evaluation.md) available.
Use a clean output directory for a fresh run. The holdout runner verifies
and reuses completed stages when their checksums match.

The [multipatch instructions](multipatch/README.md), [PPO pilot](rl/README.md),
[reward study](rewards/README.md), [attention study](attention/README.md),
[residual attention study](residual/README.md), [gating study](gating/README.md)
and [local scorer sweep](local_scorer/README.md)
run each study from its archived modules.

Model binaries, image files and per-image predictions stay local. The
[verification record](holdout/verified.json) covers the original run files,
including generated Markdown and untracked predictions. The archived
Markdown adds setup commands and omits links to those local predictions.
