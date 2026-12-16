# Selecting native local patches at inference

These experiments use the same three frozen dual-resolution scratch checkpoints
(seeds 17, 29 and 43, learning rate 0.0003). Selection uses a grid of up to
25 native 128×128 patches in the standard shared square. The global input stays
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

The [multipatch instructions](multipatch/README.md) run the follow-up
directly from its archived modules.

Model binaries, image files and per-image predictions stay local. The
[verification record](holdout/verified.json) covers the original run files,
including generated Markdown and untracked predictions. The archived
Markdown adds setup commands and omits links to those local predictions.
