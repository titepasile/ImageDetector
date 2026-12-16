# Diversity and patch count at inference

[Results and paired comparisons](report.md) · [Aggregate metrics](metrics.json) · [Evaluation plan](plan.json) · [Thresholds](thresholds-frozen.json) · [Independent checks](verified.json)

This follow-up reuses the three frozen detectors, 1,000 calibration images and
four overlapping suites from the [first patch evaluation](../holdout/report.md).
Fused AUROC on COCO and Midjourney is the primary measure. The shared global
view, native patch size, checkpoint weights and fusion head stay fixed.

## Selecting local evidence

Each candidate is a 128×128 patch on the original grid of up to 25 positions.
The image is converted to grayscale for ranking. The encoder receives RGB
pixels. Entropy is measured in bits from a 256-bin intensity histogram.

- **Top** takes the highest entropies at distinct locations.
- **Spaced** starts with the highest entropy, then subtracts one bit times
  the largest fraction of area shared with a previously selected patch.
  For example, 50% maximum overlap costs 0.5 bits. Disjoint patches incur
  no penalty. This coefficient was fixed before scoring.
- **Random** uses a deterministic permutation based on the sample ID. The
  same order is used across model seeds and patch counts.
- **Centered combinations** keep the center and choose the highest-entropy
  remaining location. The third patch is either random among the remaining
  locations, next in the entropy ranking or chosen with the overlap penalty
  relative to the first two. The fourth spaced patch uses all three previous
  locations to compute its penalty.
- **Previous center plus highest** reproduces the earlier method exactly.
  If the center is already highest, it contributes just once. This makes
  center plus best distinct the direct comparison for adding a third patch.

A location is used at most once. When an image has too few candidates all
available patches are used. All methods pool by equal mean of projected
local features before fusion. Each candidate is encoded once per image
and model, and its features are reused across all methods.

## Reproduction

Use the project environment from the repository root with the original
training runs, source archives and holdout data available. CUDA was used
for the archived run. For a CPU reproduction select `--device cpu` in a
clean run directory. The evaluation reuses completed stages only when
checksums and the plan match.

```bash
.venv/bin/python -m unittest doc.patch_selection.multipatch.test_multipatch
.venv/bin/python -m doc.patch_selection.multipatch.evaluate --device cuda
.venv/bin/python -m doc.patch_selection.multipatch.analyze
.venv/bin/python -m doc.patch_selection.multipatch.render
.venv/bin/python -m doc.patch_selection.multipatch.verify
```

The run writes detailed per-image scores, coordinates, entropy values,
per-generator results and bootstrap estimates under
`outputs/patch-diversity-holdout/`. The archived plan, metrics and thresholds are
copies of the corresponding files from that directory. The verification
step recomputes all seed-level AUROCs from ranks, rechecks the decisions
and checks that the training checkpoints are unchanged.
