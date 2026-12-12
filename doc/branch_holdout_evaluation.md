# Holdout evaluation of branch pretraining and learning rate

Evaluation started on 2026-12-12 at 23:32:10 CET using
`image-detector-branch-holdout.service`. Results are written separately from
training under `outputs/branch-pretraining-lr-holdout/`.

**Completed at 23:45:41 CET**: all 24 calibration passes, all 24 test passes,
and the four 1,000-resample bootstrap calculations finished successfully.
See the [findings and comparison figure](branch_holdout_results.md).

## Fixed evaluation protocol

- Evaluate all **24** completed models: four training recipes, two learning
  rates, and three seeds. No model is excluded based on test performance.
- Use each run's existing `best.pt`, selected by development macro-generator
  AUROC in epochs 21–30. Verify training artifact checksums, selected epoch and
  metric, and the image-loading/model/inference code against the saved source
  archive. Copy the checkpoint into the evaluation directory; leave training
  weights, development predictions, and training reports unchanged.
- Score **1,000 separate ID real calibration images** per model. Select the
  threshold conservatively at an empirical calibration FPR of at most **1%**,
  with `score >= threshold` considered generated. These scores are not calibrated
  class probabilities.
- Finish all 24 calibration passes and freeze all threshold/checkpoint/cohort
  hashes before the first test inference. Record that barrier in
  `thresholds-frozen.json`. No threshold adjustment uses test outcomes.
- Score the **4,000 unique test images** per model once, then assemble the four
  overlapping 2,000-image suites below.

| Suite | Real images (1,000) | Generated images (1,000) |
| --- | --- | --- |
| `id` | ID camera images | Six known generator families |
| `generator_ood` | ID camera images | Held-out Midjourney |
| `real_ood` | External COCO images | Six known generator families |
| `both_ood` | External COCO images | Held-out Midjourney |

The manifests and cohort checksums are inherited from the original
Midjourney/COCO protocol. There is no new image collection or split modification.

Report AUROC, macro-generator AUROC, average precision, false-positive rate,
detection rate (TPR), balanced accuracy, confusion counts, generator breakdowns,
and metadata-matched subset support. Aggregate by averaging the three seeds'
metrics, not their predictions. Show sample standard deviation across seeds.

Use **1,000 paired group-bootstrap resamples** within each suite. The explicit
comparison reference is `lr-0.0003/scratch`, chosen from development results
before this evaluation. Confidence intervals condition on fitted models and
frozen thresholds; they do not include calibration uncertainty.

## Interpretation limits

This is a follow-up evaluation on an **already opened benchmark**, not a fresh
untouched holdout. It measures these fixed checkpoints on the existing cohorts;
it does not undo prior exposure to that benchmark. The original content,
resolution, source, and compression confounds still apply. Metadata-matched
subsets may have little or no shared support. The target 1% calibration FPR is
not a guarantee of 1% FPR on either test real-image domain.

## Reproduction and verification

```bash
.venv/bin/python -m scripts.eval_branch_holdout --execute
```

Without `--execute`, the script only validates and freezes the evaluation plan.
Completed inference passes are checksum-verified and skipped on relaunch. A
changed plan or threshold requires a new output directory. After all test passes,
the script writes `report.json`, `report.md`, and `finished.json` and verifies
that the original training checkpoints remain unchanged.

Before launch, **23 holdout/inference regression tests passed**, including the
all-calibrations-before-test barrier, immutable thresholds, checkpoint copying,
the explicit bootstrap reference, existing metric tests, and checkpoint reload.
