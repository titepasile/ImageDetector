# CNN branch pretraining and learning-rate comparison

Prepared on 2026-12-12. This experiment tests the encoder-pretraining hypothesis
in the [original design](dual_resolution_ai_image_detector_proposal.md), using the
existing small CNNs. It follows the [instability diagnosis](holdout_instability.md).
The completed Midjourney/COCO experiment is retained as historical evidence.

## Questions and matrix

Does independent learning before fusion produce useful branch features that
survive joint classification? Does lowering AdamW's learning rate solve the
problem without pretraining? Does a spectral reconstruction term add value to
masked spatial reconstruction?

| Recipe | Epochs 1–20 | Epochs 21–30 |
| --- | --- | --- |
| `scratch` | Joint classification, original fusion + auxiliary losses | Continue joint classification |
| `supervised` | Separate global and local classifiers, CE weight 1 each; fusion inactive | Transfer both encoders; fresh detector heads; joint classification |
| `masked` | Global classifier as above; local encoder + temporary masked-reconstruction decoder | Transfer both encoders; fresh detector heads; joint classification |
| `masked_spectral` | Same as `masked`, plus spectral loss coefficient 0.1 | Transfer both encoders; fresh detector heads; joint classification |

Cross all four recipes with constant learning rates **0.001 and 0.0003**, and
seeds **17, 29, 43**: **24 runs, 30 epochs each**. No scheduler or early stopping
is used. The lower LR applies to warmup and downstream classification; this
tests the whole recipe's LR, not the separate effects of pretraining and
fine-tuning rates. No ViT or external pretrained model is introduced.

The scratch run additionally saves the best checkpoint from its first ten
epochs, providing a short-budget comparison as well as the 30-epoch control.
These are new controlled runs, not exact continuations of the old checkpoints.
Training dropout is explicitly reseeded per optimizer step to keep local
objective differences from changing the global warmup's randomness.

## What transfers

Each supervised warmup arm has its own encoder, projection, and classifier.
Reconstruction instead connects the local encoder's spatial feature map to a
temporary convolutional upsampling decoder; it has no real/generated local
classifier loss. The global arm receives the same supervised warmup in all
three pretraining recipes.

At the transition, **only encoder weights and BatchNorm buffers transfer**.
Warmup projections, classifiers, and reconstruction decoders are discarded.
The downstream global/local projections, auxiliary classifiers, and fusion
classifier are restored to the same fresh initialization within each seed.
AdamW state is reset at this objective transition. Both encoders remain trainable
throughout downstream classification; there is no additional frozen-head phase
in this first comparison.

The scratch control retains its learned heads and optimizer for all 30 epochs.
This compares complete training strategies, rather than attributing every
difference solely to the reconstruction loss. The clean comparison between
`supervised`, `masked`, and `masked_spectral` shares the transition procedure and
global warmup. A separate frozen-encoder comparison remains a possible follow-up.

Initialization hashes verify identical starting detector weights. Transition
hashes verify fresh heads and identical global warmup encoders across local
objectives at the same seed/LR. Masks have a dedicated RNG; warmup gradient
clipping is separate for the two arms, so local loss scale does not change
global updates through clipping.

## Reconstruction objective

Keep the current local CNN and native **128×128** patch; expose its existing
spatial map before average pooling. The temporary decoder uses convolution and
transposed-convolution upsampling, without input-to-output skip connections.

- Mask exactly **50% of 16×16 blocks**, filling hidden RGB values with
  `[0.485, 0.456, 0.406]`. No resizing of local pixels is introduced.
- Spatial loss is mean RGB L1 **on masked pixels only**.
- The spectral comparison adds `0.1 × L_spectral`, where `L_spectral` is mean
  L1 between `log(1 + abs(rfft2(prediction, norm="ortho")))` and the equivalent
  target spectrum over all channels/frequencies.
- The decoder predicts the full RGB patch. Neither reconstruction errors nor
  decoder features are appended to downstream embeddings.

The spectral coefficient and mask recipe are inherited from the earlier
[implementation proposal](implementation_proposal.md#later-pretraining-and-patch-selection-experiments),
with crop size adapted to the current native-pixel pipeline. This is actual
encoder representation pretraining, unlike the earlier frozen spectral-reference
experiments.

## Data and controlled settings

Use only the existing `data/holdout-midjourney-coco/development.jsonl`:
17,053 training images (9,183 real; 7,870 generated) and 2,329 validation images.
The CLI verifies the frozen development manifest checksum. The trainer rejects
nondevelopment splits, Midjourney, and COCO before opening image files.
There are no calibration or final-test commands in the new launcher.

**Reconstruction uses both real and known-family generated training images**,
with no class target in the reconstruction objective. This keeps the image
inventory and number of encoder updates matched to supervised warmup. Existing
class/family/group weights also weight reconstruction examples. It is not
real-only anomaly-model training. Validation images never contribute gradients,
reconstruction fitting, or normalization fitting for the linear probes.

Retain the existing model width/depth, batch size 16, one local patch,
shared-square geometry, two-pixel border trim, AdamW weight decay 0.0001,
gradient clipping 5, deterministic FP32, and downstream loss:

```text
CE(fusion) + 0.2 × CE(global auxiliary) + 0.1 × CE(local auxiliary)
```

The two auxiliary classifiers are freshly initialized at the transition and
remain active during joint training. All configurations visit the same images
in the same order and use matched crop epochs within each seed. The budget is
matched in epochs/image visits, **not in FLOPs**: reconstruction and gradient
diagnostics have additional cost. Record timing instead of claiming equal compute.

## Measurements and interpretation

Every epoch records global/local/fused validation AUROC and macro-generator
AUROC, raw/projected feature variance, zero-unit fraction, and covariance
effective rank. An inactive unit is zero on every example in the validation
cohort, not necessarily on every possible input.

The first eight training batches each epoch additionally record encoder gradient
norms and **actual AdamW update norms**. During joint training they separate
fusion gradients from the weighted local auxiliary gradients. These measurements
can identify when representation learning diverges rather than inferring its
history from final checkpoints.

At epochs 20 and 30, fit fixed standardized logistic-regression probes on frozen
raw encoder features, using up to 384 real and 64 images per known generator
from the training split. Select those images by a stable sample-ID hash and use
fixed center crops. Evaluate on the full development-validation split. Probe
weights are diagnostic only and never initialize the detector. This measures
local representation quality even when a reconstruction run's temporary local
classifier is untrained. Warmup fused scores are likewise diagnostic only.

Primary checkpoint selection uses fused development **macro-generator AUROC
within epochs 21–30 for every recipe**, including scratch. Save both best and
last checkpoints. Report seed mean, sample standard deviation, and worst seed,
alongside per-seed branch performance and frozen-feature probes. Feature activity
alone is not success; useful local discrimination must survive joint training
and improve the fused detector relative to the LR control.

Three seeds make this a pilot, not a precise estimate of collapse probability.
The old test set has already been examined. These development results do not
establish a fresh generalization claim; reserve untouched evaluation data before
a later confirmatory comparison.

## Commands and artifacts

Prepare the immutable full plan without training:

```bash
.venv/bin/python -m scripts.run_branch_experiment
```

Launch the prepared matrix and generate its report:

```bash
.venv/bin/python -m scripts.run_branch_experiment --execute
```

Rebuild the report after all runs complete:

```bash
.venv/bin/python -m scripts.run_branch_experiment --stage report --execute
```

Default output is `outputs/branch-pretraining-lr/`, with folders
`seed-17/lr-0.001/masked`, etc. Each run stores its resolved config, source
snapshot, inventory, initialization/transition evidence, epoch metrics,
development predictions for the selected checkpoint, frozen-feature probes,
MLflow run ID, checkpoints, and a completion summary. The launcher records
artifact checksums and refuses to reuse a changed plan.

Completed commands can be skipped safely on relaunch. An interrupted individual
run can resume at an epoch boundary **into a new directory** with the same
recipe, seed, rate, and phase lengths, adding `resume=/path/to/last.pt` to
`scripts.train_branches`. Exact resume rejects source/config/inventory changes;
the launcher does not automatically substitute resumed directories into its
immutable matrix. Keep the original plan and record any recovery separately.

Tests cover mask correctness, gradients reaching the actual encoder, exclusion
of temporary heads from transfer, matched global warmup across local objectives,
development-only guards, all four recipes, and exact resume before, at, and
after the phase transition. A short GPU/data smoke validates execution; its
scores are not experiment findings.

## Preparation validation

On 2026-12-12, **all 48 regression tests passed**, including the CUDA routing and
DataLoader worker checks. The GPU preflight also passed all **eight recipe/LR
combinations**, using 24 training and 24 validation images, one warmup epoch,
and one joint epoch. Paired initialization, common global warmup, and fresh-head
transfer checks passed. These tiny-run scores are not quality measurements.

[Portable validation evidence](branch_pretraining_validation.json) records the
source digests and regression-log checksum. Local preflight artifacts are under
`outputs/branch-pretraining-smoke-20261212/`.

The full 24-run plan is stored at `outputs/branch-pretraining-lr/plan.json`.
**Launched on 2026-12-12 at 03:51:24 CET**, as the persistent user service
`image-detector-branch-pretraining.service`. The first configuration is
`seed-17/lr-0.001/scratch`; GPU training was verified after startup.
Launch metadata and the aggregate log are at
`outputs/branch-pretraining-lr/launch.json` and
`outputs/branch-pretraining-lr/launcher.log`. The validation JSON above records
the earlier preparation state, before the full experiment was launched.

All **24 runs / 720 epochs completed** on 2026-12-12. The
[development results](branch_pretraining_results/report.md),
[per-seed metrics and probe summaries](branch_pretraining_results/report.json),
and [original training plan](branch_pretraining_results/plan.json) are archived.
The subsequent calibration and holdout evaluation also completed; see the
[holdout findings and comparison figure](branch_holdout_results.md).

To reproduce the GPU preflight, choose a fresh output directory:

```bash
.venv/bin/python -m scripts.check_branch_experiment \
  --output outputs/branch-pretraining-smoke-new --device cuda
```
