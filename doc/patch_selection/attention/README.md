# Learning to pool three fixed patches

[Results](report.md) · [Training plan](plan.json) · [Selected epochs and histories](frozen.json) · [Thresholds](thresholds.json) · [Scoring record](scored.json) · [Metrics](metrics.json) · [Score tails](tails.json) · [Runtime](latency.json)

This experiment follows the [oracle analysis](../rewards/report.md). A separate
small pooling head is trained for each existing detector checkpoint. Every
encoder, projection, classifier and batch normalization statistic stays
frozen. The underlying classifiers are the same scratch models with learning
rate 0.0003 and detector seeds 17, 29 and 43 as in the
[multipatch study](../multipatch/README.md). No inference default changes.

## Inputs and pooling

Every comparison uses the original center, highest remaining grayscale
entropy patch, and a third patch maximizing entropy minus maximum overlap
fraction. The global view and all 128×128 RGB patch coordinates are fixed
across methods. The modules receive projected vectors only for the selected
locations. Missing positions have zero weight. On single-location images
all methods return exactly the same score.

A shared linear layer with 32 tanh units and a scalar readout scores each
patch. A masked softmax over locations gives nonnegative weights summing to
one. The readout starts at zero for equal initial weights. The unchanged
fusion classifier receives the weighted mean of local vectors alongside
the global vector. The study compares four ways of forming the mean.

- **Equal mean** is the original unweighted reference.
- **Fixed slot weights** learn three shared logits for the center, high
  entropy and third positions. They are constant across images.
- **Content attention** sees the projected 128-dimensional local vector,
  global vector, local and global generated-minus-real margins divided by
  five and their absolute difference. It has 8,352 parameters.
- **Full attention** adds entropy in bits minus 6.5 and the x and y offsets
  divided by the largest absolute offset in the candidate grid. This
  removes the direct scale of the offsets. It has 8,448 parameters.

The global vector conditions all three local scores. The scorer has no
access to a label, oracle output, generator identifier or other unselected
patch vectors. Entropy still determines the same selected patches when the
pooling head omits entropy as an input.

## Fitting and evaluation

Training optimizes binary cross-entropy on the final fused margin. Gradients
flow through the frozen fusion head into the pooling weights. Each run uses
15 epochs on the 15,740 training images with at least two valid locations,
batches of 256, AdamW with 0.01 weight decay and gradient norm clipping at
one. The learning rate is 0.001 for the attention modules and 0.01 for the
three slot logits. The lowest log loss on all 2,329 validation images
selects the epoch, with earliest ties. The main initialization is 2026.
Full attention also runs with initializations 2027 and 2028 as sensitivity
checks. No selection or ensembling across initializations is performed.

Each detector and method gets a separate cutoff with 10 false positives
on 1,000 calibration photos. These are locked before test feature extraction
for the two additional detectors and before scoring any new test pooling
head. The seed-17 caches and all four suites had been used in earlier
experiments. No extra Midjourney images were included.

The primary comparison is the mean of three paired full-attention minus
equal-mean AUROC differences on COCO and Midjourney. The standardized partial
AUROC through 5% FPR is secondary. It uses linear interpolation at the
boundary with chance mapped to 0.5. For 1,000 paired bootstrap replicates the
same sampled image groups are used across methods and detector seeds,
resampling real and generated groups independently. For each replicate the
differences are averaged over detectors before taking percentiles. The rate
intervals in the report also resample the calibration cohort with shared
draws. Intervals condition on these trained models and this generator.
Each suite has 1,000 images of each class, with cohorts reused across suites.
Detector scores are uncalibrated. The check of the lowest generated scores
is exploratory. Latency is measured on CPU with four warmups per combination.

## Reproduction

Use the project environment from the repository root with the original
three checkpoints, data and [seed-17 pilot feature caches](../rl/README.md)
present. The feature stages reuse that pilot's candidate metadata and
seed-17 vectors and encode the selected patches for the other detectors.
Use a clean output directory for a fresh run. CUDA was used for feature
extraction. CPU is also supported with `--device cpu`.

```bash
.venv/bin/python -m unittest doc.patch_selection.attention.test_attention
.venv/bin/python -m doc.patch_selection.attention.features development calibration --device cuda
.venv/bin/python -m doc.patch_selection.attention.train
.venv/bin/python -m doc.patch_selection.attention.evaluate calibration
.venv/bin/python -m doc.patch_selection.attention.features test --device cuda
.venv/bin/python -m doc.patch_selection.attention.evaluate test
.venv/bin/python -m doc.patch_selection.attention.benchmark
.venv/bin/python -m doc.patch_selection.attention.analyze
.venv/bin/python -m doc.patch_selection.attention.report
```

The local directory `outputs/patch-attention/` holds feature caches, learned
modules and per-image predictions and weights. The reporting step saves
aggregate measurements, the comparison figure and Markdown here.
