# Frozen local scorer with residual pooling

[Results](report.md) · [Sweep and intervals](tables.md) · [Model and cutoff metadata](candidates.json) · [Live verification](replay.json)

## Try a detector

From the repository root, with the locally exported candidates available, run

```bash
.venv/bin/python -m doc.patch_selection.local_scorer.predict --seed 17 data/coco2017/val2017/000000100582.jpg
```

Supply one or more image paths. Choose seed 17, 29 or 43 explicitly. The
example uses the first detector. Each seed has its own weights and cutoff.
The regular detector and its inference defaults are unchanged.

The command reads `candidates.json` and the corresponding `candidate-<seed>.pt`
from `outputs/patch-local-scorer/`. Use `--folder` to point to a copy of
these two files. Inference needs the repository code and environment but
no original checkpoints, feature caches or study datasets.

Each JSON line includes the generated-image score, threshold, decision
and selected crops. Boxes give x, y, width and height in pixels after EXIF
orientation. The decision is generated when the score reaches the cutoff.
Treat the score as a ranking statistic. The 1% calibration FPR does not
generalize automatically to new sources. Images with a short side below
128 pixels receive a global-only score and null threshold and decision.
The experiment provides no operating point for that case.

## How it works

The detector sees the same shared square as in the previous studies.
The local branch reads the native 128×128 center, the highest-entropy
remaining patch, then the patch maximizing luminance entropy minus its
largest fractional overlap with either earlier patch. Selection uses the
existing grid and tie handling. If the grid collapses to a single
location, that location receives weight one.

The frozen [local scorer](../gating/channel.py) applies a shared network
to each projected local vector. It uses 32 tanh units, learned channel
weights shared across images and a scalar readout. A masked softmax
over valid patches gives the learned weights. The final weight on patch
i is 0.4 / n + 0.6 × learned_weight_i for n valid patches. Each of three
patches therefore retains at least 13.33% of the local contribution.

The global branch enters the final decision through the original
concatenation. Both 128-dimensional projections and the classifier stay
frozen.

```python
pooled = (weights[:, :, None] * local_vectors).sum(1)
logits = detector.fusion_head(torch.cat([global_vector, pooled], dim=1))
```

## CPU verification

The study sets a separate threshold for each configuration using 1,000
real calibration photos. It places the cutoff immediately above the
11th highest score. Float rounding between cached features and batch-one
CPU inference changed one calibration decision on detector 43. Export
recomputes each cutoff from the same 1,000 images through the CPU path.
All three cutoffs moved by less than 0.0000005 and reproduced every
calibration decision, including exactly ten false positives per detector.

Verification checked that substituting the CPU cutoffs on all 4,000
cached test scores per detector changed no decisions. Live inference
matched the cached decisions for 50 random images from each of the four
test cohorts, 600 predictions across three detectors. We separately
checked each seed’s ten closest images to its threshold in each of
calibration and test. The largest absolute difference in any checked
score or patch weight was below 0.000004. With two CPU threads, timing
after four warmup images per detector was 26.3 ms median and 36.3 ms p90
including image loading and excluding model startup.

## Reproduce

Use the original [attention caches](../attention/README.md) and
[gating study](../gating/README.md) outputs, frozen detector checkpoints
and holdout manifests. No additional training is required. The modules
write under `outputs/patch-local-scorer/`. Start with a clean output
directory for an independent run. The evaluation verifies the original
scores wherever the two sweeps overlap and checks the selection and
calibration records before test scoring.

```bash
.venv/bin/python -m unittest doc.patch_selection.local_scorer.test_local_scorer
.venv/bin/python -m doc.patch_selection.local_scorer.evaluate
.venv/bin/python -m doc.patch_selection.local_scorer.analyze
.venv/bin/python -m doc.patch_selection.local_scorer.export
.venv/bin/python -m doc.patch_selection.local_scorer.verify
.venv/bin/python -m doc.patch_selection.local_scorer.report
```

The report command refreshes the figure, measurement tables and
aggregate JSON files here. The interpretation in [report.md](report.md)
describes the archived run. Model binaries and individual scores stay
in the ignored output directory.
