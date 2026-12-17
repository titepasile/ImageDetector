# Adaptive local patch selection with PPO

[Results](report.md) · [Training settings](training-plan.json) · [Selected policies](policies.json) · [Thresholds](thresholds-frozen.json) · [Metrics](metrics.json) · [Validation timing](latency.json) · [Holdout timing](holdout-latency.json)

This pilot trains a selector around one fixed detector. It uses the existing
seed-17 scratch checkpoint (learning rate 0.0003, selected epoch 26) and a
single policy initialization seed of 2026. Detector weights and batch
normalization statistics stay frozen. Compare these results with the seed-17
rows of the [earlier multipatch experiment](../multipatch/report.md).

## Environment

The agent starts with the global view and the native 128×128 center patch.
Up to 25 locations come from the same shared-square grid used in the earlier
experiment. Each action either requests a previously unseen location or stops.
The environment masks unavailable and previously selected locations and
terminates on exhaustion or at the budget. It always counts the center
toward the reported cost.

Each candidate gets eight values describing grayscale entropy, texture
(mean adjacent intensity change), relative x and y, distance from center,
maximum overlap, previous selection and validity. The context includes the
128-dimensional global vector, mean of observed 128-dimensional local
vectors, global/local/fused class margins, absolute fused margin, remaining
budget, count and mean candidate statistics. The policy never receives
labels or unobserved local embeddings. Its value estimate depends only on
the observed state.

The policy uses a shared candidate scorer and a separate stop probability.
Training samples from their joint distribution. Evaluation stops when
the stop probability reaches 0.5 and otherwise takes the highest-ranked
valid location. The detector averages the selected projected features
before fusion. A paid action receives

```
reward = previous binary cross-entropy - updated binary cross-entropy - cost
```

The stop action yields zero. The return uses no discount and therefore
equals the change in log loss from the center minus all extra patch costs.
The fixed-count agents disable stopping. The three adaptive policies
start from the validation-selected eight-patch agent with a fresh stop
gate. The primary agent uses a cost of 0.005. The other costs, 0.001 and
0.02, probe sensitivity. The training objective is a surrogate for ranking
and low false-positive detection.

## Training and evaluation

Of 17,053 development training images, 15,740 had a choice of locations.
Training uses those examples once per epoch for eight epochs per policy.
Each PPO update uses complete on-policy episodes, a clipped probability
ratio, a critic trained on undiscounted returns, and an entropy bonus.
The selected epoch minimizes validation log loss plus the patch penalty on
all 2,329 development validation images. Single-location examples remain in
all evaluations.

The confidence control takes center, the best remaining entropy patch,
and then the highest entropy minus overlap. It stops when the absolute
fused logit margin exceeds or equals a cutoff selected on development
validation with the primary agent's penalty. It selected [3.5](confidence.json)
from cutoffs between 0 and 12 in steps of 0.25. Fixed reference policies use the same selection
rules as the earlier experiment.

The code caches float32 projected embeddings for simulation and rechecks
the detector's normal forward path. The live CPU benchmark bypasses the
cache for timed predictions. It reads files and computes local features
only when requested. Static methods may batch their local patches, while
adaptive methods and PPO evaluate sequentially. The benchmark checks
the live selections and scores against cached inference after timing.
Each method gets four warmup images per benchmark. The validation sample
uses 96 images with all 25 locations available. The holdout sample uses
48 COCO photos and 48 Midjourney images.

## Reproduction

Run these commands from the repository root in the project environment
with the original data and checkpoint available. The archived run used
CUDA to build the cache and two CPU threads for policy training and live
timing. The cache also supports `--device cpu`.

```bash
.venv/bin/python -m unittest doc.patch_selection.rl.test_policy
.venv/bin/python -m doc.patch_selection.rl.cache development calibration --device cuda
.venv/bin/python -m doc.patch_selection.rl.train
.venv/bin/python -m doc.patch_selection.rl.evaluate calibration
.venv/bin/python -m doc.patch_selection.rl.cache test --device cuda
.venv/bin/python -m doc.patch_selection.rl.evaluate test
.venv/bin/python -m doc.patch_selection.rl.analyze
.venv/bin/python -m doc.patch_selection.rl.benchmark
.venv/bin/python -m doc.patch_selection.rl.benchmark --holdout
.venv/bin/python -m doc.patch_selection.rl.report
```

The local directory `outputs/patch-rl-seed17/` holds the controller weights,
feature caches, per-image results and training histories. Existing stages
are reused on rerun. A fresh run requires a clean output directory.
Test cache creation checks for a frozen policy inventory and calibration
record. The reporting script archives the aggregate evidence here.
