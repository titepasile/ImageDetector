# Oracle search and reward comparison

[Results](report.md) · [Plan](plan.json) · [Validation histories](frozen.json) · [Calibration](thresholds.json) · [Scoring record](scored.json) · [Metrics](metrics.json) · [Oracle](oracle.json) · [Diagnostics](diagnostics.json) · [Latency](latency.json)

This follows the [PPO pilot](../rl/README.md) with the same seed-17 detector,
25-location grid, 128×128 native RGB patches, observations, masking, actor,
critic and pooled projected local vectors. The global branch and all detector
weights stay frozen. The pilot had already used this benchmark. All four
suites share existing cohorts. The additional 722 Midjourney images remain
outside this experiment.

## Oracle search

The first pass uses only the pilot’s test data and recorded actions. Labels
are available to oracles. Each one maximizes the signed detector margin
independently per image, increasing the generated scores and decreasing
the real scores. All diagnostic rates use the original adaptive cutoff.
The search returns several distinct quantities.

- **Exact size** examines every center-containing subset of the requested
  size, using all valid patches if the grid is smaller. **Best set** takes
  the best result across sizes up to a given budget. Sets at successive
  budgets can be different. The number of combinations per image with
  n valid patches is the sum of C(n−1, j) for j from 0 through min(7, n−1).
- **Best stop** picks a prefix of a previously acquired sequence. On a
  stopped trajectory the search cannot request future locations.
- **Subset with center** and **any subset** exhaustively re-pool the
  acquired vectors with equal weights, keeping or relaxing the center
  constraint. Empty sets are excluded. These are ceilings for discrete
  subset selection, with no claim of optimality for arbitrary weights.
- **One-step deviations** try each unused valid location given the
  observed prefix. Uniform random expectations use each image's fraction
  of successful actions. Counts for stopped cases consider only grids
  with a valid next location.

The first layer of the frozen fusion head is affine. Averaging its
preactivations for individual patches gives the preactivation for their
mean. The C++ enumerator sums these 128-dimensional vectors in float64,
applies ReLU, and takes the difference of the output rows divided by the
count. The final bias cancels when comparing subsets for one image.
PyTorch rescores the winning subsets in float32. A separate unit test
compares against direct full-head enumeration on small grids.

## Training

Each policy starts with the validation-selected fixed eight-patch pilot
and a fresh stop gate. The pilot implementation collects on-policy
rollouts. Alternative utilities replace the rewards for those same actions
before the PPO update. Labels are used only for training rewards and
evaluation. An agent never observes unrequested embeddings or oracle
predictions. The oracle outputs do not enter training or checkpoint selection.

All policies start at center. A new patch at extra step t, counting from
one, earns the change in utility minus the acquisition cost. STOP earns
zero, the discount is one and no location repeats.

| Objective | Utility at margin z | Budget | Cost per extra patch |
| --- | --- | --- | --- |
| BCE | Negative binary cross-entropy | 3 or 8 | 0.005 |
| Threshold | q for generated, −2q for real | 3 or 8 | 0.005 |
| Threshold with rising cost | Same threshold utility | 8 | 0.005 × (1 + 0.5 × (t − 1)) |
| Rank | Fraction of opposite-class training centers correctly ordered, half credit for ties | 8 | 0.005 |

Here q = sigmoid((z − τ) / 0.5). The reward boundary τ comes from the
99th percentile of center margins on training photos. It is independent
of the final per-policy calibration cutoffs. The rank references use
training center margins only. The absolute cost, temperature, false
positive weight and rising slope are pilot choices. Utility scales differ
and the ranking agent can have very little room for improvement.

All six policies use seed 2026. Training uses the 15,740 examples with a
choice of locations for eight epochs, 512 examples per rollout batch,
three PPO updates and 512 transitions per minibatch. Each epoch is scored
greedily on all 2,329 development validation images. Selection maximizes
standardized partial AUROC through 5% FPR minus 0.005 per extra patch,
taking the first epoch on ties. This common criterion also applies to
the rising-cost agent. The original pilot selected on log loss plus
cost. The new BCE-8 control and that pilot therefore use different
epochs of the same training procedure.

## Evaluation and checks

Each policy gets a separate threshold from 1,000 calibration photos.
The code locks thresholds before scoring the newly trained policies.
The original pilot capped at three keeps the eight-patch observation and
forces a stop after three. This reproduces the pilot's original prefixes.
All reported patch counts include the center and reflect grid exhaustion.

The primary contrast is threshold versus BCE with a three-patch limit on
COCO and Midjourney. The primary metric integrates the ROC curve to 5%
FPR with linear interpolation and standardizes the area so chance is 0.5
and the maximum is 1. The bootstrap resamples image groups within each
class. Identical draws apply to every policy. Each group has one image.
The metrics file gives both fixed-cutoff and resampled-calibration rate
intervals. Intervals are unadjusted and conditional on the trained models.

Diagnostics use the absolute difference between the global margin and mean
individual local margins, and population variance of those local margins.
The first stopping signal is negative log stop probability, increasing
with willingness to continue. It excludes exhausted grids. Within-stratum
AUROC weights strata by possible ID/OOD pairs, matching on candidate count,
absolute fused center margin in half-logit bins and optionally exact image
dimensions. Empty common support gives a null estimate.

Timing uses two CPU threads, batch one, four warmups, and the same 48
COCO and 48 Midjourney images as the pilot. Method order is randomized.
Each prediction reads the JPEG and builds views, obtains candidate
statistics when needed, runs live local encoding on demand and fuses.
The timer excludes the subsequent action and score checks.

## Reproduction

Use the project environment from the repository root. First reproduce
the [pilot](../rl/README.md) through test evaluation to provide its caches,
trained policies and per-image results. The oracle requires g++ with
OpenMP. It compiles its search routine in a temporary directory. All
stages here run on CPU.

```bash
.venv/bin/python -m unittest doc.patch_selection.rewards.test_rewards doc.patch_selection.rl.test_policy doc.patch_selection.multipatch.test_multipatch
.venv/bin/python -m doc.patch_selection.rewards.oracle
.venv/bin/python -m doc.patch_selection.rewards.train
.venv/bin/python -m doc.patch_selection.rewards.evaluate
.venv/bin/python -m doc.patch_selection.rewards.benchmark
.venv/bin/python -m doc.patch_selection.rewards.analyze
.venv/bin/python -m doc.patch_selection.rewards.diagnostics
.venv/bin/python -m doc.patch_selection.rewards.report
```

Model weights, selected sets and individual predictions remain local in
`outputs/patch-rewards-seed17/`. Use a clean output directory to retrain.
The training plan and calibration records bind the local run to the
detector, features, policy files and scoring code. Reporting copies
aggregate files to this directory. Timing varies with machine load.
