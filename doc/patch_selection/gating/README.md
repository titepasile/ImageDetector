# Global guidance for patch weighting

[Findings](report.md) · [Study plan](plan.json) · [Channel comparison](channel-plan.json) · [Gate and query selections](frozen.json) · [Channel selections](channels.json) · [Cutoffs](thresholds.json) · [Scoring record](scored.json) · [Detailed metrics](metrics.json) · [Gate behavior](gate-behavior.json) · [Timing](latency.json)

This follows the [residual attention sweep](../residual/README.md) using
the same three frozen dual-resolution detectors, inputs and splits. The
same center, high-entropy and overlap-penalized patch coordinates are used
throughout. No crop is acquired sequentially.

## Final concatenation

Let g be the original 128-dimensional global vector, and L the matrix of
selected 128-dimensional projected local vectors. Each method provides
weights w over available locations, with padding masked to zero.

```python
local = (weights[:, :, None] * local_vectors).sum(1)
logits = frozen_fusion_head(torch.cat([global_vector, local], dim=1))
```

The global vector can also condition the weights. Its original value
always occupies the first 128 classifier inputs. The query, key and
gating projections serve only to determine weights. The tests capture
the actual fusion input to check both halves separately.

## Varying the blend per image

The reference is the original content scorer with 50% of its weights and
50% of the equal mean. This frozen scorer already sees the global vector,
the local embeddings, the global and local prediction margins and their
disagreement. The new scalar gates determine the attention fraction α.
The final weight on valid patch i is (1 − α)/n + α wᵢ.

- **Agreement rule** uses α = m / (m + s). The population standard deviation
  of valid local margins is s, and m is its median on training examples
  with more than one location. Each margin is scaled by one fifth.
- **Learned spread gate** fits a sigmoid of a learned bias and signed
  coefficient times s. A separate intercept-only sigmoid tests a learned
  constant.
- **Global scalar gate** takes the global vector and the signed and
  absolute global margin. **Joint scalar gate** adds the mean and spread
  of the local margins and the absolute difference between mean local
  and global margins. Both use a hidden layer with 16 tanh units and a
  sigmoid output.
- **Matched fixed controls** replace each image-dependent α with that
  detector's mean α on validation images that can use multiple locations.
  They keep the original content scorer. This isolates whether varying
  the blend per image helps at roughly the same attention strength.

## Changing the individual patch weights

The second set of modules directly replaces the original content scorer.
Each uses a masked softmax over locations. We evaluate a 50/50 blend with
uniform weighting and, separately, the undiluted scorer.

- **Global query** computes a single 32-dimensional query from g plus a
  learned bias. Keys come from the individual projected local vectors.
  The dot product divided by √32 scores each location. **Shared query**
  uses only a learned query vector common to all images. Its patch scores
  still depend on the local vectors.
- **Global channel gate** uses sigmoid(Wg + b) to gate 32 tanh features
  of each patch before a shared linear readout. **Local scorer** replaces
  the global gate with a learned constant vector. It can adapt patch
  weights using their content alone.

All paired scorers start at uniform weights. The local and shared-query
controls omit global conditioning only in the scorer. The original global
branch remains available for final classification.

## Fitting and evaluation

Only the new modules are trained. Frozen content weights are reused only
in scalar-gate experiments and the original references. The scalar gates
are fitted on the same development training split as the content head.
Each detector uses the 15,740 training images with multiple locations and
all 2,329 validation images. Training runs 15 epochs of binary cross-entropy
on fused logits. We use AdamW, batches of 256, weight decay 0.01, gradient
norm clipping at one and learning rate 0.001 for networks or 0.01 for the
one- and two-parameter models. The earliest minimum validation loss selects
each module. Query and channel scorers are trained at full strength. Equal
mixing is applied at inference. The main initialization is 2026, with
sensitivity runs at 2027 and 2028 for the neural gates and scorers.

Separate thresholds are fixed for 96 detector and weighting combinations
on 1,000 real calibration photos, allowing ten false positives per method.
All test images were previously evaluated in other experiments. Each of
the four suites combines two of the same four cohorts of 1,000 images.
The 722 unassigned Midjourney images remain unused.

The main metric is partial AUROC through 5% FPR standardized to 0.5 at
chance. The count below 0.01 describes very low generated-image scores.
The paired bootstrap uses 1,000 draws of image groups within each class.
Every detector and method shares each draw. For rate intervals the
calibration images are also resampled. Intervals condition on the fitted
models and one held-out generator. The study includes multiple comparisons.
Timing uses a common CPU path with JPEG loading, candidate statistics,
encoding, weighting and fusion. Input preparation computes auxiliary
margins for every method. It excludes cached replay checks.

## Reproduction

Run from the repository root with the [attention feature caches and
heads](../attention/README.md) and the [residual scores](../residual/README.md)
available. These stages run on CPU.

```bash
.venv/bin/python -m unittest doc.patch_selection.gating.test_gating
.venv/bin/python -m doc.patch_selection.gating.train
.venv/bin/python -m doc.patch_selection.gating.channel
.venv/bin/python -m doc.patch_selection.gating.evaluate
.venv/bin/python -m doc.patch_selection.gating.analyze
.venv/bin/python -m doc.patch_selection.gating.benchmark
.venv/bin/python -m doc.patch_selection.gating.report
```

Module weights, histories and individual scores remain under
`outputs/patch-gating/`. Use a clean output directory to repeat training.
The report archives aggregate results in this directory.
