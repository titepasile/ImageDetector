# Investigating the dual detector's seed instability

Investigated on 2026-12-12, after the [holdout findings](holdout_results.md) were
committed and pushed as `9bffa12`.

**The weak fits fail to learn useful local discrimination and effectively fall
back to their global branch. Learning-rate sensitivity is the leading actionable
candidate; the exact late-training trigger has not been established.** Inactive
projection units and small local gradients accompany the failure, but are not
by themselves proof of its original cause.

The completed production experiment is unchanged. Six saved checkpoints were
probed using the 2,329 development-validation images, followed by seven short
development-only training replays and frozen-feature classifier probes. No COCO,
Midjourney, calibration, or final-test images were scored. All checkpoint hashes
remained unchanged. These are post-hoc diagnostics, not new holdout results.

## Where the difference appears

All three plain-dual global heads perform similarly. The local branch is where
the successful and weak fits diverge:

| Seed | Global-head AUROC | Local-head AUROC | Fused AUROC | Inactive local projection units |
| --- | ---: | ---: | ---: | ---: |
| 17 | 0.689 | **0.958** | **0.970** | 1/128 (0.8%) |
| 29 | 0.694 | 0.520 | 0.695 | 101/128 (78.9%) |
| 43 | 0.697 | 0.540 | 0.708 | 87/128 (68.0%) |

These are development-validation AUROCs from the selected checkpoints, not the
previous test-table values. An inactive unit means its post-ReLU output was zero
for every image in this validation cohort; it does not establish permanent
inactivity on every possible input. Mean per-feature standard deviation after
the local projection is 0.470, 0.047, and 0.117 respectively.

Replacing one branch's projected features with its cohort mean gives a direct
dependence check without changing the classifier weights:

| Seed | Normal fusion | Constant local branch | Constant global branch |
| --- | ---: | ---: | ---: |
| 17 | 0.970 | 0.667 | 0.959 |
| 29 | 0.695 | 0.692 | 0.481 |
| 43 | 0.708 | 0.700 | 0.498 |

The successful model depends strongly on the local branch. For the weak models,
removing local sample variation barely changes performance; removing global
variation reduces it to approximately chance. These are diagnostic interventions
on a trained model, not proposed deployment modes.

The flow variants have local-head AUROCs 0.826, 0.805, and 0.809, with only
6.3%, 1.6%, and 3.1% of local projection units inactive on the same cohort. They
avoid this failure in the observed runs. However, exact initialization hashes
confirm that matching seed numbers do not produce matching encoder weights for
plain and spectral variants: reference construction consumes random draws before
the encoder construction. This prevents attributing the stability difference
solely to learned spectral information.

## Checks against alternative explanations

**Not a different split or checkpoint mix-up.** All six inspected runs share the
same data fingerprint and validation sample order. Recomputed fused macro AUROC
matches the checkpoint's selected validation metric. Original checkpoint weights
are finite, and the checked BatchNorm variances are positive and finite.

**Not explained by evaluation BatchNorm running statistics.** Enabling only
BatchNorm's batch statistics, with dropout disabled, changes plain-dual fused
AUROC to 0.964, 0.700 and 0.702. Local-head AUROCs remain 0.953, 0.517 and 0.532.
This does not rescue the weak runs. It does not rule out BatchNorm interactions
during training; batch-statistics inference is also batch-composition dependent.

**Not just a bad fusion or auxiliary classifier.** A standardized logistic
regression probe was fitted on frozen features from 768 training images:
384 real and 64 from each known generator. The same fixed regularization was
used for every seed; evaluation used the full development-validation cohort.

| Frozen local features | Seed 17 | Seed 29 | Seed 43 |
| --- | ---: | ---: | ---: |
| Encoder output, before projection | 0.959 | 0.532 | 0.543 |
| After LayerNorm | 0.958 | 0.538 | 0.542 |
| After learned projection/ReLU | 0.953 | 0.518 | 0.528 |

The weak encoders do not expose useful *linearly recoverable* label information
under this probe. Merely fitting a new linear head or bypassing ReLU does not
recover the strong model's result. This does not prove that no nonlinear signal
exists in those features.

## Gradient evidence at the trained checkpoints

Eight fixed, shuffled, 16-image training batches were used with center crops and
training-mode BatchNorm/dropout. No optimizer updates were applied. These are
current checkpoint probes, not historical gradient measurements from training.

| Seed | Fusion-loss gradient norm: local encoder | Fusion-loss gradient norm: global encoder | Local auxiliary gradient norm, including weight 0.1 |
| --- | ---: | ---: | ---: |
| 17 | 1.055 | 0.103 | 0.1183 |
| 29 | 0.025 | 0.388 | 0.0039 |
| 43 | 0.041 | 0.442 | 0.0049 |

In the weak fits, the fusion objective sends most of its gradient to the global
encoder. The separately weighted local loss supplies only a small additional
gradient. This is consistent with a feedback loop: poor local features become
less useful to fusion, fusion learns to rely on global features, and the local
path receives less learning signal. The gradient observations could be a
consequence of the failed fit as well as a mechanism sustaining it.

There is no strong evidence here for consistently opposing auxiliary and fusion
gradients: their mean local-gradient cosine similarities are positive (0.922,
0.385 and 0.210). Smaller alignment in weak runs is descriptive, not proof of
destructive task conflict.

## Controlled short replays

Each replay used 256 optimizer steps, batch size 16, the original development
training inventory, and the same fixed evaluation crops. Initialization seed
sets initial weights; training-randomness seed separately sets image order,
crops and dropout. The original training epoch has 1,066 batches, so these are
less than one quarter of an epoch. They cannot establish long-run recovery.

| Initial weights seed | Training randomness seed | Change | Validation fused AUROC | Local-head AUROC |
| --- | --- | --- | ---: | ---: |
| 17 | 17 | Original recipe | 0.606 | 0.522 |
| 17 | 29 | Original recipe | 0.614 | 0.551 |
| 29 | 17 | Original recipe | 0.577 | 0.534 |
| 29 | 29 | Original recipe | 0.528 | 0.525 |
| 43 | 43 | Original recipe | 0.562 | 0.514 |
| 29 | 29 | Local projection LeakyReLU(0.1) | 0.581 | 0.541 |
| 29 | 29 | AdamW LR 0.0003 instead of 0.001 | **0.715** | **0.678** |

Initialization and training randomness both affect early progress. The learning-
rate intervention gives the clearest early improvement: +0.187 fused AUROC and
+0.153 local-head AUROC for the weak seed-29 case, holding its initialization and
training randomness fixed. The LeakyReLU change gives a smaller improvement in
this short window and does not establish an activation-only remedy.

Every local projection unit activates on at least one validation image after
256 steps in these replays. Thus the large inactive fractions seen in the
ten-epoch weak checkpoints are not reproduced in this early window. A claim
that the network starts with a permanently dead local path would be unsupported.
The observations favor a training-dynamics problem that develops later, with
learning-rate sensitivity, rather than a simple input-routing defect.

## Recommended next experiment

Run a full-duration, three-seed **learning-rate-only ablation** at 0.0003 versus
the existing 0.001 recipe, keeping initial weights, data order/crops, optimizer
settings and epoch budget matched within each seed. Record local/global/fused
validation AUROC, local activation coverage, and branch gradient norms each epoch
to identify when learning diverges. Do not select the remedy using the opened
test set or present the short replay as proof of a fix.

If that does not prevent the failure, test local auxiliary-loss strength and the
local projection activation separately. For subsequent plain-versus-spectral
comparisons, explicitly share initial encoder weights. Merely using the same
seed number does not isolate the spectral contribution.

The present evidence supports **failure of useful local-branch learning, with
weak gradient flow and increasing inactive features**, and makes a lower learning
rate the first controlled remedy to test. It does not yet establish one complete
causal chain or guarantee that a longer/lower-rate run will remain stable.

## Reproducible evidence

- [Checkpoint and branch diagnostics](holdout_instability/diagnostics.json)
- [All seven short replays](holdout_instability/replay.json)
- [Frozen-feature and gradient probes](holdout_instability/linear-probe.json)
- [Checkpoint diagnostic script](holdout_instability/diagnose.py)
- [Replay script](holdout_instability/replay.py)
- [Frozen-feature probe script](holdout_instability/linear_probe.py)

Scripts require the original local data and checkpoints. They write new artifacts
under `outputs/holdout-instability/`, without overwriting the production run.
The replay script trains disposable models; only the diagnostic probe classifiers
are fitted by the frozen-feature script. No trained production weights are saved
or replaced by these investigations.
