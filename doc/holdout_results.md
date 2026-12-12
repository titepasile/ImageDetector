# Midjourney / COCO results analysis

Analyzed on 2026-12-12. **Flow is the strongest average held-out result in this
pilot, but detection at the low-false-positive operating point remains weak.**
The plain dual detector is unstable across seeds. The current data cannot establish
that any improvement is independent of resolution or image-processing shortcuts.

All 42 planned commands completed. The experiment ran from approximately
18:13 to 23:01 CET on 2026-12-11, about 4 hours 48 minutes. All 18 fitting runs
completed ten epochs. The analysis verified 126 completed-artifact checksums,
all eight frozen manifests, and independently recomputed AUROC/FPR/TPR for all
48 model/seed/suite combinations from the saved predictions. Every threshold
artifact was written before final-test inference began; every calibration cohort
had 10/1,000 false positives at its selected threshold. No retraining, threshold
adjustment, or additional image scoring was performed for this analysis.

Evidence: [archived machine-readable results](holdout_results/report.json),
[verification and descriptive statistics](holdout_results/evidence.json),
[reproduction script](holdout_results/analyze.py). The script reads the original
local run artifacts under `outputs/holdout-midjourney-coco/`; images and checkpoints
are not included in the repository. The archived report and figures are viewable
without those local artifacts.
The experiment used commit `1ccba706d2b6505bccd596e5433e246bc8b31ce9` and the
[predeclared protocol](holdout_experiments.md).

![Holdout results, seed variation, operating points and development curves](holdout_results/results.png)

[Standalone SVG](holdout_results/results.svg).
In the figure, black diamonds in panel B and colored diamonds in panel C are
means across seeds; dots are individual seeds, not independent image cohorts.

## Primary result: COCO real images versus held-out Midjourney

Each seed scores the same 1,000 COCO and 1,000 Midjourney images. Thresholds come
from separate Tiny-GenImage calibration photographs. Reported means do not form
an ensemble; the operating points are not thresholds selected on COCO or Midjourney.

| Model | AUROC, mean ± seed SD | COCO false positives | Midjourney detected | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| Global CNN | 0.670 ± 0.006 | 0.80% | 5.27% | 52.23% |
| Dual | 0.673 ± 0.156 | 1.33% | 12.47% | 55.57% |
| Dual + reconstruction | 0.766 ± 0.014 | 0.87% | 10.87% | 55.00% |
| Dual + flow | **0.787 ± 0.014** | **0.80%** | **17.40%** | **58.30%** |

Flow gains 0.117 AUROC and 12.13 percentage points of detection rate over the CNN,
with the same mean COCO FPR. For an average run, this corresponds to about 174
Midjourney detections and eight wrongly flagged COCO photographs per 1,000 of
each class. It still misses approximately **826/1,000 generated images**. This is
useful evidence of improvement, but insufficient for a reliable general-purpose
detector at the chosen operating point.

The existing paired group bootstrap gives the following 95% intervals for mean
AUROC differences against the CNN:

| Comparison | Mean difference | Paired 95% interval |
| --- | ---: | ---: |
| Dual − CNN | +0.004 | [−0.013, +0.022] |
| Reconstruction − CNN | +0.096 | [+0.073, +0.122] |
| Flow − CNN | +0.117 | [+0.093, +0.142] |

Flow's mean AUROC interval is [0.769, 0.804]; its mean detection-rate interval is
[15.47%, 19.47%]. These resample the fixed image groups while retaining the same
three fitted models and thresholds. They do **not** include uncertainty from
new training seeds, calibration samples, or generator families. In particular,
the narrow conditional interval for the dual mean does not cancel its very large
seed SD. These are exploratory contrasts without multiplicity correction.

Flow's mean AUROC exceeds reconstruction by 0.021 and detection by 6.53 percentage
points, but reconstruction has the higher AUROC at seed 43. This is a candidate
for a controlled follow-up, not a universal ranking of the objectives.

## Generator and real-source changes

On the ID test (1,000 reserved real images and 1,000 images from the six known
generator families), reconstruction has the highest mean AUROC. All values below
use the same calibration procedure as the primary holdout result.

| Model | ID AUROC, mean ± seed SD | ID real FPR | Known-generator detection rate |
| --- | ---: | ---: | ---: |
| CNN | 0.781 ± 0.008 | 1.47% | 17.6% |
| Dual | 0.788 ± 0.156 | 1.13% | 29.0% |
| Reconstruction | 0.872 ± 0.010 | 0.87% | 23.2% |
| Flow | 0.864 ± 0.002 | 0.70% | 25.5% |

The dual mean detection rate is dominated by seed 17 (60.6%), versus 10.3% and
16.0% for seeds 29 and 43. ID recall also remains low at the strict FPR target.

| Model | Known real / known generators | Known real / Midjourney | COCO / known generators | COCO / Midjourney |
| --- | ---: | ---: | ---: | ---: |
| CNN | 0.781 | 0.652 | 0.799 | 0.670 |
| Dual | 0.788 | 0.650 | 0.812 | 0.673 |
| Reconstruction | 0.872 | 0.770 | 0.869 | 0.766 |
| Flow | 0.864 | 0.793 | 0.858 | 0.787 |

Changing from known generators to Midjourney while retaining the real cohort
reduces mean AUROC by 0.129 for CNN, 0.138 for dual, 0.102 for reconstruction, and
0.071 for flow. This change also changes generated content and native resolution;
it does not isolate generator identity as the sole causal factor.

Changing real images to COCO with Midjourney fixed changes mean AUROC by only
+0.018, +0.023, −0.004 and −0.006 respectively. There is no systematic average
FPR explosion on this external real sample: mean FPRs remain 0.80–1.33%. The dual
seed-17 model is an exception worth retaining in the report: COCO FPR is 2.1%,
versus 1.0% on the ID real test cohort. With only 1,000 unique photographs, low-FPR
estimates remain noisy. Three seeds do not create 3,000 independent photographs.

FPR is identical across suites reusing a real cohort, and TPR is identical across
suites reusing a generated cohort. This is expected from the fixed predictions;
the four suites are not four independent experiments. The external real holdout
was useful: it separates real-source robustness from generator generalization.

## Plain dual training is not stable

| Seed | Dual ID AUROC | Dual COCO/Midjourney AUROC | Midjourney detected | COCO FPR |
| --- | ---: | ---: | ---: | ---: |
| 17 | 0.968 | 0.849 | 32.5% | 2.1% |
| 29 | 0.693 | 0.620 | 1.7% | 0.5% |
| 43 | 0.703 | 0.551 | 3.2% | 1.4% |

Seed 17 demonstrates capacity that the other two fits do not reproduce. Final
training accuracy is 89.1% for seed 17 versus 65.4% and 66.2% for seeds 29 and 43;
the gap also appears early in development-validation curves. This is consistent
with optimization/initialization sensitivity, not just a failure on unfamiliar
test images. The experiment does not identify the specific cause. Do not discard
the weak seeds or report only the best seed as the architecture's performance.

All detector runs reached the ten-epoch cap, and eight of the twelve selected
their best checkpoint at epoch ten. Convergence has not been demonstrated.
Increasing the budget or changing optimization is a development-set experiment,
not a justified promise that the weak seeds will recover.

The spectral variants have much smaller AUROC seed variation in this run. However,
[model construction](../src/model/model.py) initializes a spectral reference
before the encoders and changes the local projection dimension. The same seed
therefore does not give the plain and spectral detectors identical initial
encoder weights. Learned spectral evidence, changed initialization and added
features are not causally separated by this experiment.

A subsequent [development-only instability investigation](holdout_instability.md)
locates the weak runs' failure in local-branch learning and reports controlled
short replays, including evidence of learning-rate sensitivity.

## Known-family performance also varies

Mean detection rates at the separately calibrated thresholds:

| Generator | Reconstruction | Flow |
| --- | ---: | ---: |
| ADM | 7.6% | 11.6% |
| BigGAN | 8.0% | 6.2% |
| GLIDE | 49.7% | 58.3% |
| SD15 | 33.5% | 34.3% |
| VQDM | 6.8% | 7.2% |
| Wukong | 33.7% | 35.1% |
| Midjourney, held out | 10.9% | 17.4% |

Flow's known-family AUROC is 0.864, but its mean detection rate is only 25.5%.
The small fraction of permitted false positives makes score overlap in the upper
real-image tail decisive. AUROC alone does not describe that operating point.

## Resolution and processing shortcuts remain unresolved

The predeclared matching diagnostic has **zero images** in the ID, generator-OOD
and combined-OOD suites. The real-OOD/known-generator suite retains only eight
images (four per class), far too few for a useful controlled result.

The frozen metadata explains the missing support:

- All 1,000 Midjourney images have minimum side 1024 pixels; no real holdout image
  has that minimum side. A post-hoc rule based on this metadata alone perfectly
  separates Midjourney from either real cohort. This demonstrates confounding,
  not that the trained network uses that exact rule.
- ID real minimum-side bins are 995 at 257–511 and five at 129–255. Known generated
  images have exact minimum sides 128, 256 or 512. The fine matching bins are
  disjoint even though their final JPEG tables and subsampling agree.
- COCO contains 690 Q96/4:4:4 JPEGs, 301 Q90/4:4:4, seven Q80/4:4:4, and two
  nonstandard-table/grayscale-sampling JPEGs. The generated images are all Q96/4:4:4.
- All 4,000 test images have valid local crops in the dual models, so missing-patch
  fallback does not explain these differences.

Raw dimensions and codec metadata are not classifier inputs. Nevertheless,
resizing factors, object scale and local texture can carry related signals.
The favorable natural-distribution results cannot be described as compression-
or resolution-controlled evidence of learned generative artifacts. A larger
random COCO sample alone would not resolve this experimental-design problem.

## Cost and next experiments

Mean measured fitting time per seed, excluding separate calibration/test runs:

| Variant | Detector fit | Reference + detector |
| --- | ---: | ---: |
| CNN | 5.4 min | 5.4 min |
| Dual | 14.5 min | 14.5 min |
| Reconstruction | 20.1 min | 29.6 min |
| Flow | 32.1 min | 42.2 min |

These are local MLflow wall-clock durations, including each fit's validation and
tracking overhead. They are not deployment latency benchmarks. Flow's average
holdout gains come with materially higher compute cost.

The next work should prioritize:

1. **Stabilize training on existing development splits.** Diagnose plain-dual
   learning across seeds, allow a sufficient training budget, and compare a small
   predeclared set of optimization choices. Preserve every seed in the report.
2. **Isolate the spectral contribution.** Match initial encoder weights and
   include a control with equivalent extra-feature dimensions, such as a frozen
   random reference, before attributing gains specifically to real-image pretraining.
3. **Create actual common support.** Build cohorts with overlapping delivered
   resolution and documented processing, and evaluate identical resize/JPEG
   transformations for both labels as separately labeled diagnostic conditions.
   A modest controlled camera-origin collection is more useful here than simply
   enlarging the current external sample.
4. **Confirm on a fresh locked holdout.** This test is now observed. Keep it as the
   historical pilot, tune only on development data, and reserve another generator
   and independent real groups for confirmation of the next design.

Retain flow as a promising research candidate, with reconstruction as a cheaper,
stable comparator. The evidence does not support a deployment claim or choosing
the plain dual architecture on its best seed alone. Earlier GenImage shortcut
audits, unknown upstream image histories, and the single held-out family further
limit the scope of the result.
