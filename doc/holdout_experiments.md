# Midjourney and COCO holdout experiments

Prepared on 2026-12-11: one held-out generator family, 1,000 external photographs,
four detector variants, three seeds. RAISE is deferred to a separate
compression-history experiment. Preparation and smoke checks do not establish
detector performance.

## Frozen data protocol

Use the existing [JPEG96 Tiny-GenImage variant](shortcut_mitigation.md). Exclude
Midjourney from detector fitting, model selection, spectral reference fitting and
selection, and threshold calibration. All models start fresh; existing checkpoints
trained on all seven families cannot be reused. The six known families are ADM,
BigGAN, GLIDE, SD15, VQDM, and Wukong.

Preserve the original train/validation boundary for known families and real
images. Partition original validation into development validation, calibration,
and ID test cohorts. Midjourney images from both original splits are eligible
only for its test cohort; unselected Midjourney images remain unused. Assignments
use SHA-256 ranking with split seed 17, independently of model seeds and scores.

| Role | Real | Generated |
| --- | ---: | ---: |
| Training | 9,183 | 7,870 |
| Development validation | 870 | 1,459 |
| Threshold calibration | 1,000 | 0 |
| ID real test: Tiny-GenImage | 1,000 | 0 |
| External real test: COCO | 1,000 | 0 |
| Known-family generated test | 0 | 1,000 |
| Held-out generated test: Midjourney | 0 | 1,000 |

The known-family test contains 167 images each for ADM, BigGAN, GLIDE, and SD15,
and 166 each for VQDM and Wukong. There are 722 unused Midjourney images.
Training imbalance is handled by existing class/family/group loss weights;
evaluation is unweighted. `development.jsonl` contains only training and validation,
including during real-only spectral pretraining.

### Duplicate screening and acquisition

The [preparer](../scripts/prepare_holdout.py) verifies source image checksums and
computes canonical RGB pixel hashes plus a 64-bit perceptual hash: grayscale
32×32 LANCZOS thumbnail, low 8×8 DCT coefficients, median threshold. A five-block
index finds all Hamming-distance-four neighbors. All Tiny-GenImage participants
in exact/group/perceptual candidate pairs are quarantined before splitting:
**four images in two candidate pairs**. Perceptual candidates are not asserted
to be confirmed duplicates; conservative exclusion can remove distinct images.

COCO candidates are checked against all original Tiny-GenImage images and the
JPEG96 variant, including unused images, and against previously accepted COCO
images. No candidate was rejected in the selected 1,000-image sample. This screen
does not establish independence of every crop, mirrored image, scene, or photo
burst. Known groups are respected; no additional photographer grouping is claimed.

Only the needed individual COCO validation JPEGs are downloaded from the public
COCO S3 bucket over verified HTTPS. The official annotations archive is pinned
by SHA-256, and downloads are atomic and cached. Network failures abort rather
than selecting a different image. The cache occupies approximately 409 MiB,
including annotations, selected images, and duplicate features.

COCO bytes and delivered dimensions are preserved. Records retain COCO IDs,
categories, licenses, and source URLs. The sample is hash-ranked across validation;
all 80 annotated object categories are represented, without imposing equal counts
on overlapping categories. This is a photographic collection, not a documented
RAW/camera-original control.

Sources: [official download listing](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/download.htm),
[COCO paper](https://arxiv.org/abs/1405.0312). Annotation archive SHA-256:
`113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268`.

```bash
python -m scripts.prepare_holdout
# Reproduce in a new directory from the existing download cache:
python -m scripts.prepare_holdout --offline --output data/holdout-reproduction
```

Published output is `data/holdout-midjourney-coco/`. `protocol.json` records
manifest/source checksums, counts, sampling settings, category coverage, licenses,
and limitations. `assignments.jsonl` validates groups across all roles together;
the individual manifests are views of those assignments. Exclusion and unused-ID
files retain the selection history. A published protocol cannot be overwritten.

## Model matrix

Repeat each detector for seeds **17, 29, 43**, using the same data assignments.

| Variant | Detector | Reference |
| --- | --- | --- |
| `baseline` | Existing global CNN | None |
| `dual` | Global + native-local ResNet branches | None |
| `reconstruction` | Same dual detector | Frozen real-only reconstruction model |
| `flow` | Same dual detector | Frozen real-only conditional flow model |

This requires 12 detector fits and six reference fits. Each reference uses the
matching seed, objective, development inventory and crop policy. Reference
selection uses only real development-validation images. The initial matrix uses
no external backbone weights. The CNN and dual models differ in capacity, so this
comparison alone does not isolate the benefit of native local detail.

The [common configuration](../configs/experiment/holdout.yaml) retains 128×128
global/native local views, one patch, shared-square geometry, and a two-pixel
border trim where eligible. Use deterministic FP32, batch size 16, two workers,
AdamW at 0.001 with weight decay 0.0001, at most ten epochs, patience three.
Detector selection uses known-family validation macro AUROC; reference selection
uses deterministic validation probe error. These are fixed initial settings,
not a hyperparameter search. Calibrate and test each selected `best.pt`.

## Evaluation

| Suite | Real cohort | Generated cohort |
| --- | --- | --- |
| `id` | Tiny-GenImage | Known families |
| `generator_ood` | Same Tiny-GenImage cohort | Midjourney |
| `real_ood` | COCO | Same known-family cohort |
| `both_ood` | Same COCO cohort | Same Midjourney cohort |

Score each of the 4,000 unique test images once per detector; assemble four
2,000-image suites from those predictions. Images shared across suites are not
additional independent observations. Generator comparisons reuse a fixed real
cohort within each source.

After all fits, select a threshold per model/seed on the 1,000 calibration real
groups. Use the lowest representable threshold with empirical FPR at most 1%,
`score >= threshold` as the positive rule, and conservative ties. Bind thresholds
to checkpoint, calibration manifest, and prediction checksums. Freeze every
threshold before any final-test inference. No probability calibration is fitted;
1% calibration FPR does not imply 1% test FPR.

The main readout is `both_ood` AUROC plus actual FPR and TPR at the fixed threshold.
Other suites diagnose the two source shifts. Publish all variants/seeds; do not
select or retune models using test results. Include AUROC, macro generator AUROC,
AP with prevalence, balanced accuracy, confusion counts, and per-generator results.
Real-source FPR is separated by suite.

Report seed means and sample standard deviations, without making an ensemble.
Use 1,000 class-stratified group bootstrap resamples, paired across models/seeds,
for intervals on mean AUROC/FPR/TPR and differences versus the CNN. These intervals
condition on fitted models and thresholds: they exclude calibration uncertainty
and variation across unseen generator families. Comparisons are exploratory,
without a multiple-comparison significance claim.

Each suite also reports a diagnostic subset with equal class counts within exact
codec, JPEG table-quality, subsampling and native-resolution strata. Selection is
deterministic and identical across models. Report retained counts and missing
support, including null metrics if no overlap exists. This changes the population
and cannot control unknown JPEG history, content, or camera processing.

Original CLI `metrics.json` retains its existing threshold-0.5 metrics. The final
experiment **`report.json` and `report.md` use the separately selected thresholds**.

## Execute and inspect

From the repository root with the virtual environment active:

```bash
# Validate inventories and write/print the concrete command plan.
python -m scripts.run_holdout
# Run all fits, then calibration, then testing and reports.
python -m scripts.run_holdout --execute
```

The same plan can be run in separate sessions:

```bash
python -m scripts.run_holdout --stage train --execute
python -m scripts.run_holdout --stage calibrate --execute
python -m scripts.run_holdout --stage test --execute
```

Output defaults to `outputs/holdout-midjourney-coco/`. `plan.json` records 42
subprocess commands (18 fits, 12 calibration runs, 12 test runs), code/configuration
and protocol digests, seeds, and report options. Runtime options include `--output`,
`--device`, `--workers`, `--epochs`, and `--seeds`; changing a frozen plan requires
a new output directory. Keep options identical across staged invocations. The
full matrix can take several hours on the local laptop GPU; early stopping changes
duration.

`seed-*/reference-*` holds references; `seed-*/{baseline,dual,reconstruction,flow}`
holds detectors, calibration/test predictions and thresholds. Fits and inference
use existing MLflow tracking and reproducibility snapshots. `command-logs/` holds
subprocess output. `report.json` and `report.md` appear after testing; regenerate
with `--stage report --execute`.

Completed commands are skipped only when command and artifact checksums match.
Partial failed runs are not silently overwritten or resumed: inspect the logs
and use a new output directory for a clean rerun. The existing training CLI also
supports explicit checkpoint resume. Changed source/configuration or frozen
manifests are rejected when continuing an existing plan.

## Verification and limits

```bash
python -m unittest discover -s tests -v
python -m scripts.check_holdout --output outputs/holdout-smoke-new
```

The regression suite passes **41 tests**, including family isolation,
cross-manifest leakage, perceptual lookup versus brute force, threshold ties,
matched-subset support, paired bootstrap identity, and existing training/codec
checks. The smoke command exercises both references, all four detectors,
checkpoint loading, calibration and reports using 12 training and 12 validation
development images plus synthetic calibration/test fixtures. It scores no actual
holdout or calibration images. Smoke scores measure pipeline execution only.

The end-to-end smoke run completed successfully for all four variants and suites.
An offline rebuild reproduced all eight manifest checksums and the complete
protocol exactly. The frozen protocol SHA-256 is
`acf456b4088d2b71c828539b253d5b092b181afbe5c39244065d8b18c32696f2`.
Saved local evidence:

- [Frozen data protocol](../data/holdout-midjourney-coco/protocol.json)
- [Production command plan](../outputs/holdout-midjourney-coco/plan.json)
- [Regression test log](../outputs/holdout-tests.log)
- [Smoke report](../outputs/holdout-smoke/runs/report.json)
- [Offline preparation log](../outputs/holdout-reproduction.log)

The production matrix completed all 42 commands on 2026-12-11 at 23:01 CET.
The [results analysis](holdout_results.md) covers holdout performance, seed
variation, operating-point limitations, and the missing resolution-matching support.

Earlier work inspected GenImage images for compatibility and shortcut diagnostics.
This newly frozen experiment is therefore exploratory, not historically untouched
final data. One GenImage family and one external photographic collection cannot
establish generalization to current generators or all camera pipelines. A later
small RAISE control can investigate documented rendering/JPEG history separately.
