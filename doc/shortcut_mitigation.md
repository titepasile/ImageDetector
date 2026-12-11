# Shortcut mitigation for Tiny-GenImage

Implemented on 2026-12-11. This is a controlled preprocessing and dataset variant,
not a claim that generation detection is now free of shortcuts. The original
[audit](tiny_genimage_shortcut_audit.md) and original image bytes remain available.

## Shared geometry

The default settings in [config.yaml](../configs/config.yaml) are:

```yaml
views:
  global_size: 128
  local_size: 128
  patches: 1
  geometry: shared_square
  border_trim: 2
```

[ImageViews](../src/data/views.py) applies the following sequence after EXIF
orientation and RGB/alpha conversion:

1. Trim two native pixels from **each** edge if both remaining dimensions are at
   least `local_size`. Otherwise skip the trim. This decision uses dimensions
   only, never class, generator, extension, or a detected border.
2. Select the largest square that fits inside the resulting image. Training
   samples its position deterministically from seed, epoch, and sample ID;
   evaluation centers it. There is no padding or rectangular stretch.
3. Resize this square with bilinear interpolation to 128×128 for the global arm.
4. Extract native 128×128 patches from the **same unresized square** for the local
   arm. Training samples positions; evaluation uses the center for one patch or
   unique corners for four patches. Unavailable/duplicate patches remain masked.

ADM 256×256 therefore supplies a 252×252 shared region. The same rule applies to
GLIDE/VQDM, real photographs, and other generators whenever dimensions permit it.
BigGAN 128×128 stays 128×128: trimming it would destroy native-patch eligibility.
Images already below the patch size still use the global-only fallback; local
pixels are never upscaled or padded. Global resizing can upscale such small inputs.

`source_crop_box` and each local `crop_boxes` entry use `[x, y, width, height]` in
the original canonical RGB image coordinates. They are diagnostic metadata, not
model inputs. The global arm loses peripheral context outside the square. Native
size and resize-factor distributions are **not** equalized by this change.

Training, real-only spectral pretraining, evaluation, and inference share this
implementation. Saved checkpoints retain their own settings. Missing geometry
fields in old checkpoints mean legacy letterboxing and zero trim; loading an old
checkpoint does not silently change its predictions. Explicit legacy experiments
can use `views.geometry=letterbox views.border_trim=0`. Spectral reference loading
also checks the crop policy, so references trained with old geometry must be
retrained before use with the new policy.

## Compression-matched variant

Prepare with the existing local data:

```bash
python -m scripts.prepare_compression_matched
python -m scripts.train data=tiny_genimage_jpeg96 model=dual_resolution
python -m scripts.pretrain data=tiny_genimage_jpeg96 spectral=flow
```

The [builder](../src/data/compression_matched.py) verifies source checksums and
split/group separation, then writes `data/tiny-genimage-jpeg96/samples.jsonl` and
`preparation-report.json`. It refuses to overwrite an existing published manifest;
use `--output` for another variant. It does not download anything.

Real selection requires exact quantization-table equality to standard Pillow/IJG
Q96, 4:4:4 chroma sampling, and a minimum native side of 132 pixels (128 + 2×2).
Matching a nominal quality estimate alone is insufficient. Selected real JPEG
bytes, including their original metadata, are referenced unchanged. Generated
original PNGs are canonically decoded and encoded **once at source resolution**
using those exact tables and 4:4:4 sampling. No crop or resize precedes this encode.
Both arms subsequently read the same resulting JPEG; neither arm has a separate
JPEG augmentation. Header metadata is not supplied to the CNN.

The selection order is SHA256(`seed:sample_id`), with default seed 17. Each original
split gets equal real/generated counts and equal counts for every available
generator family. The source inventory contains seven families; SD14 is absent.

| Split | Eligible real Q96/4:4:4, min side ≥132 | Selected real | Selected generated | Per generator | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 9,185 | 9,184 | 9,184 | 1,312 | 18,368 |
| val_id | 2,870 | 2,870 | 2,870 | 410 | 5,740 |

One otherwise eligible training photograph is omitted to balance all seven
generator families exactly. No original image is modified. Real paths point back
to the original dataset, so retain both directories. Generated JPEGs are stored
under their encoded-byte SHA-256. The report records the manifest hashes, seed,
selection counts, tables, Pillow/libjpeg versions, and encoder parameters.
The completed variant adds 1,425,879,893 bytes of generated JPEG payloads (about
1.43 GB, plus manifest/filesystem overhead). Its manifest SHA-256 is
`a9ed5d60e63b0266926ec7c8bd7281b62e17d116472a4298073acdd41c317cf8`;
the source manifest remains
`b2051dc63e2468f997cf20da26ed4bcc486aabe664793dd9b5ae5612b57a2c87`.
See the [preparation report](../data/tiny-genimage-jpeg96/preparation-report.json).

Derived records retain the original `group_id`, split, dataset revision, and
source row/shard provenance. They add `source_sample_id`, source hashes,
`added_jpeg_passes`, and `jpeg_history=unknown_prior`. Recompression-induced exact
pixel or byte duplicates abort preparation. Keep all variants of a source in its
original split; never randomly split a concatenation of original and derived
images. Exact source duplicate removal does not resolve near duplicates or
semantic relatives.

This is a **final-codec-matched** dataset. Real files have zero added passes and
generated files one added pass, relative to the supplied files. Neither these
counts nor a PNG container establish absolute upstream history. JPEG decoding
followed by PNG saving cannot remove previous quantization artifacts. Matching
tables also cannot guarantee matching encoders, color processing, or provenance.

## Evaluation and remaining controls

Evaluation now writes per-generator metrics (each against the real pool), route
metrics, and strata for codec, table-matched JPEG quality, chroma sampling,
declared history, added passes, and minimum native side. Resolution bins are
`below128`, `128`, `129to255`, `256`, `257to511`, `512`, `513to1023`, `1024`, and
`above1024`. A stratum with only one class has undefined AUROC and balanced
accuracy, recorded as null; its FPR or TPR remains informative. These metadata
strata are not new network inputs. Generator metrics against all real images
are not automatically resolution-matched comparisons.

Both branches remain identical for native 128×128 BigGAN. Larger sources have
different downsampling factors. Square cropping removes artificial padding and
stretching but cannot remove object-scale, native-resolution, semantic-content,
camera-pipeline, or unknown-history differences. The matched inventory excludes
small real images and therefore has valid local crops in both classes; this
changes the benchmark population. Evaluate global-only behavior separately on
the original small images. A weak nuisance classifier near chance is not proof
that a larger CNN cannot exploit a remaining cue.
Native crop offsets also shift JPEG block-grid phase; the fixed full-image crop
for 128×128 inputs has less phase variability. Matching final tables does not
equalize that geometry or establish that local spectral features are codec-free.

A known-history control requires real images exported losslessly from documented
RAW/lossless sources and generated originals with documented export histories.
Those real assets are not present locally, so this experiment has **not** been
run. Its protocol is:

1. Split by source/scene before making variants, and preserve each source group.
2. From each documented original, create zero-, one-, and two-pass JPEG chains
   with the same proportions for both classes. For example, test single qualities
   96/85/75 and ordered two-pass pairs 96→75 and 75→96, with matched subsampling.
   Preserve a decoded lossless zero-pass control; do not call existing JPEGs
   zero-history images. Cross aligned and non-aligned JPEG grids separately,
   applying any intermediate spatial transform identically to both classes.
3. Apply the same shared geometry after the source-level chain. Keep variant
   weights balanced by original source, with no branch-specific recompression.
4. Evaluate a frozen detector within each history/quality/subsampling condition,
   across held-out generators and an independent real collection. Report FPR,
   TPR, AUROC, and performance changes per condition. Test original-to-recompressed
   transfer as well as matched train/evaluation conditions.

Additional recompression of the current set can test sensitivity to **added**
passes, but cannot substitute for this known-history experiment. Tiny-GenImage has
no independent test split; validation is used here for diagnosis. A final benchmark
needs a separate test set and source-aware near-duplicate checks.

## Validation

Reproduce the geometry and codec audits separately:

```bash
python -m scripts.audit_shortcuts --output outputs/square-audit-new --adm-ablation
python -m scripts.audit_shortcuts --manifest data/tiny-genimage-jpeg96/samples.jsonl --output outputs/jpeg96-audit-new --adm-ablation
python -m scripts.check_tiny_genimage --output outputs/mitigation-check-new
python -m unittest discover -s tests -v
```

The audit defaults to `shared_square` and a two-pixel trim and records both in
`audit-config.json`. Cached measurements cannot be summarized under another
manifest or crop policy. The focused ADM/GLIDE/VQDM control measures edge cues
after source JPEG encoding and refits the diagnostic at each crop margin; it does
not assume that the original PNG result survives recompression.

Full scans completed for all 34,998 original images with shared-square geometry
and all 24,108 matched images. The matched scan found **zero padded inputs**, zero
invalid local crops, one quantization-table combination (Q96), 4:4:4 sampling on
every image, and no progressive JPEGs. All 1,722 selected BigGAN images still have
identical global and local tensors.

| Real/fake diagnostic | Original + legacy letterboxing | Original + shared square | JPEG96 matched + shared square |
| --- | ---: | ---: | ---: |
| Validation images | 7,000 | 7,000 | 5,740 |
| Padding rule, balanced accuracy | 97.81% | 50.00% | 50.00% |
| Global edge summaries, balanced accuracy | 97.77% | 52.73% | 54.88% |
| Global edge summaries, AUROC | 0.98321 | 0.53911 | 0.56203 |
| File-format header rule, balanced accuracy | 100.00% | 100.00% | 50.00% |
| Source dimensions/aspect metadata, balanced accuracy | 97.83% | 97.94% | 98.05% |
| Native patch grid/gradient proxies, AUROC | 0.68457 | 0.68706 | 0.70012 |

The matched variant changes the selected population; its comparison with the full
original set is not an isolated causal estimate of JPEG encoding. The patch
diagnostic uses 6,981 eligible original validation images versus all 5,740 matched
validation images. These weak trees are retrained on each variant's training split.
The header and source-dimension diagnostics do not represent inputs directly
provided to the CNN. The grid/gradient proxy can capture texture as well as codec
effects; it is not a double-JPEG detector. Its remaining discrimination must not
be presented as either proof or disproof of JPEG-history leakage.

The focused **post-JPEG** ADM-versus-GLIDE/VQDM control uses identical 256×256
source sizes: 3,936 training and 1,230 validation images. With two edge-deficit
features, the no-trim baseline reaches 99.63% balanced accuracy / 0.99934 AUROC.
Refitting after a uniform margin gives:

| Native margin per edge | Shared square | Balanced accuracy | AUROC |
| --- | ---: | ---: | ---: |
| 1 | 254×254 | 77.38% | 0.85293 |
| **2 (implemented)** | **252×252** | **50.00%** | **0.54218** |
| 4 | 248×248 | 50.00% | 0.52177 |
| 8 | 240×240 | 50.00% | 0.50074 |
| 16 | 224×224 | 50.49% | 0.52160 |

This supports retaining the two-pixel policy after Q96 encoding for this focused
diagnostic. It does not establish statistical equivalence to chance or rule out
other edge features, larger models, or artifacts introduced by other JPEG settings.

Saved evidence:

- [Original-image shared-square summary](../outputs/tiny-genimage-shared-square-audit/summary.json)
- [JPEG96 shared-square summary](../outputs/tiny-genimage-jpeg96-audit/summary.json)
- [Post-JPEG ADM margin controls](../outputs/tiny-genimage-jpeg96-audit/adm-border-ablation.json)
- [JPEG96 per-image measurements](../outputs/tiny-genimage-jpeg96-audit/features.jsonl)

The complete 26-test suite passed. A separate check on 28 actual matched training
and 14 matched validation images verified native pixels, shared regions, all
three detector architectures, and one-epoch training/checkpoint reloads for the
dual detector and both spectral objectives. ImageNet architecture checks use no
downloaded weights. These small runs test compatibility only. See the
[compatibility report](../outputs/tiny-genimage-mitigation-20261211/compatibility-report.json)
and [test log](../outputs/tiny-genimage-mitigation-20261211/tests.log).

## References

1. Patrick Grommelt, Louis Weiss, Franz-Josef Pfreundt, Janis Keuper (2024).
   [*Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets*](https://arxiv.org/html/2403.17608v1#S4.SS1),
   arXiv:2403.17608, §4.1 (JPEG constraint), §3.2/§4.2 (size bias). The paper's
   Q96 real-image selection and generated-image compression motivate this variant.
   Exact table/subsampling matching, preserved source groups, and the dual-arm
   geometry here are implementation choices; this is not a replication of its
   full experimental setup or a claim of its reported performance.
2. Mauro Barni et al. (2017).
   [*Aligned and Non-Aligned Double JPEG Detection Using Convolutional Neural Networks*](https://arxiv.org/abs/1708.00930),
   arXiv:1708.00930; DOI 10.1016/j.jvcir.2017.09.003. Its small-patch double-JPEG
   detection results motivate treating compression history as a possible local
   and spectral shortcut, even after final codec matching.
