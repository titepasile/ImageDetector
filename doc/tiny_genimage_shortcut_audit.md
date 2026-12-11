# Tiny-GenImage shortcut audit

Historical baseline audited on 2026-12-11 using 128×128 letterboxed global and
native-local views. The implemented replacement and new measurements are documented
in [Shortcut mitigation](shortcut_mitigation.md). The figures below retain the
original audit's preprocessing and dataset.
The strongest measured shortcut is the global path's letterboxing: a rule based
only on the presence of padding reaches **97.81% balanced accuracy** on validation.
ADM also has a consistent source-border artifact in all 2,500 images.

This audit inspected every prepared image: 27,998 training and 7,000 validation
images. It measures signals available to a detector. It does not establish how
much a fully trained production detector relies on each signal. The previous
compatibility checks established that the pipeline runs, not that its benchmark
is free of shortcuts. No training preprocessing or source image was changed.

## Global geometry and padding

The historical [view transform](../src/data/views.py) scaled both axes by the same
factor, rounds to whole pixels, and centers the result on a 128×128 canvas.
There is no deliberate aspect-ratio stretch. For example, a 500×375 photograph
becomes 128×96 with padding above and below. Integer rounding can introduce a
subpixel-sized difference in scale between axes.

However, the padding color is fixed at RGB `[0.485, 0.456, 0.406]`. Every generated
image is square, so no generated image receives padding. Of the 17,498 real
images, **16,868 receive padding**; 596 are square and another 34 become square
after rounding. On validation, 3,347 of 3,500 real images are padded, compared
with zero of 3,500 generated images. Predicting real whenever padding exists
therefore gets 6,847 of 7,000 images correct.

The audit detected the padding directly in the actual floating-point global
tensors and checked the result against the transform's geometry for every image.
This is a pixel-visible shortcut. The ImageNet encoder subsequently normalizes
this exact padding color to zero. Changing the padding color alone would still
leave a rectangular, constant region whose presence correlates with the label.

The old [tar converter](../src/data/convert.py) does stretch images to a square.
Tiny-GenImage currently uses the manifest loader and does not run through that
converter. Mixing legacy converted images with the native manifest would need
a separate preprocessing audit.

## ADM borders and resize survival

All **2,500 ADM images have an exactly black first row and first column** after
the same canonical RGB conversion used for training. In 2,487 images the measured
edge depths are exactly one pixel at the top and left, with no full black row or
column at the other sides. The remaining 13 also contain the systematic edges,
plus additional dark content. Seventy-one real images also have full black top
and left edges, so this pattern is not an infallible real/fake rule.

All ADM images are RGBA PNGs with alpha constantly 255. White compositing does
not remove the borders. They also all contain the same Matplotlib 3.5.1 software
tag. The tag is not fed to the model; the pixels contain a dataset/export
fingerprint. The precise upstream cause of the border was not established.

Downsampling softens the one-pixel edges, but preserves a predictable edge
darkening. To isolate this from format and source-size differences, the focused
test used only ADM, GLIDE, and VQDM: all 256×256 PNG images, resized to 128×128.
A depth-two tree sees only two measurements: top-edge and left-edge darkness
relative to adjacent pixels. It was fitted on 6,000 training images and evaluated
on 1,500 validation images, with ADM as the positive class.

The original inputs yield **99.45% balanced accuracy** and **0.99847 AUROC** for
ADM versus the two comparison generators. Replacing the first row and column
with adjacent pixels, identically for every image and without changing dimensions,
reduces this frozen classifier to **50.00% balanced accuracy**. However, fitting
a new tree to those modified images still reaches **85.55% balanced accuracy**.
Replacing only the literal black pixels is therefore not a demonstrated complete
fix for the surrounding edge signal.

A second control cropped the same margin from all four sides of every image in
this matched 256×256 comparison, then resized to 128×128. A newly fitted tree
using the same two measurements gave:

| Border treatment | Balanced accuracy | AUROC |
| --- | ---: | ---: |
| Original | 99.45% | 0.99847 |
| Replace first row/column by adjacent pixels | 85.55% | 0.93276 |
| Crop one native pixel per side | 76.00% | 0.84743 |
| Crop two native pixels per side | 50.00% | 0.53702 |
| Crop four native pixels per side | 50.00% | 0.52154 |

This localizes the measured edge cue to a small outer band and supports testing
a two-pixel border exclusion. It does not certify that stronger classifiers or
other data are unbiased after cropping. These controls also do not resolve the
native-crop eligibility problem that blanket trimming would create for BigGAN.

For the current local branch, the single center crop at evaluation excludes the
systematic ADM border. A uniformly random 128×128 training crop from 256×256
touches the first row or column with probability `1 - (128/129)^2`, about 1.54%.
If four-corner evaluation is enabled, three of the four crops include one of
these edges. Global/local and train/evaluation comparisons can therefore differ
in their exposure to the same artifact.

![Actual source and model inputs, with magnified ADM edge](../outputs/tiny-genimage-shortcut-audit/shortcut_examples.png)

## JPEG, recompression, and spectral features

Every real image is stored as JPEG (17,498), and every generated image as PNG
(17,500). The CNN receives decoded RGB tensors, not extensions or JPEG headers,
so the perfect header/label correlation is a diagnostic, not a claim of direct
metadata leakage. Lossy-compression traces can remain in the decoded pixels.

The real JPEGs have 91 distinct quantization-table combinations. Of them, 12,077
match the standard Pillow/IJG tables for quality 96. Subsampling is also mixed:
13,962 report 4:4:4, 3,008 report 4:2:0, 236 report 4:2:2, and 292 have an
unavailable or unsupported sampling classification. These observations describe
stored encodings, not the entire compression history.

The importer copies original image bytes, and the active loader only decodes,
converts color, resizes, and crops. It adds **no JPEG encode**. We cannot determine
which existing JPEGs were previously compressed multiple times from these header
statistics, and a PNG container does not establish JPEG-free history.

Applying one JPEG encode to both classes would retain the earlier JPEG pass on
the real images while adding a first explicit pass to generated images with
JPEG-free history. Equal final quality settings do not equalize that history.
GenImage research explicitly identifies this augmentation pitfall and examines
matching compression and size distributions. [Grommelt et al., *Fake or JPEG?*](https://arxiv.org/html/2403.17608v1#S4.SS1)

Double-JPEG traces can be learnable even from small image patches; identifying
them reliably is a separate forensic task. The audit's simple 8-pixel grid
statistics are not a double-JPEG detector. [Barni et al., *Aligned and Non-Aligned Double JPEG Detection*](https://arxiv.org/abs/1708.00930)

This matters especially for the optional spectral references: all their real-only
pretraining images have JPEG provenance. A reference may learn codec-dependent
residual statistics, which generated PNGs violate. That would require controlled
compression experiments to separate from generation-related spectral evidence.

## Resolution, view relationships, and other signals

| Family | Source size | Global downscale | Native 128×128 crop covers |
| --- | --- | --- | --- |
| BigGAN | 128×128 | None | 100% of the image |
| ADM / GLIDE / VQDM | 256×256 | 2× | 25% |
| SD15 / Wukong | 512×512 | 4× | 6.25% |
| Midjourney | 1024×1024, except one 512×512 | Usually 8× | Usually 1.56% |
| Real | Many dimensions and aspect ratios | Variable | Variable |

Equal output tensor sizes do not equalize interpolation history, texture scale,
or the amount of an object visible in a local patch. The bilinear resize factors
are associated with generator family; real photos usually take different factors.

Further measured signals and limitations:

- **Identical views:** all 2,500 BigGAN global tensors exactly equal their local
  tensors; no other prepared image has this equality. Fusion may exploit the
  relationship between views. Reliance by the current fusion head was not tested.
- **Fallback routing:** 333 images cannot provide a native 128×128 crop, and all
  are real (314 training, 19 validation). The [detector](../src/model/model.py)
  uses the mask to select the global-only route. This is a label-correlated
  architectural difference even though the mask is not a class label.
- **Monochrome:** 280 real sources are grayscale; no generated source uses the
  grayscale image mode. Replicating grayscale into RGB preserves monochrome pixels.
- **Header fields:** 1,148 real images have EXIF and 5,124 have ICC profiles;
  generated images have neither. Headers, filenames, generator names, and
  source-domain strings are not inputs to the current encoders. ICC color
  rendering and semantic content balance were not deeply audited.
- **Collection and evaluation:** real images come from ImageNet, while generated
  images come from the listed generators. The optional ImageNet-pretrained encoder
  also has prior exposure to this real-image collection. This is a possible source
  familiarity/domain effect, not a measured shortcut here. All seven generators
  occur in both splits; there is no independent test split. Exact duplicates were
  removed during preparation, but near duplicates remain unaudited.

## Diagnostic baselines

Tree settings were fixed before evaluation: depth 3, minimum leaf size 25, seed
17. They fit training rows and score validation rows. The ADM experiment above
uses a different target and a depth-two tree.

| Real/fake diagnostic | Validation n | Balanced accuracy | AUROC |
| --- | ---: | ---: | ---: |
| Actual global padding present/absent | 7,000 | 97.81% | 0.97814 |
| Global edge pixel summaries | 7,000 | 97.77% | 0.98321 |
| Dimensions / aspect / resize metadata | 7,000 | 97.83% | 0.98631 |
| Container format header | 7,000 | 100.00% | 1.00000 |
| Native-patch 8-pixel periodicity and gradient proxies | 6,981 | 63.12% | 0.68457 |

The first two diagnostics operate on pixels available to the global encoder.
Dimensions and headers are not supplied directly to that encoder. The native
patch proxy excludes images without valid crops; texture and gradients can explain
its discrimination, so its result does not establish a JPEG-specific mechanism.
These are exploratory validation diagnostics, not external generalization results.

## Recommended order of controls

1. **Remove the padding shortcut.** Use an aspect-preserving resize-to-cover and
   crop, or a common square-crop policy followed by resizing, for both classes.
   This preserves proportions but trades away some whole-image context. Merely
   changing the padding color or replacing it with noise retains an aspect cue.
2. **Make views border-safe with a label-independent policy.** Evaluate the
   remaining edge signal after any fix. Blindly cropping every image by a few
   pixels makes 128×128 BigGAN images too small for native 128×128 patches, so
   crop eligibility must be considered together with border handling.
3. **Control compression history.** Start with a matched-quality/subsampling real
   subset and controlled generated encodings; keep selected real JPEG bytes
   untouched instead of automatically adding an extra encode to both classes.
   Add known-history real images and crossed codec/quality tests. The same final
   filename extension or a common recompression setting does not certify balance.
4. **Stratify geometry and route.** Compare resolutions and crop coverage within
   matched groups. Analyze BigGAN's identical views separately. For fusion claims,
   use a balanced valid-crop population and evaluate fallback behavior separately.
5. **Audit generalization after the controls.** Use held-out generators and a
   separate real collection, with matched/crossed formats, geometry, and borders.
   Holding out one generator alone leaves the shared real/fake padding and codec
   correlations in place. Re-run the nuisance baselines after each change.

## Reproduce and inspect

```bash
# Fresh full scan and ADM controls; choose a new output directory for a new scan.
python -m scripts.audit_shortcuts --output outputs/shortcut-audit-legacy-new --geometry letterbox --border-trim 0 --adm-ablation

# Reuse the completed pixel measurements and rerun the summaries/ADM controls.
python -m scripts.audit_shortcuts --output outputs/shortcut-audit-legacy-new --geometry letterbox --border-trim 0 --summarize-only --adm-ablation
```

The script now defaults to the shared-square policy. The explicit flags above
reproduce this historical baseline. New scans save an `audit-config.json` beside
the features; cached features are reusable only with the same manifest and policy.
The archived original scan predates that configuration file and remains unchanged.

- [Audit implementation](../scripts/audit_shortcuts.py)
- [Full summary and family counts](../outputs/tiny-genimage-shortcut-audit/summary.json)
- [Per-image measurements](../outputs/tiny-genimage-shortcut-audit/features.jsonl)
- [ADM border controls](../outputs/tiny-genimage-shortcut-audit/adm-border-ablation.json)

The manifest SHA-256 is `b2051dc63e2468f997cf20da26ed4bcc486aabe664793dd9b5ae5612b57a2c87`.
The summary records the audit script hash. A synthetic image with a known single
black top/left edge was also used to verify the border-depth measurement.
