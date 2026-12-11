# Tiny-GenImage compatibility check

Checked locally on 2026-12-11 with Python 3.13.15 and the repository's existing
CPU training pipeline. The original dataset is available with `data=tiny_genimage`;
the new controlled variant uses `data=tiny_genimage_jpeg96`. See the implemented
[shortcut mitigation and references](shortcut_mitigation.md) for the shared-square
geometry and compression protocol.

## Current shared-square/JPEG96 compatibility

The balanced JPEG96 variant contains 18,368 training and 5,740 validation images.
The new 128×128 shared-square pipeline passed checks on 28 training and 14
validation images from that variant, covering all seven generators:

- Native local pixels and the shared global/local source region agree exactly.
- Baseline, dual-resolution, and ImageNet-encoder architectures pass forward and
  backward execution; the architecture check does not download ImageNet weights.
- A dual detector completes one epoch, validation, checkpoint reload, and inference.
- Both reconstruction and flow references complete real-only pretraining, transfer
  into a detector for one epoch, and checkpoint reload/inference.
- BigGAN retains its native 128×128 patch and fused route.
- All 26 unit/integration tests pass, including worker determinism, legacy view
  compatibility, codec selection, source grouping, and stratified metrics.

These are compatibility checks, not trained-detector performance claims. Artifacts:
[report](../outputs/tiny-genimage-mitigation-20261211/compatibility-report.json),
[test log](../outputs/tiny-genimage-mitigation-20261211/tests.log), and
[runs/checkpoints](../outputs/tiny-genimage-mitigation-20261211/).
The reproducible entry point is `python -m scripts.check_tiny_genimage --output
outputs/mitigation-check-new`; choose a fresh output directory.

## First 128×128 compatibility check (before shortcut mitigation)

Both `views.global_size` and `views.local_size` default to 128. This first check
used letterboxing for the global view; local patches preserved source pixels.
New runs use shared-square geometry instead, without changing native eligibility.
All 2,500 BigGAN images now provide a valid local patch. With four requested
patches, an exact 128×128 image provides one distinct crop and masks the rest.

| Prepared split | Native 128×128 crop | Global-only fallback |
| --- | ---: | ---: |
| `train` | 27,684 | 314 |
| `val_id` | 6,981 | 19 |

The 128×128 checks passed for forward/backward execution of all three model
configurations and both spectral objectives. A one-epoch dual-resolution run on
the 28/14-image compatibility subset also passed checkpoint reload and inference;
BigGAN used the fused global/local route. Native BigGAN crop pixels and the
four-patch mask were checked in training and evaluation modes. See the
[128×128 check results](../outputs/tiny-genimage-128-20261211-105619/resolution-check.json).
The ImageNet encoder check used no pretrained weights.

The initial import and training checks below used the previous 224×224 global
view and 256×256 local patches. Their saved configurations and reports describe
those original runs.

## Download and preparation

Source: [TheKernel01/Tiny-GenImage](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage/tree/89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69).
The importer pins revision `89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69`.

All 18 Parquet shards were downloaded (8,359,198,723 bytes), and every shard's
size and SHA-256 were verified against Hugging Face metadata. All 35,000 source
images decoded successfully. Original encoded bytes and resolutions are
preserved in the exported images; there is no resizing or JPEG re-encoding.
The Parquet files, exported images, manifests, and reports occupy about 16 GiB
under `data/tiny-genimage/`, which is excluded from Git.

| Prepared split | Real | Generated | Total | Native 256×256 crop | Global-only fallback |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` | 13,998 | 14,000 | 27,998 | 24,559 | 3,439 |
| `val_id` | 3,500 | 3,500 | 7,000 | 6,403 | 597 |

Two real training rows were excluded: one duplicated another training image;
one duplicated a validation image. Matching uses canonical RGB pixels after
EXIF orientation and transparency handling, so different encodings of identical
pixels are also detected. Validation takes priority. The originals remain in
the downloaded Parquet files, and both exclusions are recorded in
[`excluded.jsonl`](../data/tiny-genimage/excluded.jsonl).
No source filenames, grouped by generator, overlap between the prepared splits.
Near duplicates and semantic relationships have not been audited.

The usable generator families are ADM, BigGAN, GLIDE, Midjourney, SD15, VQDM,
and Wukong, each with 2,000 training and 500 validation images. SD14 is declared
in the source schema but has no examples in either split. No test split is supplied.

## Initial compatibility results (224×224 / 256×256)

The full manifest passed the existing loader's file checksum, sample identity,
and split-leakage checks. RGB, RGBA, and grayscale inputs work with the existing
canonicalization. Native-crop tests checked pixel equality, four-patch masks,
and the small-image fallback using actual downloaded images.

The training checks used a balanced subset of 28 training and 14 validation
images covering every available generator family, with the then-configured 224×224
global view and native 256×256 local view. They verify execution and data
compatibility; they do not establish detection performance.

| Check | Result |
| --- | --- |
| Baseline CNN: one training epoch, validation, checkpoint reload, inference | Passed |
| Dual-resolution detector: one training epoch, validation, checkpoint reload, inference | Passed |
| Reconstruction reference: real-only pretraining, checkpoint loading, detector forward/backward | Passed |
| Flow reference: real-only pretraining, checkpoint loading, detector forward/backward | Passed |
| `dual_imagenet`: forward pass on real dataset images | Passed; architecture check without pretrained weights |
| Existing tests plus four importer tests | 18 passed |
| Installed dependency consistency (`pip check`) | Passed |

The test suite's DataLoader worker checks were run outside the execution sandbox
because the sandbox blocks their local inter-process sockets.

Two dataset properties matter for subsequent experiments:

- All 2,500 BigGAN images are 128×128. With the initial 256×256 patch setting,
  they used the global-only fallback. At that size, 30,962 images supported
  native patches and 4,036 used the fallback. Spectral reference pretraining had ample eligible
  real images in both splits.
- All real images are JPEG and all generated images are PNG. Compression and
  resolution are potential class shortcuts, so the proposal's robustness and
  held-out-generator evaluation remain necessary for generalization claims.

## Run commands and artifacts

From the project root with `.venv` activated:

```bash
# Reproduce preparation; downloads reuse local files.
pip install -r requirements-data.txt
python -m scripts.prepare_tiny_genimage

# Rebuild the manifest from the existing download without network access.
python -m scripts.prepare_tiny_genimage --offline

# Use the complete prepared dataset.
python -m scripts.train data=tiny_genimage model=baseline
python -m scripts.train data=tiny_genimage model=dual_resolution
python -m scripts.pretrain data=tiny_genimage spectral=flow
```

- [Full training manifest](../data/tiny-genimage/samples.jsonl)
- [Import report](../data/tiny-genimage/import-report.json)
- [Compatibility report](../data/tiny-genimage/compatibility-report.json)
- [Compatibility subset](../data/tiny-genimage/compatibility.jsonl)
- [Run artifacts and checkpoints](../outputs/tiny-genimage-compatibility-20261211-104943/)

The run directory includes configurations, inventories, metrics, source snapshots,
environment versions, the check script, and the test-suite log. The runs also
appear in the local MLflow experiment `tiny-genimage-compatibility`.
