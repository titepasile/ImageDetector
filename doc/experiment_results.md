# Experiment results (run of 2026-11-19 to 2026-11-23)

Branch: `test`. Plan and setup: [`experiment_plan.md`](experiment_plan.md). Runner: [`scripts/run_experiment_plan.sh`](../scripts/run_experiment_plan.sh).
All numbers come from one CPU machine (16 cores, no GPU). The main comparison (experiments 3/4) uses **three seeds (17, 29, 43)**; everything else uses **one seed (17)**.

## TL;DR for the team

1. **Our earlier "AUROC 1.0" on ADM was a shortcut, not detection.** Generated ADM images are whole pictures with edge artefacts; real ImageNet images are crops from inside a photo. The 256 px models looked at the image border. Greying out a 16 px border dropped the old baseline from 1.000 to 0.676 and the old dual model to 0.429. **Do not quote the old 256 px numbers anywhere.**
2. All new training data is **cropped to the image interior for both classes** (`adm224`, inner 224 of the 256 images). On this border-free data, mean ± sd over 3 seeds: **dual-resolution 0.898 ± 0.003 AUROC, local-only 0.899 ± 0.002, global-only baseline 0.838 ± 0.008.** Unseen generator BigGAN: **0.920 ± 0.007** / 0.889 ± 0.013 / 0.854 ± 0.021.
3. **The native-resolution crop carries the signal.** The local branch alone is as good as the fused model on ADM. The global (resized) branch adds something only on the unseen generator (BigGAN TPR at 5 % FPR: 52 % dual vs. 32 % local-only).
4. **The models use fine high-frequency detail, not content.** They survive tile shuffling and high-pass filtering, but break under blur/low-pass. Under blur, 62–88 % of real photos are flagged as AI at the validation threshold.
5. **The 0.5 threshold is unusable** (20–43 % false positives on ADM test). Use a threshold calibrated on validation (gives 2–5 % FPR on clean test data).
6. **Training augmentation (blur + JPEG) trades accuracy for calibration**: −0.08 to −0.12 AUROC on clean data, but blurred real photos flagged as AI drop from 62 % to 15 %.
7. **Train on BigGAN → test on ADM generalises poorly (baseline 0.72, dual 0.79)**, although BigGAN itself is separated almost perfectly (0.99+). The other direction (ADM → BigGAN) works much better (0.85–0.92).
8. **More data helps most; a bigger network does not.** Baseline AUROC on `adm224` rises steadily from 0.798 (2k images per class) to 0.912 (20k), and is still rising. Doubling the channel width gave no gain (0.819 vs. 0.834 at the same 10 epochs).
9. **Training on both generators costs little**: a model trained on ADM + BigGAN (2k per class each) is within 0.01–0.02 AUROC of each specialist on its own generator (ADM 112: 0.839 vs. 0.847/0.849; BigGAN 112: 0.98 vs. 0.99+).
10. **Local crop size**: 128 px is clearly better than 64 or 32 px (biggan128: 0.914 vs. 0.901 / 0.864).

## Status and how to resume

| Experiment | Status |
| --- | --- |
| 1 Border shortcut, 2 thresholds, 11 spectra, 13 occlusion, 22 bootstrap CIs | done |
| 3/4/5 baseline vs local-only vs dual, 15 epochs, seed 17 | done |
| 7 robustness, 12 frequency bands, 14 tile shuffling (on seed-17 models) | done |
| 15 augmentation (baseline + dual) | done |
| 6 train BigGAN → test ADM (baseline + dual, with ADM 112 references) | done |
| 16 data scaling, 17 local crop size, 18 capacity | done |
| 21 joint ADM+BigGAN | done (rerun after removing a duplicate photo shared by both sources) |
| 3 seeds 29 and 43 | done |
| 19 real photos from other sources | blocked: needs non-ImageNet real photos |
| 20 more generators | blocked: only ADM and BigGAN archives are usable (GLIDE has 0 readable AI images, the other folders are empty) |

The whole plan has finished. Re-running the runner is safe: it skips every finished run, retrains only an interrupted one from scratch, and re-evaluates:

```bash
bash scripts/run_experiment_plan.sh ablations seeds
```

The run took four days of wall time instead of about 30 h of compute, because the computer went into standby several times and training pauses during standby. For long runs, set Windows sleep to "Never" when plugged in.

Typical durations: baseline 15 epochs ≈ 25 min, local-only ≈ 70 min, dual ≈ 80 min, evaluation of one model on all test sets ≈ 10 min.

## What changed in the data pipeline (read this before training anything)

* **Debiased GenImage builds** ([`scripts/prepare_genimage.py`](../scripts/prepare_genimage.py)): reads the split ZIPs in place, takes a JPEG-grid-aligned centre crop of each real image, and JPEG-compresses each AI image with quality/subsampling drawn from the real images. Without this, "PNG vs JPEG" and image size alone separate the classes (Grommelt et al., 2024, "Fake or JPEG?").
* **Border-free crops**: `data/genimage_adm_224` (inner 224 px) for training, `adm112` / `biggan112` (inner 112 px) for the cross-generator runs. Built with `python -m scripts.experiments perturb <manifest> all <out> crop:224`.
* **Builder fixes from this run** (in [`src/data/genimage.py`](../src/data/genimage.py), with tests): archive members that are not decodable images are skipped, and byte-identical duplicate images are written only once. The ADM archive contained 1 undecodable AI image and 2 duplicate real photos within the first 20k; the BigGAN archive had 1 duplicate real photo. Before the fix the 20k build crashed.
* Default views are now 128×128 (global resized view and native local crop).
* `data/` and `outputs/` are not in git. Every dataset can be rebuilt from `C:\data\ADM` and `C:\data\BigGAN` with the commands in the runner script.

## Test sets

All from GenImage `val/`, 1,000 real + 1,000 AI each, debiased.

| Name | Content |
| --- | --- |
| `adm224` | **Main test set.** ADM, inner 224 px, border-free |
| `adm256` | ADM full 256 px, with borders (shortcut check) |
| `adm128` | ADM centre 128 px |
| `biggan128` | BigGAN native 128 px (unseen generator) |
| `biggan128_border8` | BigGAN with an 8 px grey border on both classes |
| `adm112`, `biggan112` | inner 112 px, for the 112 px runs of experiment 6 |
| `adm224_<op>` | `adm224` with a perturbation applied identically to both classes |

Metrics: AUROC with 95 % bootstrap interval (1,000 class-stratified resamples), TPR at 5 % FPR, and FPR/TPR at the threshold that gave 5 % FPR on validation ("val threshold").

## Results

### Experiment 1 – the border shortcut (old 256 px checkpoints)

The old checkpoints (`outputs/adm-baseline`, `outputs/adm-dual`) were trained on full 256 px ADM images. Borders were modified identically for both classes.

| Test (ADM 256) | Old baseline | Old dual |
| --- | --- | --- |
| unchanged | 1.000 | 1.000 |
| 16 px grey border | 0.676 | 0.429 |
| 32 px grey border | 0.668 | 0.443 |
| 32 px reflected border | 0.559 | 0.405 |
| JPEG 50 / resample ×0.75 / blur σ=1 | 1.000 / 1.000 / 0.999 | 1.000 / 1.000 / 0.999 |
| ADM 224 (border cropped off) | 0.594 | 0.539 |
| BigGAN 128 | 0.499 | 0.571 |

Compression, resampling and blur do not hurt at all, but removing the border does. The old dual model even falls below chance, so it learnt "this border looks like ADM". Occlusion maps (experiment 13) agree: hiding a border cell changes the score 3.8× (baseline) and 124× (dual) more than hiding an interior cell, mostly the top row and left column.

![Occlusion, old 256 px dual model](figures/occlusion_old-adm256-dual.png)

The old 128 px models (`outputs/adm128-*`) were trained on a centre 128 crop, which avoids most of the border. They reach 0.741 (baseline) and 0.800 (dual) on `adm128`, and 0.78–0.81 on BigGAN.

### Experiments 3, 4, 5 – baseline vs. local-only vs. dual (seed 17, border-free, 15 epochs, cosine LR)

| Test set | Baseline (global only) | Local only | Dual-resolution |
| --- | --- | --- | --- |
| validation AUROC | 0.843 | 0.866 | **0.887** |
| **adm224** AUROC | 0.847 [0.830–0.863] | 0.897 [0.885–0.910] | **0.897** [0.884–0.911] |
| adm224 TPR @ 5 % FPR | 25.6 % | 47.4 % | **50.2 %** |
| adm128 | 0.755 | **0.897** | 0.855 |
| adm256 (with borders) | 0.845 | 0.897 | 0.924 |
| **biggan128 (unseen)** | 0.864 [0.848–0.880] | 0.890 [0.876–0.904] | **0.914** [0.902–0.926] |
| biggan128 TPR @ 5 % FPR | 17.9 % | 29.3 % | **49.7 %** |
| biggan128_border8 | 0.847 | 0.883 | 0.898 |

Notes:

* The local-only model gives identical numbers on adm128/224/256. That is expected: its evaluation crop is the image centre, which is the same pixels in all three sets.
* Dual is better on `adm256` (0.924) than on `adm224` (0.897): its global branch still picks up some border information when borders are present. Keep evaluating on border-free data.
* **Experiment 5 (training length):** validation AUROC was still rising at epoch 15 for all three models (dual: 0.796 after 6 epochs, 0.887 after 15). Longer training will probably help.
* Occlusion maps of the new models show no border preference (border/interior ratio 0.66–0.77, versus 3.8 and 124 before).

![Occlusion, new dual model](figures/occlusion_e3-dual-s17.png)

### Experiment 3 – the same comparison over three seeds (17, 29, 43)

Mean ± standard deviation over the three seeds; AUROC, then TPR at 5 % FPR.

| Test set | Baseline (global only) | Local only | Dual-resolution |
| --- | --- | --- | --- |
| **adm224** | 0.838 ± 0.008 / 27 % | **0.899 ± 0.002** / 48 % | **0.898 ± 0.003** / 49 % |
| adm128 | 0.758 ± 0.009 | **0.899 ± 0.002** | 0.866 ± 0.017 |
| adm256 (with borders) | 0.868 ± 0.041 | 0.899 ± 0.002 | **0.910 ± 0.012** |
| **biggan128 (unseen)** | 0.854 ± 0.021 / 17 % | 0.889 ± 0.013 / 32 % | **0.920 ± 0.007 / 52 %** |
| biggan128_border8 | 0.836 ± 0.019 | 0.882 ± 0.009 | **0.899 ± 0.012** |
| adm224 + JPEG 75 | 0.827 ± 0.008 | 0.863 ± 0.005 | **0.874 ± 0.002** |
| adm224 + blur σ = 1 | 0.646 ± 0.011 | 0.613 ± 0.033 | **0.672 ± 0.008** |

* The seed-17 picture holds. Local crops beat the baseline by about 0.06 AUROC on ADM, many times the seed spread.
* Local-only and dual are tied on ADM. Dual is clearly ahead on the unseen generator (0.920 vs. 0.889; TPR at 5 % FPR 52 % vs. 32 %) and under JPEG, and it varies least between seeds.
* The baseline's `adm256` result varies a lot between seeds (± 0.041): some seeds still use border information when it is present.

### Experiment 2 – thresholds

On `adm224`:

| Model | at 0.5: FPR / TPR | at val threshold: FPR / TPR |
| --- | --- | --- |
| Baseline | 26.5 % / 81.9 % | 5.4 % / 27.2 % |
| Local only | 22.0 % / 85.3 % | 2.4 % / 36.5 % |
| Dual | 19.7 % / 81.9 % | 3.3 % / 36.6 % |

The validation threshold carries over to clean test data (0.7–7.9 % FPR on all clean test sets). It does **not** hold under perturbations (see below). If we ship a decision, it must use a calibrated threshold, and at 5 % FPR we currently catch only about a third to a half of the fakes.

### Experiments 7, 12, 14 – robustness, frequency bands, content (AUROC on `adm224`, val-threshold FPR in brackets)

| Perturbation (both classes) | Baseline | Local only | Dual |
| --- | --- | --- | --- |
| none | 0.847 (5 %) | 0.897 (2 %) | 0.897 (3 %) |
| JPEG 90 | 0.839 (7 %) | 0.880 (4 %) | 0.887 (4 %) |
| JPEG 75 | 0.836 (8 %) | 0.859 (7 %) | 0.874 (6 %) |
| JPEG 50 | 0.829 (9 %) | 0.828 (12 %) | 0.856 (9 %) |
| resample ×0.75 and back | 0.816 (13 %) | 0.809 (19 %) | 0.831 (14 %) |
| **blur σ = 1** | 0.634 (**64 %**) | 0.601 (**81 %**) | 0.677 (**62 %**) |
| **low-pass 0.125 cyc/px** | 0.538 (**88 %**) | 0.492 (**99 %**) | 0.602 (**77 %**) |
| high-pass 0.125 cyc/px | 0.796 (0 %) | 0.865 (0 %) | 0.812 (0 %) |
| shuffle 32 px tiles | 0.787 (5 %) | 0.887 (5 %) | 0.859 (3 %) |
| shuffle 56 px tiles | 0.821 (2 %) | 0.893 (4 %) | 0.872 (4 %) |

* The evidence is in the **high frequencies**: keeping only them costs little, removing them destroys detection.
* Shuffling tiles (content destroyed) barely affects the local model, so it does not rely on semantic content.
* Blur makes real photos look generated (huge FPR), which matches the spectra below: ADM images have less fine noise than real photos.
* JPEG is handled reasonably well, because both classes are JPEG-compressed in training already.

### Experiment 11 – residual spectra

Mean power spectrum of the noise residual (image − 3×3 median), 500 images per class.

| Set | mean log10(AI / real) | peak over median |
| --- | --- | --- |
| ADM 256 / 224 / 128 | −0.40 / −0.39 / −0.34 | 0.38–0.44 |
| BigGAN 128 | −0.47 | **1.38** |

* ADM: about 2.5× **less** residual noise power than real photos (10^0.4), strongest at high diagonal frequencies, **no periodic peaks**.
* BigGAN: also less noise, plus **strong periodic peaks** (the upsampling grid), which is an easy, generator-specific trace.

![Residual spectra](figures/spectra.png)

### Experiment 15 – training augmentation (blur σ ∈ [0, 3] and JPEG q ∈ [30, 100], each p = 0.5)

| Test | Baseline | Baseline + aug | Dual | Dual + aug |
| --- | --- | --- | --- | --- |
| adm224 | **0.847** | 0.768 | **0.897** | 0.776 |
| biggan128 | **0.864** | 0.808 | **0.914** | 0.845 |
| JPEG 50 | 0.829 | 0.765 | 0.856 | 0.770 |
| blur σ=1 (FPR) | 0.634 (64 %) | 0.625 (**24 %**) | 0.677 (62 %) | 0.696 (**15 %**) |
| low-pass (FPR) | 0.538 (88 %) | 0.596 (**30 %**) | 0.602 (77 %) | 0.668 (**16 %**) |

Augmentation makes the models **cautious, not better**: they no longer call blurry real photos AI, but they still cannot separate blurred images and lose accuracy on clean images. Validation AUROC was still noisy and rising at epoch 15 (0.78–0.79), so these models are undertrained. Worth retrying with more epochs or a lower augmentation probability.

### Experiment 6 – train on BigGAN, test on ADM (inner 112 px, 112 px views, 10 epochs)

| Test | Baseline, BigGAN 112 | Baseline, ADM 112 (reference) | Dual, BigGAN 112 | Dual, ADM 112 (reference) |
| --- | --- | --- | --- | --- |
| validation | 0.994 | 0.824 | 0.988 | 0.823 |
| biggan112 | **0.996** (TPR@5 % 98 %) | 0.874 | **0.992** (96 %) | 0.873 |
| biggan128 (rescaled 128 → 112 for the global view) | 0.781 | 0.792 | **0.988** | 0.792 |
| **adm112** | **0.720** | 0.847 | **0.794** | 0.849 |
| adm224 / adm256 (rescaled) | 0.689 / 0.652 | 0.713 / 0.707 | 0.805 / 0.772 | 0.761 / 0.771 |

* BigGAN is easy (0.996 within the generator), but the model learns BigGAN's specific grid and transfers badly to ADM (0.72). ADM-trained models transfer better to BigGAN (0.87 here, 0.86–0.91 in the 224 runs). **Training on the harder generator generalises better.**
* **Scale matters a lot**: the same BigGAN images at 128 px, shrunk to the 112 px view, drop from 0.996 to 0.781, because resampling smears the periodic grid. The ADM 112 model also drops on the 224/256 sets, which have to be downscaled. Test images should be at the training resolution, or scale must be part of training.
* **The dual model fixes the scale problem**: its local branch sees native pixels, so biggan128 stays at 0.988 where the baseline drops to 0.781. It also transfers better to ADM (0.794 vs. 0.720), but still clearly below a model trained on ADM.

### Experiment 21 – train on ADM and BigGAN together (inner 112 px, 2,000 per class from each, 10 epochs)

| Test | Baseline joint | Dual joint | Best specialist (exp. 6) |
| --- | --- | --- | --- |
| validation (both generators) | 0.896 | 0.895 | – |
| adm112 | 0.839 | 0.839 | 0.849 (dual, ADM 112) |
| biggan112 | 0.979 | 0.978 | 0.996 (baseline, BigGAN 112) |
| biggan128 | 0.825 | **0.963** | 0.988 (dual, BigGAN 112) |
| adm224 | 0.704 | 0.773 | 0.805 (dual, BigGAN 112) |

* One model for both generators loses only 0.01–0.02 AUROC against each specialist, with half as many images of each generator. More generators in training is the most promising route to better generalisation, and it is cheap.
* At validation-calibrated thresholds, false positives are 3–5 % on the 112 px sets, but 13–37 % on the rescaled 224/256 sets. Test at the training resolution.
* The first attempt failed because one ImageNet photo appears in both sources under two different names. The merge step now also removes byte-identical duplicates (`skipped_duplicate_content`).

### Experiment 16 – amount of training data (baseline, nested subsets of one 20k build, 10 epochs)

| Images per class | 2,000 | 4,000 | 10,000 | 20,000 |
| --- | --- | --- | --- | --- |
| validation AUROC | 0.785 | 0.823 | 0.861 | 0.900 |
| **adm224** | 0.798 | 0.834 | 0.872 | **0.912** |
| adm224 TPR @ 5 % FPR | 25 % | 28 % | 38 % | **55 %** |
| biggan128 (unseen) | 0.802 | 0.850 | 0.889 | **0.913** |
| adm128 | 0.741 | 0.752 | 0.761 | 0.753 |

* Each doubling of the data adds about 0.03–0.04 AUROC, with no sign of saturation. At 20k per class the **global-only baseline beats the 4k dual model** on `adm224` (0.912 vs. 0.898).
* `adm128` barely moves (0.74–0.76): the global branch is trained on 224 px images downscaled to 128, so it does not see native 128 px statistics. This is the scale problem again, not a data problem.

### Experiment 17 – local crop size (dual, 10 epochs; the 128 px reference has 15 epochs)

| Local crop | 32 px | 64 px | 128 px (exp. 3, seed 17) |
| --- | --- | --- | --- |
| validation AUROC | 0.817 | 0.845 | 0.887 |
| adm224 | 0.824 | 0.849 | 0.897 |
| adm128 | 0.701 | 0.798 | 0.855 |
| biggan128 | 0.864 | 0.901 | 0.914 |

* Larger crops are better. Part of the gap to 128 px comes from the longer training, but the 32 → 64 step (same epochs) is already +0.025 to +0.10. Keep 128 px.

### Experiment 18 – model capacity (wider networks)

| | Baseline, standard | Baseline, wide (channels 32/64/128) | Dual, standard | Dual, wide (base_channels 32) |
| --- | --- | --- | --- | --- |
| epochs | 10 (exp. 16, 4k) | 10 | 15 | 6 (cost ×4 per epoch) |
| adm224 | 0.834 | 0.819 | 0.897 | 0.797 |
| biggan128 | 0.850 | 0.853 | 0.914 | 0.848 |

* With the same epochs, the wider baseline is no better. **Capacity is not the bottleneck; data is** (experiment 16).
* The wide dual model only got 6 epochs and is undertrained (train accuracy 0.72 vs. about 0.82). This is not a fair comparison, so no conclusion is drawn for the dual model.

## Known limitations

* **Single seed outside experiment 3.** The seed spread there is 0.002–0.02 AUROC (up to 0.04 on `adm256`). Differences smaller than about 0.02–0.03 in the single-seed experiments may not hold.
* **Two generators in total.** "Unseen generator" means BigGAN only (or ADM in experiment 6).
* **Real images are all ImageNet** with standard JPEG tables. False positives on other photo sources (phones, other cameras, social media re-encodes) are untested (experiment 19).
* BigGAN real test images and ADM real test images are both ImageNet `val` and can overlap. This affects only comparisons between test sets, not training.
* The global view of the 224 px main runs is downscaled ×1.75, while `adm128`/`biggan128` are not rescaled. Comparisons of the global branch across these sets mix two effects.
* Absolute numbers are modest (best TPR at 5 % FPR ≈ 50 %). This is a small CPU model trained for 15 epochs on 8,000 images.

## Suggested next steps

1. **Use more data**: train the dual model on the 20k-per-class build (experiment 16 shows no saturation). Expect several hours per run on this CPU; a GPU would help.
2. **Train on several generators** (experiment 21). Get more GenImage archives (complete GLIDE, SD 1.4/1.5, Midjourney, VQDM, Wukong).
3. Train longer (e.g. 30 epochs): every curve was still rising at the end.
4. Make the global branch scale-robust (random resize in training) or drop it in favour of several local crops. The local crop carries most of the signal, and it is what keeps the dual model stable across resolutions.
5. Get non-ImageNet real photos for a false-positive test (experiment 19).
6. Always report AUROC + TPR at a fixed FPR with a validation-calibrated threshold, never accuracy at 0.5.

## Where the files are (local machine, not in git)

| What | Path |
| --- | --- |
| Run directories (checkpoints, per-epoch metrics, config) | `outputs/plan/runs/<run>/` |
| Predictions, metrics and summaries per test set | `outputs/plan/analysis/<run>/<test set>/` |
| All summaries in one file | `outputs/plan/analysis/summary.json` |
| Occlusion maps, spectra | `outputs/plan/analysis/occlusion/`, `outputs/plan/analysis/spectra/` |
| Runner log | `outputs/plan/plan.log`, per-step logs in `outputs/plan/logs/` |

Re-create the summary tables after new runs with `python -m scripts.experiments summarise outputs/plan/analysis`.
