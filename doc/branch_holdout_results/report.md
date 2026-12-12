# Midjourney / COCO experiment results

Generated is positive. Each model's threshold is selected on the separate real-only calibration cohort at target FPR 1%. All values below are means across seeds; these are not ensemble predictions.

| Suite | Model | AUROC | FPR | TPR |
| --- | --- | ---: | ---: | ---: |
| id | lr-0.001/scratch | 0.8826 | 0.0117 | 0.4407 |
| id | lr-0.001/supervised | 0.7705 | 0.0090 | 0.1470 |
| id | lr-0.001/masked | 0.9884 | 0.0120 | 0.7710 |
| id | lr-0.001/masked_spectral | 0.9872 | 0.0160 | 0.7630 |
| id | lr-0.0003/scratch | 0.9928 | 0.0193 | 0.8960 |
| id | lr-0.0003/supervised | 0.9923 | 0.0173 | 0.8990 |
| id | lr-0.0003/masked | 0.9786 | 0.0100 | 0.6313 |
| id | lr-0.0003/masked_spectral | 0.9748 | 0.0107 | 0.6010 |
| generator_ood | lr-0.001/scratch | 0.7751 | 0.0117 | 0.2383 |
| generator_ood | lr-0.001/supervised | 0.6013 | 0.0090 | 0.0340 |
| generator_ood | lr-0.001/masked | 0.9390 | 0.0120 | 0.3607 |
| generator_ood | lr-0.001/masked_spectral | 0.9341 | 0.0160 | 0.3787 |
| generator_ood | lr-0.0003/scratch | 0.9528 | 0.0193 | 0.5397 |
| generator_ood | lr-0.0003/supervised | 0.9476 | 0.0173 | 0.5090 |
| generator_ood | lr-0.0003/masked | 0.9120 | 0.0100 | 0.2367 |
| generator_ood | lr-0.0003/masked_spectral | 0.8974 | 0.0107 | 0.2000 |
| real_ood | lr-0.001/scratch | 0.8997 | 0.0133 | 0.4407 |
| real_ood | lr-0.001/supervised | 0.8160 | 0.0080 | 0.1470 |
| real_ood | lr-0.001/masked | 0.9839 | 0.0177 | 0.7710 |
| real_ood | lr-0.001/masked_spectral | 0.9821 | 0.0203 | 0.7630 |
| real_ood | lr-0.0003/scratch | 0.9885 | 0.0267 | 0.8960 |
| real_ood | lr-0.0003/supervised | 0.9903 | 0.0227 | 0.8990 |
| real_ood | lr-0.0003/masked | 0.9722 | 0.0147 | 0.6313 |
| real_ood | lr-0.0003/masked_spectral | 0.9695 | 0.0157 | 0.6010 |
| both_ood | lr-0.001/scratch | 0.7887 | 0.0133 | 0.2383 |
| both_ood | lr-0.001/supervised | 0.6527 | 0.0080 | 0.0340 |
| both_ood | lr-0.001/masked | 0.9280 | 0.0177 | 0.3607 |
| both_ood | lr-0.001/masked_spectral | 0.9226 | 0.0203 | 0.3787 |
| both_ood | lr-0.0003/scratch | 0.9443 | 0.0267 | 0.5397 |
| both_ood | lr-0.0003/supervised | 0.9445 | 0.0227 | 0.5090 |
| both_ood | lr-0.0003/masked | 0.8986 | 0.0147 | 0.2367 |
| both_ood | lr-0.0003/masked_spectral | 0.8859 | 0.0157 | 0.2000 |

Seed spread, per-generator metrics, confusion counts and paired group-bootstrap intervals are in `report.json`.

- GenImage images were previously used for shortcut/compatibility diagnostics; this is a newly frozen exploratory benchmark, not a historically untouched test.
- pHash candidates are conservatively excluded without claiming verified duplicate identity; undetected crops/semantic relatives may remain.
- COCO sampling is a fixed hash-ranked sample with category coverage reported, not equal-category sampling or a camera-original guarantee.
- COCO retains its supplied processing history; Tiny-GenImage uses the existing final-codec-matched JPEG96 variant.
- One held-out family supports only a limited within-GenImage generalization claim.
- Bootstrap intervals condition on fitted models and thresholds; calibration uncertainty is not resampled.

- Paired bootstrap reference: `lr-0.0003/scratch`, specified from development results before this evaluation.
- Previously opened Midjourney/COCO benchmark; follow-up comparison, not a new untouched holdout. No model fitting or test-based checkpoint selection.
