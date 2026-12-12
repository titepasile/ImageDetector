# Branch pretraining and learning rate

Development-validation results; selection uses the last ten joint-training epochs. No calibration or final-test scoring.

| Recipe | LR | Fused macro AUROC, mean ± seed SD | Worst seed | Local AUROC, mean |
| --- | ---: | ---: | ---: | ---: |
| scratch | 0.001 | 0.8842 ± 0.1366 | 0.7314 | 0.8140 |
| supervised | 0.001 | 0.7738 ± 0.0556 | 0.7376 | 0.6457 |
| masked | 0.001 | 0.9902 ± 0.0015 | 0.9888 | 0.9880 |
| masked_spectral | 0.001 | 0.9880 ± 0.0017 | 0.9862 | 0.9843 |
| scratch | 0.0003 | 0.9957 ± 0.0003 | 0.9954 | 0.9938 |
| supervised | 0.0003 | 0.9956 ± 0.0008 | 0.9947 | 0.9944 |
| masked | 0.0003 | 0.9814 ± 0.0042 | 0.9770 | 0.9817 |
| masked_spectral | 0.0003 | 0.9818 ± 0.0023 | 0.9792 | 0.9797 |
