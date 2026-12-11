# Performance follow-up: native PyTorch on CC 7.5

Measured on 2026-12-11, following commit `5bcc293`. Hardware and the JPEG96
shortcut controls are the same as in the [initial benchmark](gpu_benchmark.md).
All measurements retain FP32, deterministic algorithms and native local pixels.

## Triton compatibility

The local device reports compute capability **7.5**. The installed stack is
PyTorch 2.14.1+cu126 and Triton 3.8.0. Triton's current
[official support matrix](https://github.com/triton-lang/triton#compatibility)
lists NVIDIA CC 8.0+. This is an official-support limitation, not proof that
every kernel is impossible: a local `torch.compile(..., fullgraph=True)` test of
`sin(x) + 2*x` compiled and passed numerical comparison on this GPU.
That small probe does not establish supported or reliable full-model compilation,
and no Triton-dependent execution path was added.

## Native GPU candidates

An exploratory resident-batch comparison used ten warmup steps and 100 measured
steps per candidate against commit `5bcc293`. These single sequential runs screen
obvious regressions; small percentage differences are not statistically established
speedups.

| Dual detector candidate | Batch 16 images/s | Batch 64 images/s |
| --- | ---: | ---: |
| Existing implementation | 215.8 | 345.3 |
| Indexed patch routing | 218.8 | 346.2 |
| Native fused AdamW | 212.6 | 341.3 |
| cuDNN channels-last layout | 185.1 | 294.5 |
| Indexed routing + fused AdamW | 215.4 | 341.7 |

Channels-last was about 14% slower, and fused AdamW provided no improvement.
Neither was retained. Both also changed floating-point training trajectories in
the repeated-batch probe, so they cannot be treated as bitwise-neutral switches.
Indexed routing preserved the measured loss, accuracy and loss variance exactly.

## End-to-end measurements

The controlled CNN comparison uses the final code with and without `--all-views`,
batch size 64, ten warmup steps and two 200-step repetitions (12,800 measured
images per run). Both arms read the same image sequence and manifest:

| CNN preparation | Two workers, images/s | Six workers, images/s | Peak tensor MiB |
| --- | ---: | ---: | ---: |
| Both views | 446.8 | 801.8 | 228.5 |
| Required global view only | 511.1 | 939.7 | 216.5 |

Removing unused local views improves throughput **14.4% with two workers** and
17.2% on average with six. The six-worker selected-view runs vary from 905.7 to
973.6 images/s, so the precise gain is less stable. All four paired runs produce
exactly identical training loss, accuracy and batch-loss variance. The small CNN
still remains input-bound; this does not make it a GPU-saturated workload.
A warmed single-process profile of 256 selected-view samples takes 0.954 s:
0.501 s (53%) is image decoding and 0.222 s (23%) is resizing. Those operations
now dominate the remaining input cost. Changing the decoder or resampler would
need a separate pixel-parity check; the current optimization keeps both intact.

The updated dual loop reaches 210.9 images/s at batch 16 and 335.8 at batch 64
(two workers, two 160-step repetitions), with about 97% and 99% GPU activity.
This is consistent with the already compute-limited previous implementation;
removing mask synchronizations is a small improvement, not a large new speedup.

Flow pretraining remains GPU-bound: 170.7 images/s with both views versus 171.9
with local views only, both at about 99% GPU activity. That sub-1% difference is
within the range of timing noise. All four paired end-to-end/resident runs also
have exactly identical loss totals. The gain here is reduced unnecessary CPU
work and transfers, rather than a demonstrated material GPU throughput increase.

The ten-step CUDA profile attributes roughly 78% of GPU time to convolution
backward work. Indexed routing reduces `cudaStreamSynchronize` calls from 51 to
11 and removes the 30 `aten::nonzero` calls on CUDA. Most remaining CPU time in
synchronization is waiting for useful GPU work; it is not all removable overhead.
Finite-loss checks remain in place before every optimizer update.

## Retained changes

- `move_batch` derives row-major valid-patch indices from the CPU mask. The
  detector uses `index_select` and `index_copy_`, avoiding CUDA boolean indexing's
  data-dependent output sizing. Direct model calls without prepared indices still
  work. If a caller changes a moved batch's mask, its derived `local_indices`
  must also be updated or removed. These indices derive only from the existing
  validity mask and expose no additional source/class information to the model.
- Training, evaluation and inference prepare only the views the model consumes:
  global for the baseline CNN, local for spectral pretraining, and both for dual
  detectors. Local-only preparation also avoids copying the full shared square.
  This removes unused tensor construction, collation, pinned-memory copies and
  host-to-device transfers. The default `build_datasets` and `ImageViews` APIs
  still return both views for audits and existing callers.
- Spectral pretraining checks real-only labels while they are still on the CPU
  and accumulates detached loss totals on the device in float64. Only the final
  epoch total is copied back, retaining the original double-precision aggregation.

Selective view generation preserves the shared-square coordinates, trim
eligibility rule, deterministic epoch/sample crop seeds and all retained pixels.
It does not cache fixed crops, resize local patches or change JPEG processing.
No optimizer, precision, loss weighting or checkpoint parameter schema changed.
Existing exact-resume source checks still require a new run after code changes.

## Validation and evidence

All **31 tests pass**, including byte-exact selective views for training and
evaluation, both geometries, two epochs, one/four patches and small/exact-size
inputs. Indexed and boolean routing produce exactly equal outputs and parameter
gradients on CPU and CUDA for full, partial and empty masks. Existing checkpoint
resume, spectral pretraining/transfer, codec and split-leakage tests also pass.

- [Candidate measurements](../outputs/performance-followup-20261211/probe.json)
- [Original CUDA profile](../outputs/performance-followup-20261211/profile-current.txt)
- [Indexed CUDA profile](../outputs/performance-followup-20261211/profile-indexed.txt)
- [Local compiler probe](../outputs/performance-followup-20261211/compile_probe.json)
- [Remaining CPU input profile](../outputs/performance-followup-20261211/input-profile.txt)
- [CNN full-view control](../outputs/gpu-followup-cnn-all-20261211/benchmark.json)
- [CNN required views](../outputs/gpu-followup-cnn-required-20261211/benchmark.json)
- [Updated dual loop](../outputs/gpu-followup-dual-20261211/benchmark.json)
- [Flow full-view control](../outputs/gpu-followup-flow-all-20261211/benchmark.json)
- [Flow required local views](../outputs/gpu-followup-flow-required-20261211/benchmark.json)

The temporary candidate implementation and Chrome traces are retained in the
same output directory. The production benchmark's `--all-views` flag reproduces
the full-view preparation control without changing the model or geometry.

```bash
python -m scripts.benchmark_training --output outputs/cnn-full-new --all-views \
  --batch-sizes 64 --workers 2 6 --modes end_to_end --steps 200 -- model=baseline
python -m scripts.benchmark_training --output outputs/cnn-required-new \
  --batch-sizes 64 --workers 2 6 --modes end_to_end --steps 200 -- model=baseline
python -m scripts.benchmark_training --output outputs/flow-full-new --all-views \
  --pretrain --batch-sizes 16 --workers 2 --steps 40 -- spectral=flow
python -m scripts.benchmark_training --output outputs/flow-required-new \
  --pretrain --batch-sizes 16 --workers 2 --steps 40 -- spectral=flow
```
