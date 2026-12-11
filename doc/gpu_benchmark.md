# GPU throughput with shortcut mitigation

This records the initial optimization in commit `5bcc293`. See the
[performance follow-up](performance_followup.md) for subsequent measurements and changes.

Measured locally on 2026-12-11 on a Quadro T2000 with Max-Q Design (4 GiB,
35 W power limit), an i7-10750H (6 cores / 12 threads), PyTorch 2.14.1+cu126,
CUDA runtime 12.6, NVIDIA driver 595.112.07.

The dual-resolution detector can keep this GPU busy with the shortcut controls
enabled. Its original single-process loader is the main avoidable bottleneck.
With the same batch size of 16, the optimized defaults reach approximately
208 images/s and 94% GPU utilization, versus 124 images/s and 55% originally.

## Dual-detector sweep

Means of two runs, with one native patch per image:

| Implementation | Batch | Workers | Images/s | GPU active | Peak tensor MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 16 | 0 | 123.7 | 55.3% | 274 |
| Original, workers only | 16 | 2 | 204.9 | 91.9% | 274 |
| Original, workers only | 32 | 4 | 264.4 | 94.7% | 476 |
| Optimized, serial loading | 16 | 0 | 185.6 | 83.1% | 274 |
| **Optimized defaults** | **16** | **2** | **208.3** | **94.3%** | **274** |
| Optimized | 32 | 2 | 272.4 | 96.5% | 476 |
| Optimized | 64 | 2 | 318.6 | 92.7% | 884 |
| Optimized | 128 | 2 | 303.8 | 98.8% | 1,742 |

At batch 16, the optimized end-to-end rate is 98.7% of its 211.1 images/s
resident rate. At batch 32 it is 99.0% of 275.1 images/s. The default change
therefore delivers **1.68× throughput at the original batch size**, with no
loss/precision changes. The original code can already keep the GPU substantially
busier simply by enabling loader workers.

The two batch-64 runs varied from 301.1 to 336.1 images/s; one experienced a
3.13-second total loader wait. Its resident comparison was stable at 339.0
images/s. Batch 128 completes, but emits cuDNN workspace allocation retries,
reserves about 2,980 MiB and is slower than batch 64 despite higher GPU activity.
Filling memory or maximizing the utilization percentage alone is not the goal.

A longer confirmation used two repetitions of **200 timed steps**, each reading
12,800 training images after warmup:

| Batch 64 loader | Images/s, run 1 / run 2 | Mean GPU active | Peak tensor MiB |
| --- | ---: | ---: | ---: |
| Two workers | 339.9 / 332.3 | 97.7% | 884 |
| Four workers | 331.1 / 329.7 | 97.7% | 884 |

Each run spent only 0.05 seconds total waiting for loader batches. Four workers
did not improve this compute-limited workload. For this GPU, use the two-worker
defaults and optionally increase the batch size to 64:

```bash
python -m scripts.train data=tiny_genimage_jpeg96 model=dual_resolution \
  device=cuda loader.batch_size=64
```

This averages **336.1 images/s**, about 2.72× the original batch-16 default's
throughput, with the batch-size caveat below. Batch 32 is also an effective,
lower-memory option. No larger batch or precision change is applied by default.

## Other workloads

The small `model=baseline` CNN is still input-bound on this dataset. At batch 64,
two workers reach 437.3 images/s and 11.3% GPU activity; four workers reach
695.3 images/s and 19.1%. A longer 200-step worker sweep reaches **815.0 images/s
with six workers** (20.9% GPU activity) and 817.2 with eight (20.2%). Six workers
are sufficient on this six-core CPU; eight make no material improvement.
A separate resident comparison over 1,000 steps per repetition reaches 5,962.0
images/s and 92.7% GPU activity. Decoding and view preparation cannot feed this
much lighter network fast enough; actual input throughput is only about 14% of
that reference. The dual-detector conclusion must not be generalized to every
architecture. To use the best tested practical loader for the small CNN:

```bash
python -m scripts.train data=tiny_genimage_jpeg96 model=baseline \
  device=cuda loader.batch_size=64 loader.workers=6
```

The initial resident CNN measurements in the shorter sweep lasted less than a
second and have unreliable utilization samples; use the longer resident report
linked below instead.

The real-only spectral objectives do keep the GPU busy with the same native
patches and frequency split:

| Pretraining objective, batch 16 / two workers | Images/s | Resident images/s | GPU active | Peak tensor MiB |
| --- | ---: | ---: | ---: | ---: |
| Reconstruction | 171.4 | 173.0 | 98.4% | 609 |
| Flow matching | 169.7 | 171.0 | 98.5% | 610 |

These are two 40-step repetitions per mode. Both remain within 1% of the
resident reference while retaining real-only training and low-frequency-only
conditioning.

The dual detector **with frozen flow evidence** also reaches 95.6 images/s at
batch 16 / two workers, versus 95.3 images/s resident (within timing variation),
with about 97% GPU activity and 420 MiB peak tensor allocation. This includes all
three fixed flow probes and the two trainable image branches. Its reference is
randomly initialized for timing; no accuracy or quality claim follows.

## Controls and measurement

All detector measurements use the 18,368-image training split of
`data/tiny-genimage-jpeg96/samples.jsonl`, including both classes and all seven
generator families. Pretraining uses only its 9,184 real training images.
The complete manifest is checksum- and split-validated before timing.

The production training loops execute forward, weighted classification/auxiliary
losses (or the spectral objective), backward, gradient clipping, AdamW, finite-loss
checks and metric accumulation. Settings remain FP32, seed 17, deterministic
algorithms, one PyTorch CPU thread, shared-square geometry, a two-pixel trim,
128×128 global/native local views and one patch. No JPEG re-encode, crop-policy,
class/group weighting, masking or spectral-condition change was made.

Each sweep case has ten warmup steps and two repetitions of 80 timed optimizer
steps, apart from the explicitly longer confirmations/resident CNN comparison
and the spectral pretraining checks (40 measured steps). CUDA is synchronized at
timing boundaries, not after every operation.
The `resident` comparison repeats one real batch already on the GPU; it is a
compute-throughput reference, not dataset throughput. The `end_to_end` cases
decode and crop newly shuffled real files throughout the timed interval. Runs
use fresh random weights, including any frozen reference or ImageNet backbone;
they establish computational cost, not trained-model accuracy.

NVML (`nvidia-smi`) is sampled every 200 ms. GPU utilization measures time with
active kernels, **not** achieved FLOPS or multiprocessor occupancy. Loader wait
is host time inside `next(loader)` and can overlap previously queued GPU work;
it is not itself a measurement of GPU idle time. Peak allocation is PyTorch
tensor memory; reserved memory and total GPU memory use are also in the JSON.

Initialization, worker startup, full-manifest validation, validation inference,
MLflow logging and checkpoints are outside the steady-state timings. Full
manifest validation took about 10 seconds in the original run. These are local
filesystem measurements after inventory reads, not a cold-storage benchmark.
Runs execute sequentially on a laptop; temperatures and SM clocks are retained
in the raw samples. Small percentage differences can reflect thermal or scheduling
variation rather than a reliable implementation improvement.

## Changes

- The default loader uses two workers, two prefetched batches per worker, and
  pinned host memory on CUDA. Transfers to CUDA are nonblocking; transfers back
  to CPU remain blocking. Batch size stays at 16.
- Opaque RGB inputs bypass redundant RGBA conversion, full-resolution white
  background allocation, alpha compositing and conversion back to RGB. EXIF
  orientation still runs. Transparent and other color modes retain the original
  compositing path, including RGB PNG transparency keys.
- Validation copies targets and route masks to CPU once per batch rather than
  doing scalar GPU reads for every image. Validation speed was not included in
  the training figures.
- Workers are recreated each epoch so crop seeds include the correct epoch.
  Persistent workers would require explicit epoch propagation before enabling.

The regression suite passes all 28 tests, including byte-exact canonical pixels
for all eight EXIF orientations, RGB transparency, palette/alpha/grayscale/CMYK
inputs, native patches, codec matching, class/split guards, deterministic crops
across worker counts, exact CPU checkpoint resume and CUDA transfer parity.
The original and optimized GPU sweeps also produced exactly equal training loss,
accuracy and batch-loss variance in all 12 directly matched cases (batch sizes
16/32, workers 0/2, and the resident comparisons).

## Reproduction and evidence

```bash
# Fresh output directories are required; no trained checkpoint is written.
python -m scripts.benchmark_training --output outputs/gpu-new \
  --batch-sizes 16 32 64 128 --workers 0 2 --steps 80 --repeats 2

# Other workloads, with Hydra overrides after --:
python -m scripts.benchmark_training --output outputs/gpu-cnn-new \
  --batch-sizes 16 64 --workers 2 4 -- model=baseline
python -m scripts.benchmark_training --output outputs/gpu-flow-new \
  --pretrain --batch-sizes 16 --workers 2 -- spectral=flow

# Sustained dual training, CNN loader saturation, and a longer compute reference:
python -m scripts.benchmark_training --output outputs/gpu-confirm-new \
  --batch-sizes 64 --workers 2 4 --modes end_to_end --steps 200
python -m scripts.benchmark_training --output outputs/gpu-cnn-workers-new \
  --batch-sizes 64 --workers 6 8 --modes end_to_end --steps 200 -- model=baseline
python -m scripts.benchmark_training --output outputs/gpu-cnn-resident-new \
  --batch-sizes 64 --modes resident --steps 1000 -- model=baseline
python -m scripts.benchmark_training --output outputs/gpu-flow-detector-new \
  --batch-sizes 16 --workers 2 -- spectral=flow
```

Each output directory contains `benchmark.json` with raw GPU samples, per-run
throughput, memory, family counts, configuration, dataset fingerprint and source
hash, plus `source.zip` with the exact code/configuration used. Original and
optimized source snapshots are kept separately:

- [Original implementation sweep](../outputs/gpu-baseline-20261211/benchmark.json)
- [Optimized implementation sweep](../outputs/gpu-optimized-sweep-20261211/benchmark.json)
- [Longer batch-64 confirmation](../outputs/gpu-confirm-20261211/benchmark.json)
- [Small baseline CNN](../outputs/gpu-cnn-20261211/benchmark.json)
- [CNN six/eight-worker confirmation](../outputs/gpu-cnn-workers-20261211/benchmark.json)
- [Longer resident CNN reference](../outputs/gpu-cnn-resident-20261211/benchmark.json)
- [Reconstruction pretraining](../outputs/gpu-reconstruction-20261211/benchmark.json)
- [Flow pretraining](../outputs/gpu-flow-20261211/benchmark.json)
- [Dual detector with flow evidence](../outputs/gpu-flow-detector-20261211/benchmark.json)

The dataset's remaining shortcut limitations still apply; see
[shortcut mitigation](shortcut_mitigation.md). Faster training does not establish
robust detection accuracy, and changing batch size needs a separate learning-rate
and accuracy experiment.
