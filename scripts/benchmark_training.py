"""Benchmark the production training loops without saving or selecting a model.

Example: python -m scripts.benchmark_training --output outputs/gpu-new --workers 0 2
The default uses the real JPEG96-matched inventory and the dual detector.
"""

import argparse
from collections import Counter
import gc
import itertools
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import torch

from scripts.train import absolute_paths
from src.data.dataset import build_datasets
from src.data.views import required_views
from src.model.model import build_model
from src.model.spectral import build_reference
from src.runtime import get_device, move_batch, seed_everything, source_snapshot
from src.training import make_loader, spectral_epoch, train_detector_epoch

ROOT = Path(__file__).resolve().parents[1]


class MeasuredBatches:
    def __init__(self, iterator, steps):
        self.iterator, self.steps = iterator, steps
        self.wait_seconds = 0.0
        self.samples = 0
        self.families = Counter()

    def __iter__(self):
        for _ in range(self.steps):
            start = time.perf_counter()
            try:
                batch = next(self.iterator)
            except StopIteration as error:
                raise ValueError(
                    "Not enough batches; reduce steps or batch size"
                ) from error
            self.wait_seconds += time.perf_counter() - start
            self.samples += len(batch["target"])
            self.families.update(batch["generator_family"])
            yield batch


class GPUSampler:
    """Keep raw 200ms NVML samples; summarize only the measured interval."""

    fields = [
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "power.draw",
        "temperature.gpu",
        "clocks.sm",
    ]

    def __enter__(self):
        self.file = tempfile.TemporaryFile(mode="w+")
        self.process = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=" + ",".join(self.fields),
                "--format=csv,noheader,nounits",
                "--loop-ms=200",
                "--id=0",
            ],
            stdout=self.file,
            stderr=subprocess.DEVNULL,
        )
        return self

    def __exit__(self, *args):
        self.process.terminate()
        self.process.wait()
        self.file.seek(0)
        self.rows = []
        for line in self.file:
            try:
                self.rows.append(dict(zip(self.fields, map(float, line.split(",")))))
            except ValueError:
                continue
        self.file.close()

    def summary(self):
        return {
            "samples": len(self.rows),
            "mean": (
                {
                    key: statistics.mean(row[key] for row in self.rows)
                    for key in self.fields
                }
                if self.rows
                else {}
            ),
            "raw": self.rows,
        }


def run_case(config, dataset, mode, warmup, steps):
    device = get_device(config.device)
    seed_everything(config.seed, config.deterministic, config.threads)
    loader = make_loader(dataset, config, training=True)
    iterator = iter(loader)
    model = optimizer = None
    if mode != "loader":
        model = (
            build_reference(config.spectral)
            if config.task == "pretrain"
            else build_model(config, download_weights=False)
        ).to(device)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=config.optimizer.lr,
            weight_decay=config.optimizer.weight_decay,
        )
    if mode == "resident":
        # A compute reference, not dataset throughput: repeat one actual batch.
        iterator = itertools.repeat(move_batch(next(iterator), device))

    def consume(batches):
        if mode == "loader":
            for _ in batches:
                pass
            return None
        epoch = spectral_epoch if config.task == "pretrain" else train_detector_epoch
        return epoch(model, batches, optimizer, config, device)

    consume(MeasuredBatches(iterator, warmup))
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    measured = MeasuredBatches(iterator, steps)
    with GPUSampler() as sampler:
        start = time.perf_counter()
        metrics = consume(measured)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
    return {
        "seconds": elapsed,
        "images_per_second": measured.samples / elapsed,
        "samples": measured.samples,
        "steps": steps,
        "loader_wait_seconds": measured.wait_seconds,
        "loader_wait_fraction": measured.wait_seconds / elapsed,
        "families": dict(measured.families),
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
        "gpu": sampler.summary(),
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[16])
    parser.add_argument("--workers", type=int, nargs="+", default=[0, 2, 4])
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["end_to_end", "resident", "loader"],
        default=["end_to_end", "resident"],
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--pretrain", action="store_true")
    parser.add_argument(
        "--all-views",
        action="store_true",
        help="Compute both views even when unused, for cost comparisons",
    )
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    if (
        min(args.batch_sizes) < 1
        or min(args.workers) < 0
        or min(args.warmup, args.steps, args.repeats) < 1
    ):
        parser.error(
            "Use positive batch sizes, warmup, steps, repeats and nonnegative workers"
        )
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable; this benchmark requires host GPU access")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "", "0"):
        parser.error(
            "Use physical GPU 0: the nvidia-smi sampler does not remap CUDA_VISIBLE_DEVICES"
        )
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        config = absolute_paths(
            compose(
                config_name="pretrain" if args.pretrain else "config",
                overrides=[
                    "data=tiny_genimage_jpeg96",
                    "model=dual_resolution",
                    "device=cuda",
                    *args.overrides,
                ],
            )
        )
    if get_device(config.device) != torch.device("cuda"):
        parser.error("This sampler supports device=cuda (physical GPU 0) only")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "config": OmegaConf.to_container(config, resolve=True),
        "source_sha256": source_snapshot(args.output),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(),
        "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory / 2**20,
        "warmup_steps": args.warmup,
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "note": "FP32 unless configured otherwise. Fresh random weights, no accuracy claim. "
        "Resident repeats one real batch; initialization, inventory checks, validation, "
        "checkpointing and worker startup are excluded from steady-state throughput.",
        "cases": [],
    }
    start = time.perf_counter()
    datasets, fingerprint = build_datasets(
        config,
        real_only=config.task == "pretrain",
        view_mode="both" if args.all_views else required_views(config),
    )
    report.update(
        inventory_seconds=time.perf_counter() - start, data_fingerprint=fingerprint
    )
    dataset = datasets[config.data.train_split]
    report["training_samples"] = len(dataset)
    for batch_size in args.batch_sizes:
        for mode in args.modes:
            for workers in ([0] if mode == "resident" else args.workers):
                config.loader.batch_size, config.loader.workers = batch_size, workers
                for repeat in range(args.repeats):
                    gc.collect()
                    torch.cuda.empty_cache()
                    case = dict(
                        mode=mode, batch_size=batch_size, workers=workers, repeat=repeat
                    )
                    print(json.dumps({"starting": case}), flush=True)
                    try:
                        case.update(
                            run_case(config, dataset, mode, args.warmup, args.steps)
                        )
                    except torch.cuda.OutOfMemoryError:
                        case["error"] = "CUDA out of memory"
                    report["cases"].append(case)
                    (args.output / "benchmark.json").write_text(
                        json.dumps(report, indent=2) + "\n"
                    )
                    print(
                        json.dumps(
                            {
                                k: v
                                for k, v in case.items()
                                if k not in ("gpu", "metrics", "families")
                            }
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
