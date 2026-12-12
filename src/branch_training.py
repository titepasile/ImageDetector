"""Matched CNN branch pretraining / LR ablation, using development data only.

All models have identical initial detector weights per seed. Warmup heads and
decoders are temporary: only encoder weights and buffers transfer to joint
classification. Scratch receives the same total number of training epochs.
"""

from collections import defaultdict
import copy
import hashlib
import json
import time
from pathlib import Path

import mlflow
from omegaconf import OmegaConf
import torch
from torch import nn
from torch.nn import functional as F

from .branch_diagnostics import evaluate_branches, frozen_encoder_probes
from .data.dataset import build_datasets
from .model.masked_reconstruction import (
    ReconstructionDecoder,
    mask_patches,
    reconstruction_losses,
)
from .model.model import build_model
from .runtime import (
    config_signature,
    get_device,
    load_checkpoint,
    log_metrics,
    move_batch,
    restore_rng,
    rng_state,
    save_checkpoint,
    seed_everything,
    tracked_run,
)
from .training import detection_loss, make_loader

RECIPES = ("scratch", "supervised", "masked", "masked_spectral")
ENCODER_PREFIXES = ("global_encoder.", "local_encoder.")


def tensor_digest(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def transfer_encoders(source, target):
    """Leave all downstream projections and classifiers at their fresh initialization."""
    for branch in ("global", "local"):
        getattr(target, f"{branch}_encoder").load_state_dict(
            getattr(source, f"{branch}_encoder").state_dict()
        )


def validate_config(config):
    b = config.branch
    if b.recipe not in RECIPES:
        raise ValueError(f"Unknown branch recipe: {b.recipe}")
    if (
        config.model.name != "dual_resolution"
        or config.spectral.objective != "none"
        or config.model.global_encoder.name != "resnet"
        or config.model.local_encoder.name != "resnet"
        or not config.model.local_encoder.preserve_detail
        or config.model.freeze_global
        or config.model.freeze_local
        or config.pretrained_reference
    ):
        raise ValueError(
            "This comparison requires unfrozen scratch ResNet encoders without a reference"
        )
    if config.views.patches != 1:
        raise ValueError(
            "The controlled comparison uses exactly one native local patch"
        )
    if (
        min(b.warmup_epochs, b.joint_epochs) < 1
        or config.epochs != b.warmup_epochs + b.joint_epochs
    ):
        raise ValueError("epochs must equal positive warmup_epochs + joint_epochs")
    if config.selection.patience != 0:
        raise ValueError("Early stopping must be disabled for matched training budgets")
    if (
        config.selection.metric != "macro_generator_auroc"
        or config.selection.mode != "max"
    ):
        raise ValueError("Selection is fixed to development macro-generator AUROC")
    if config.optimizer.lr <= 0 or config.optimizer.clip_grad <= 0:
        raise ValueError("Learning rate and gradient clipping must be positive")
    if (
        min(
            b.mask_block,
            b.decoder_channels,
            b.diagnostic_batches,
            b.probe_real,
            b.probe_per_family,
        )
        < 1
    ):
        raise ValueError("Mask, decoder, probe and diagnostic sizes must be positive")
    blocks = config.views.local_size // b.mask_block
    if (
        config.views.local_size % b.mask_block
        or not 0 < round(blocks**2 * b.mask_ratio) < blocks**2
    ):
        raise ValueError("Choose a block mask with visible and hidden pixels")
    if not 0 < b.mask_ratio < 1 or b.spectral_weight < 0:
        raise ValueError("Invalid mask ratio or spectral loss weight")
    scale = 2 ** (len(config.model.local_encoder.blocks) - 1)
    if config.views.local_size % scale:
        raise ValueError(
            "Local patch size must be divisible by the encoder spatial stride"
        )
    if config.data.name == "manifest":
        # Reject held-out data before even opening image files.
        for line in Path(config.data.manifest).read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if (
                record["split"] not in (config.data.train_split, config.data.val_split)
                or str(record.get("generator_family", "")).lower() == "midjourney"
                or str(record["source_domain"]).lower().startswith("coco")
            ):
                raise ValueError(
                    "Branch experiments accept development data only, excluding Midjourney/COCO"
                )


def branch_parameters(model, branch):
    return [
        p
        for suffix in ("encoder", "projection", "head")
        for p in getattr(model, f"{branch}_{suffix}").parameters()
    ]


def make_optimizer(model, decoder, config, warmup):
    if not warmup:
        parameters = list(model.parameters())
    else:
        parameters = branch_parameters(model, "global")
        parameters += (
            branch_parameters(model, "local")
            if config.branch.recipe == "supervised"
            else list(model.local_encoder.parameters()) + list(decoder.parameters())
        )
    return torch.optim.AdamW(
        parameters,
        lr=config.optimizer.lr,
        weight_decay=config.optimizer.weight_decay,
    )


def grad_norm(loss, parameters):
    gradients = torch.autograd.grad(
        loss, parameters, retain_graph=True, allow_unused=True
    )
    return float(
        sum(
            (g.detach().square().sum() for g in gradients if g is not None),
            loss.new_zeros(()),
        ).sqrt()
    )


def warmup_losses(model, decoder, batch, config, mask_seed):
    target, weight = batch["target"], batch["loss_weight"].float()
    global_logits = model.global_head(
        model.global_projection(model.global_encoder(batch["global"]))
    )
    global_loss = (
        F.cross_entropy(global_logits, target, reduction="none") * weight
    ).mean()
    valid = batch["local_mask"][:, 0]
    if not valid.any():
        return global_loss, None, {}
    patches = batch["local"][valid, 0]
    if config.branch.recipe == "supervised":
        logits = model.local_head(model.local_projection(model.local_encoder(patches)))
        local = F.cross_entropy(logits, target[valid], reduction="none")
        diagnostics = {}
    else:
        masked, mask = mask_patches(
            patches, config.branch.mask_block, config.branch.mask_ratio, mask_seed
        )
        prediction = decoder(model.local_encoder.forward_spatial(masked))
        spatial, spectral = reconstruction_losses(prediction, patches, mask)
        coefficient = (
            config.branch.spectral_weight
            if config.branch.recipe == "masked_spectral"
            else 0.0
        )
        local = spatial + coefficient * spectral
        diagnostics = {
            "masked_l1": float(spatial.detach().mean()),
            "spectral_l1": float(spectral.detach().mean()),
        }
    # Invalid patches contribute zero, retaining the original per-image denominator.
    return global_loss, (local * weight[valid]).sum() / len(target), diagnostics


def train_epoch(model, decoder, loader, optimizer, config, device, epoch, warmup):
    model.train()
    if decoder is not None:
        decoder.train()
    sums, counts = defaultdict(float), defaultdict(int)
    encoder_params = {
        branch: list(getattr(model, f"{branch}_encoder").parameters())
        for branch in ("global", "local")
    }

    def record(name, value, n=1):
        sums[name] += float(value) * n
        counts[name] += n

    for step, batch in enumerate(loader):
        # Keep dropout at the global warmup head identical across local objectives.
        # Dedicated mask RNG never changes this stream or data/crop RNG.
        torch.manual_seed(config.seed + 1000003 * epoch + 1009 * step)
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        measured = step < config.branch.diagnostic_batches
        before = (
            {
                name: [p.detach().clone() for p in params]
                for name, params in encoder_params.items()
            }
            if measured
            else {}
        )
        if warmup:
            global_loss, local_loss, extra = warmup_losses(
                model, decoder, batch, config, config.seed + 2000003 * epoch + step
            )
            loss = global_loss if local_loss is None else global_loss + local_loss
            for name, value in extra.items():
                record(name, value, len(batch["target"]))
        else:
            output = model(batch)
            loss = detection_loss(output, batch, config.loss)
            if measured:
                weight = batch["loss_weight"].float()
                fusion = (
                    F.cross_entropy(output["logits"], batch["target"], reduction="none")
                    * weight
                ).mean()
                local_aux = (
                    F.cross_entropy(
                        output["local_logits"], batch["target"], reduction="none"
                    )
                    * weight
                    * output["local_valid"].float()
                    * config.loss.local_aux
                ).mean()
                for branch, parameters in encoder_params.items():
                    record(f"{branch}/fusion_grad_norm", grad_norm(fusion, parameters))
                record(
                    "local/aux_grad_norm", grad_norm(local_aux, encoder_params["local"])
                )
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite branch experiment loss")
        loss.backward()
        if measured:
            for branch, parameters in encoder_params.items():
                norm = sum(
                    (
                        p.grad.detach().square().sum()
                        for p in parameters
                        if p.grad is not None
                    ),
                    loss.new_zeros(()),
                ).sqrt()
                record(f"{branch}/total_grad_norm", norm)
        if warmup:
            # Do not let decoder/local-loss magnitude change global gradient clipping.
            nn.utils.clip_grad_norm_(
                branch_parameters(model, "global"), config.optimizer.clip_grad
            )
            local_parameters = branch_parameters(model, "local")
            if decoder is not None:
                local_parameters += list(decoder.parameters())
            nn.utils.clip_grad_norm_(local_parameters, config.optimizer.clip_grad)
        else:
            nn.utils.clip_grad_norm_(model.parameters(), config.optimizer.clip_grad)
        optimizer.step()
        if measured:
            for branch, parameters in encoder_params.items():
                delta = sum(
                    (
                        (p.detach() - old).square().sum()
                        for p, old in zip(parameters, before[branch])
                    ),
                    loss.new_zeros(()),
                ).sqrt()
                original = sum(
                    (old.square().sum() for old in before[branch]), loss.new_zeros(())
                ).sqrt()
                record(f"{branch}/update_norm", delta)
                record(
                    f"{branch}/relative_update_norm", delta / original.clamp_min(1e-30)
                )
        record("loss", loss.detach(), len(batch["target"]))
    return {key: value / counts[key] for key, value in sums.items()}


def experiment_signature(config):
    return {
        **config_signature(config),
        "branch": OmegaConf.to_container(config.branch, resolve=True),
        "epochs": config.epochs,
    }


def run_branch_experiment(config, directory, stop_after_epoch=None):
    """stop_after_epoch is only a checkpoint/resume test hook, never a budget override."""
    validate_config(config)
    seed_everything(config.seed, config.deterministic, config.threads)
    device = get_device(config.device)
    directory = Path(directory)
    datasets, fingerprint = build_datasets(config)
    model = build_model(config, download_weights=False)
    initial = copy.deepcopy(model.state_dict())
    initialization_hash = tensor_digest(initial)
    decoder = None
    if config.branch.recipe in ("masked", "masked_spectral"):
        # Decoder initialization must not consume the detector's initialization RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed + 3000017)
            decoder = ReconstructionDecoder(
                model.local_encoder.feature_dim,
                len(config.model.local_encoder.blocks) - 1,
                config.branch.decoder_channels,
            ).to(device)
    model.to(device)
    state = load_checkpoint(config.resume) if config.resume else None
    start = 0 if state is None else state["epoch"] + 1
    if start >= config.epochs:
        raise ValueError("Resume checkpoint already completed the requested budget")
    warmup = config.branch.recipe != "scratch" and start < config.branch.warmup_epochs
    if start > config.branch.warmup_epochs:
        decoder = None
    optimizer = make_optimizer(model, decoder, config, warmup)
    best_value, best_epoch, early_best = None, None, None
    signature = experiment_signature(config)
    if state is not None:
        if (
            state.get("branch_signature") != signature
            or state["data_fingerprint"] != fingerprint
        ):
            raise ValueError("Resume configuration or dataset differs")
        model.load_state_dict(state["model"])
        if decoder is not None and state.get("decoder") is not None:
            decoder.load_state_dict(state["decoder"])
        # A boundary checkpoint still holds the temporary heads and warmup optimizer.
        at_boundary = (
            config.branch.recipe != "scratch" and start == config.branch.warmup_epochs
        )
        if not at_boundary:
            optimizer.load_state_dict(state["optimizer"])
        best_value, best_epoch, early_best = (
            state["best_value"],
            state["best_epoch"],
            state["early_best"],
        )
        restore_rng(state["rng"])
    with tracked_run(config, directory, "branch-experiment") as run:
        if state is not None and state["source_sha256"] != run["source_sha256"]:
            raise ValueError(
                "Source changed; exact resume requires the original source"
            )
        mlflow.set_tags(
            {
                "data_fingerprint": fingerprint,
                "initialization_sha256": initialization_hash,
                "branch_recipe": config.branch.recipe,
            }
        )
        (directory / "inventory.json").write_text(
            json.dumps(
                {
                    k: v.records
                    for k, v in datasets.items()
                    if k in (config.data.train_split, config.data.val_split)
                },
                indent=2,
            )
        )
        initialization = {
            "detector_sha256": initialization_hash,
            "global_encoder_sha256": tensor_digest(
                {k: v for k, v in initial.items() if k.startswith("global_encoder.")}
            ),
            "local_encoder_sha256": tensor_digest(
                {k: v for k, v in initial.items() if k.startswith("local_encoder.")}
            ),
            "downstream_heads_sha256": tensor_digest(
                {k: v for k, v in initial.items() if not k.startswith(ENCODER_PREFIXES)}
            ),
        }
        (directory / "initialization.json").write_text(
            json.dumps(initialization, indent=2)
        )
        if state is not None:
            parent = Path(config.resume).parent
            for name in (
                "best.pt",
                "best-first-10.pt",
                "warmup-probe.json",
                "transition.json",
                "warmup.pt",
                "best-validation.json",
            ):
                if (parent / name).exists():
                    if name.endswith(".pt"):
                        save_checkpoint(
                            directory / name, load_checkpoint(parent / name)
                        )
                    else:
                        (directory / name).write_bytes((parent / name).read_bytes())
            # A process may have appended a row before failing to replace last.pt.
            # Retain only history committed by the resume checkpoint.
            history = [
                line
                for line in (parent / "metrics.jsonl").read_text().splitlines()
                if json.loads(line)["epoch"] < start
            ]
            (directory / "metrics.jsonl").write_text("\n".join(history) + "\n")
        val_loader = make_loader(datasets[config.data.val_split], config)
        for epoch in range(start, config.epochs):
            if (
                config.branch.recipe != "scratch"
                and epoch == config.branch.warmup_epochs
            ):
                previous = model
                # Restore the exact initial heads; transfer encoder weights and BN buffers only.
                model = build_model(config, download_weights=False).to(device)
                model.load_state_dict(initial)
                transfer_encoders(previous, model)
                transition = {
                    "transferred": ["global_encoder", "local_encoder"],
                    "discarded": [
                        "warmup projections",
                        "warmup classifiers",
                        "reconstruction decoder",
                    ],
                    "heads_sha256": tensor_digest(
                        {
                            k: v
                            for k, v in model.state_dict().items()
                            if not k.startswith(ENCODER_PREFIXES)
                        }
                    ),
                    "global_encoder_sha256": tensor_digest(
                        model.global_encoder.state_dict()
                    ),
                    "local_encoder_sha256": tensor_digest(
                        model.local_encoder.state_dict()
                    ),
                }
                assert (
                    transition["heads_sha256"]
                    == initialization["downstream_heads_sha256"]
                )
                (directory / "transition.json").write_text(
                    json.dumps(transition, indent=2)
                )
                del previous
                decoder = None
                optimizer = make_optimizer(model, None, config, False)
            warmup = (
                config.branch.recipe != "scratch"
                and epoch < config.branch.warmup_epochs
            )
            started = time.perf_counter()
            train_metrics = train_epoch(
                model,
                decoder,
                make_loader(datasets[config.data.train_split], config, epoch, True),
                optimizer,
                config,
                device,
                epoch,
                warmup,
            )
            val_metrics, val_features, val_records = evaluate_branches(
                model, val_loader, device
            )
            metrics = {f"train/{k}": v for k, v in train_metrics.items()}
            metrics.update({f"val/{k}": v for k, v in val_metrics.items()})
            metrics["epoch_seconds"] = time.perf_counter() - started
            metrics["learning_rate"] = optimizer.param_groups[0]["lr"]
            value = val_metrics["fused/macro_generator_auroc"]
            if value is None or not torch.isfinite(torch.tensor(value)):
                raise ValueError("Development selection metric is undefined")
            # Compare all recipes over the same last-ten-epochs selection window.
            eligible = epoch >= config.branch.warmup_epochs
            improved = eligible and (best_value is None or value > best_value)
            if improved:
                best_value, best_epoch = value, epoch
            early_improved = (
                config.branch.recipe == "scratch"
                and epoch < config.branch.joint_epochs
                and (early_best is None or value > early_best)
            )
            if early_improved:
                early_best = value
            row = {
                "epoch": epoch,
                "phase": "warmup" if warmup else "joint",
                "selection_eligible": eligible,
                **metrics,
            }
            with (directory / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            log_metrics(metrics, epoch)
            checkpoint = {
                "schema_version": 1,
                "task": "branch_pretrain" if warmup else "train",
                "epoch": epoch,
                "model": model.state_dict(),
                "decoder": decoder.state_dict() if decoder is not None else None,
                "optimizer": optimizer.state_dict(),
                "rng": rng_state(),
                "best_value": best_value,
                "best_epoch": best_epoch,
                "early_best": early_best,
                "config": OmegaConf.to_container(config, resolve=True),
                "signature": config_signature(config),
                "branch_signature": signature,
                "data_fingerprint": fingerprint,
                "label_map": {0: "real", 1: "generated"},
                **run,
            }
            save_checkpoint(directory / "last.pt", checkpoint)
            if improved:
                save_checkpoint(directory / "best.pt", checkpoint)
                (directory / "best-validation.json").write_text(json.dumps(val_records))
            if early_improved:
                save_checkpoint(directory / "best-first-10.pt", checkpoint)
            if epoch + 1 in (config.branch.warmup_epochs, config.epochs):
                name = "warmup" if epoch + 1 == config.branch.warmup_epochs else "final"
                probe = frozen_encoder_probes(
                    model,
                    datasets[config.data.train_split],
                    config,
                    device,
                    val_features,
                    val_records,
                )
                (directory / f"{name}-probe.json").write_text(
                    json.dumps(probe, indent=2)
                )
                if name == "warmup":
                    save_checkpoint(directory / "warmup.pt", checkpoint)
            print(
                f"Epoch {epoch + 1}/{config.epochs} ({row['phase']}): global={val_metrics['global/auroc']:.4f}, local={val_metrics['local/auroc']:.4f}, fused={value:.4f}",
                flush=True,
            )
            if stop_after_epoch is not None and epoch + 1 >= stop_after_epoch:
                break
        complete = epoch + 1 == config.epochs
        summary = {
            "complete": complete,
            "recipe": config.branch.recipe,
            "seed": config.seed,
            "lr": config.optimizer.lr,
            "epochs_completed": epoch + 1,
            "best_epoch": best_epoch,
            "best_val_macro_auroc": best_value,
            "scratch_first_10_best_val_macro_auroc": early_best,
            "initialization": initialization,
            "data_fingerprint": fingerprint,
            "source_sha256": run["source_sha256"],
            "notes": "Development only; pretraining uses all training images. No holdout/calibration scoring.",
        }
        (directory / "summary.json").write_text(json.dumps(summary, indent=2))
        for name in (
            "summary.json",
            "initialization.json",
            "metrics.jsonl",
            "inventory.json",
            "warmup-probe.json",
            "final-probe.json",
            "transition.json",
        ):
            if (directory / name).exists():
                mlflow.log_artifact(str(directory / name))
        for name in ("best.pt", "last.pt"):
            if (directory / name).exists():
                mlflow.log_artifact(str(directory / name), "training")
    return directory / ("best.pt" if complete else "last.pt")
