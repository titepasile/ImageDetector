"""Fit only the PPO selector on development data. Evaluate greedily on val_id."""

import time
from dataclasses import asdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from doc.patch_selection.holdout.run import freeze
from .cache import (
    HERE,
    OUT,
    ENTRY,
    get_cache,
    detector,
    now,
    load,
    file_digest,
    require,
    write_json,
)
from .policy import (
    STRATEGIES,
    HEURISTICS,
    ActorCritic,
    subset,
    infer,
    rollout,
    ppo_update,
)

EPOCHS = 8
SEED = 2026


def evaluate(model, data, ids, name, policy=None):
    margin, choices = zip(
        *(infer(model, subset(data, chunk), name, policy) for chunk in ids.split(512))
    )
    logits = torch.cat(margin)
    counts = (torch.cat(choices) >= 0).sum(1)
    cost = (STRATEGIES[name].cost or 0.0) if name in STRATEGIES else 0.0
    loss = F.binary_cross_entropy_with_logits(logits, data["y"][ids].float()).item()
    result = dict(
        n=len(ids),
        logloss=loss,
        auroc=float(roc_auc_score(data["y"][ids], logits)),
        patches=counts.float().mean().item(),
        counts=counts.bincount(minlength=9).tolist()[1:],
    )
    result["objective"] = loss + cost * (result["patches"] - 1)
    return result


def training_plan():
    return dict(
        checkpoint=ENTRY,
        policy_seed=SEED,
        strategies={k: asdict(v) for k, v in STRATEGIES.items()},
        epochs=EPOCHS,
        episode_batch=512,
        ppo_epochs=3,
        minibatch=512,
        learning_rate=0.002,
        clip=0.2,
        gamma=1.0,
        entropy_weight=0.002,
        critic_weight=0.5,
        adaptive_initialization="Best development PPO8, fresh stop gate",
        selection="Minimize validation BCE plus cost per extra patch after each epoch",
        primary_policy="adaptive",
        primary_comparator="center_diverse_2",
        primary_suite="both_ood",
        max_patches=8,
        target_calibration_fpr=0.01,
        development_cache=file_digest(OUT / "development.pt"),
        source_sha256={
            k: file_digest(HERE / k) for k in ("policy.py", "cache.py", "train.py")
        },
    )


def load_policy(name, manifest):
    path = OUT / (name + ".pt")
    require(file_digest(path) == manifest["policies"][name]["sha256"], "Policy changed")
    policy = ActorCritic()
    policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return policy.eval()


def train_one(name, model, data, train, val, manifest):
    strategy = STRATEGIES[name]
    torch.manual_seed(SEED)
    policy = ActorCritic()
    if strategy.cost is not None:
        warm = load_policy("ppo8", manifest)
        weights = {
            k: v for k, v in warm.state_dict().items() if not k.startswith("stop.")
        }
        policy.load_state_dict(weights, strict=False)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.002)
    best = float("inf")
    path = OUT / (name + ".pt")
    history = []
    tick = time.monotonic()
    for epoch in range(1, EPOCHS + 1):
        policy.train()
        lengths = []
        diagnostics = []
        rewards = []
        for ids in train[torch.randperm(len(train))].split(512):
            batch = subset(data, ids, train=True)
            _, order, trace = rollout(model, policy, batch, strategy, train=True)
            diagnostics.extend(
                ppo_update(policy, optimizer, trace, strategy.cost is not None)
            )
            lengths.append((order >= 0).sum(1))
            rewards.append(sum(t[-1] for t in trace))
        policy.eval()
        metrics = evaluate(model, data, val, name, policy)
        entropy, critic = np.mean(diagnostics, axis=0).tolist()
        log = dict(
            epoch=epoch,
            validation=metrics,
            policy_entropy=entropy,
            critic_mse=critic,
            training_reward=torch.cat(rewards).mean().item(),
            training_patches=torch.cat(lengths).float().mean().item(),
        )
        history.append(log)
        print(
            f"{name} {epoch}/{EPOCHS} val AUROC {metrics['auroc']:.5f}, BCE {metrics['logloss']:.5f}, patches {metrics['patches']:.2f}, objective {metrics['objective']:.5f} ({time.monotonic()-tick:.1f}s)",
            flush=True,
        )
        if metrics["objective"] < best:
            best = metrics["objective"]
            selected = epoch
            torch.save(policy.state_dict(), path)
        write_json(OUT / (name + "-history.json"), history)
    return dict(
        epoch=selected,
        validation=history[selected - 1]["validation"],
        sha256=file_digest(path),
        history_sha256=file_digest(OUT / (name + "-history.json")),
    )


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    plan = training_plan()
    freeze(OUT / "training-plan.json", plan)
    if (OUT / "policies.json").exists():
        manifest = load(OUT / "policies.json")
        for name in STRATEGIES:
            load_policy(name, manifest)
        print("Reusing verified policies")
        return
    require(not (OUT / "thresholds-frozen.json").exists(), "Already calibrated")
    data = get_cache("development")
    train = torch.tensor([i for i, k in enumerate(data["split"]) if k == "train"])
    val = torch.tensor([i for i, k in enumerate(data["split"]) if k == "val_id"])
    require(len(train) == 17053 and len(val) == 2329, "Invalid development split")
    # Omit examples where all policies are forced to return center immediately.
    train = train[data["valid"][train].sum(1) > 1]
    model = detector()
    manifest = dict(
        start=now(),
        plan_sha256=file_digest(OUT / "training-plan.json"),
        train_decisions=len(train),
        policies={},
        baselines={},
    )
    for name in HEURISTICS:
        manifest["baselines"][name] = evaluate(model, data, val, name)
        print(name, manifest["baselines"][name], flush=True)
    for name in STRATEGIES:
        stamp = OUT / (name + "-selected.json")
        if not stamp.exists():
            write_json(stamp, train_one(name, model, data, train, val, manifest))
        manifest["policies"][name] = load(stamp)
        selected = load_policy(name, manifest)
        require(
            evaluate(model, data, val, name, selected)
            == manifest["policies"][name]["validation"],
            "Validation replay mismatch",
        )
    require(file_digest(ENTRY["path"]) == ENTRY["sha256"], "Changed detector")
    manifest["end"] = now()
    write_json(OUT / "policies.json", manifest)
    print("Policies frozen", manifest["end"], flush=True)


if __name__ == "__main__":
    main()
