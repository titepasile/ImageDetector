"""Compare reward functions while sharing the pilot's observations and PPO implementation."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score

from ..holdout.run import freeze
from ..rl.cache import (
    OUT as OLD,
    get_cache,
    detector,
    file_digest,
    write_json,
    now,
    load,
    require,
    ENTRY,
)
from ..rl.policy import ActorCritic, Strategy, STOP, fusion, subset, rollout, ppo_update
from ..rl.train import SEED, EPOCHS, load_policy

HERE = Path(__file__).resolve().parent
OUT = OLD.parent / "patch-rewards-seed17"
COST = 0.005
TEMP = 0.5
ALPHA = 2.0


@dataclass(frozen=True)
class Config:
    mode: str
    budget: int
    beta: float = 0.0


CONFIGS = {
    "bce3": Config("bce", 3),
    "bce8": Config("bce", 8),
    "threshold3": Config("threshold", 3),
    "threshold8": Config("threshold", 8),
    "rising8": Config("threshold", 8, 0.5),
    "rank8": Config("rank", 8),
}


def midrank(ref, z):
    left = torch.searchsorted(ref, z)
    right = torch.searchsorted(ref, z, right=True)
    return (left + right) / (2 * len(ref))


def utility(mode, z, y, reference):
    if mode == "threshold":
        soft = torch.sigmoid((z - reference["tau"]) / TEMP)
        return torch.where(y.bool(), soft, -ALPHA * soft)
    if mode == "rank":
        return torch.where(
            y.bool(), midrank(reference[0], z), 1 - midrank(reference[1], z)
        )
    raise ValueError(mode)


def cost(cfg, step):
    return COST * (1 + cfg.beta * (step - 1))


@torch.no_grad()
def reward_trace(model, batch, trace, cfg, reference):
    """Rescore only actions already taken. No change to observations or PPO sampling."""
    if cfg.mode == "bce":
        return trace
    g = batch["g"]
    total = batch["local"][:, 0].clone()
    count = torch.ones(len(g), dtype=torch.long)

    def score():
        z = fusion(model, g, total / count[:, None])
        return utility(cfg.mode, z, batch["y"], reference)

    previous = score()
    out = []
    for step, t in enumerate(trace, 1):
        actions = t[3]
        took = t[-2] & (actions != STOP)
        ids = torch.where(took)[0]
        total[ids] += batch["local"][ids, actions[ids]]
        count[ids] += 1
        updated = score()
        out.append((*t[:-1], (updated - previous - cost(cfg, step)) * took))
        previous = updated
    return out


def strategy(name):
    return Strategy(CONFIGS[name].budget, COST)


def validate(model, policy, name, d, val):
    result = [
        rollout(model, policy, subset(d, ids), strategy(name)) for ids in val.split(512)
    ]
    z = torch.cat([r[0] for r in result])
    counts = (torch.cat([r[1] for r in result]) >= 0).sum(1)
    n = float(counts.double().mean())
    partial = float(roc_auc_score(d["y"][val], z, max_fpr=0.05))
    return dict(
        auroc=float(roc_auc_score(d["y"][val], z)),
        partial_auc=partial,
        patches=n,
        score=partial - COST * (n - 1),
    )


def train_one(model, d, train, val, ref, name, pilot):
    cfg = CONFIGS[name]
    torch.manual_seed(SEED)
    policy = ActorCritic()
    warm = load_policy("ppo8", pilot)
    policy.load_state_dict(
        {k: v for k, v in warm.state_dict().items() if not k.startswith("stop.")},
        strict=False,
    )
    opt = torch.optim.Adam(policy.parameters(), lr=0.002)
    history = []
    best = -float("inf")
    path = OUT / (name + ".pt")
    for epoch in range(1, EPOCHS + 1):
        policy.train()
        rewards = []
        for ids in train[torch.randperm(len(train))].split(512):
            batch = subset(d, ids, train=True)
            _, order, trace = rollout(model, policy, batch, strategy(name), train=True)
            trace = reward_trace(model, batch, trace, cfg, ref)
            rewards.append(sum(t[-1] for t in trace))
            ppo_update(policy, opt, trace, True)
        policy.eval()
        v = validate(model, policy, name, d, val)
        history.append(
            dict(
                epoch=epoch, validation=v, mean_return=float(torch.cat(rewards).mean())
            )
        )
        if v["score"] > best:
            best = v["score"]
            selected = epoch
            torch.save(policy.state_dict(), path)
        print(
            name, epoch, round(v["partial_auc"], 6), round(v["patches"], 3), flush=True
        )
    return dict(
        history=history,
        epoch=selected,
        sha256=file_digest(path),
        validation=history[selected - 1]["validation"],
    )


def read_policy(name, info):
    path = OUT / (name + ".pt")
    require(file_digest(path) == info["sha256"], "Selector weights changed")
    policy = ActorCritic()
    policy.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return policy.eval()


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    d = get_cache("development")
    model = detector()
    train = torch.tensor([i for i, s in enumerate(d["split"]) if s == "train"])
    val = torch.tensor([i for i, s in enumerate(d["split"]) if s == "val_id"])
    require((len(train), len(val)) == (17053, 2329), "Unexpected data split")
    centers = fusion(model, d["g"][train], d["local"][train, 0])
    ref = {k: centers[d["y"][train] == k].sort().values for k in (0, 1)}
    ref["tau"] = float(torch.quantile(ref[0], 0.99))
    train = train[d["valid"][train].sum(1) > 1]
    pilot = load(OLD / "policies.json")
    plan = dict(
        policies={k: asdict(v) for k, v in CONFIGS.items()},
        seed=SEED,
        epochs=EPOCHS,
        cost=COST,
        alpha=ALPHA,
        temperature=TEMP,
        tau=ref["tau"],
        reference="Training center margins by class, midrank ties",
        n_train=len(train),
        n_val=len(val),
        detector=ENTRY,
        initialization=pilot["policies"]["ppo8"]["sha256"],
        source={
            p.name: file_digest(p)
            for p in [Path(__file__), HERE.parent / "rl" / "policy.py"]
        },
        cache=file_digest(OLD / "development.pt"),
        selection="Maximize standardized validation partial AUROC through 5% FPR minus 0.005 per extra patch. Earliest tie wins.",
        primary="threshold3 vs bce3, standardized partial AUROC through 5% FPR, both_ood",
        calibration="1% separately per policy",
        bootstrap=1000,
        bootstrap_seed=731,
    )
    freeze(OUT / "plan.json", plan)
    stamp = OUT / "frozen.json"
    if stamp.exists():
        for name, info in load(stamp)["policies"].items():
            read_policy(name, info)
        return
    selected = {}
    for name in CONFIGS:
        file = OUT / (name + ".json")
        if not file.exists():
            write_json(file, train_one(model, d, train, val, ref, name, pilot))
        info = load(file)
        replay = validate(model, read_policy(name, info), name, d, val)
        require(info["validation"] == replay, "Validation mismatch")
        selected[name] = info
    require(file_digest(ENTRY["path"]) == ENTRY["sha256"], "Detector changed")
    write_json(
        stamp,
        dict(plan=file_digest(OUT / "plan.json"), policies=selected, frozen_at=now()),
    )


if __name__ == "__main__":
    main()
