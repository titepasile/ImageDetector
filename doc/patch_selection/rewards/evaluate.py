"""Lock calibration for all six trained agents and reference methods, then score."""

import numpy as np
import torch
from src.holdout_evaluation import select_threshold
from ..rl.cache import (
    get_cache,
    detector,
    load,
    write_json,
    file_digest,
    require,
    now,
    patch_pixels,
    cpu_views,
)
from ..rl.evaluate import cohorts, frozen as pilot_policies
from ..rl.benchmark import tensors, live
from ..rl.control import apply
from ..rl.policy import subset, rollout, STOP, STRATEGIES
from .train import OUT, OLD, HERE, CONFIGS, strategy, read_policy

REFERENCES = (
    "center",
    "center_diverse_2",
    "ppo3",
    "confidence",
    "adaptive",
    "pilot_cap3",
)
ALL = (*REFERENCES, *CONFIGS)


def policies():
    plan = load(OUT / "plan.json")
    manifest = load(OUT / "frozen.json")
    require(manifest["plan"] == file_digest(OUT / "plan.json"), "Training plan changed")
    require(
        plan["source"]["train.py"] == file_digest(HERE / "train.py")
        and plan["source"]["policy.py"]
        == file_digest(HERE.parent / "rl" / "policy.py"),
        "Policy source changed",
    )
    info = manifest["policies"]
    return {**pilot_policies(), **{k: read_policy(k, info[k]) for k in CONFIGS}}


def predict(model, batch, name, agents):
    if name in CONFIGS:
        return rollout(model, agents[name], batch, strategy(name))[:2]
    if name == "pilot_cap3":
        # Preserve the pilot's eight-patch observation and force STOP at three.
        def capped(obs, rows, allowed, adaptive):
            ok = allowed & (rows[:, :, 6].sum(1) < 3)[:, None]
            return agents["adaptive"](obs, rows, ok, adaptive)

        z, p, _ = rollout(model, capped, batch, STRATEGIES["adaptive"])
        return z, p[:, :3]
    return apply(model, batch, name, agents)


@torch.inference_mode()
def timed(model, row, name, agents):
    if name in REFERENCES and name != "pilot_cap3":
        return live(model, agents, row, name)
    g, rgb, coords, cheap, common = cpu_views(row)
    reads = []

    def encode(ids, loc):
        reads.extend(loc.tolist())
        patches = (
            torch.from_numpy(patch_pixels(rgb, coords[loc.numpy()]))
            .permute(0, 3, 1, 2)
            .float()
            / 255
        )
        return model.local_projection(model.local_encoder(patches))

    batch = tensors(cheap, common)
    batch.update(g=model.global_projection(model.global_encoder(g[None])), query=encode)
    score, picks = predict(model, batch, name, agents)
    require(reads == [x for x in picks[0].tolist() if x >= 0], "Extra encoder reads")
    return score.sigmoid().item(), reads


@torch.inference_mode()
def score(model, agents, stage):
    d = get_cache(stage)
    cohorts(stage, d)
    ref = load(OLD / (stage + "-results.json"))
    require(ref["sample_id"] == d["sample_id"], "Order changed")
    result = {}
    for name in ALL:
        steps = [
            predict(model, subset(d, ix), name, agents)
            for ix in torch.arange(len(d["y"])).split(512)
        ]
        z = torch.cat([v[0] for v in steps])
        actions = torch.cat([v[1] for v in steps])
        score = z.sigmoid().double().numpy()
        require(np.isfinite(score).all(), "Missing scores")
        if name in REFERENCES and name != "pilot_cap3":
            original = ref["methods"][name]
            require(
                actions.tolist() == original["order"]
                and score.tolist() == original["score"],
                "Prior score mismatch",
            )
        if name == "pilot_cap3":
            require(
                torch.equal(actions, result["adaptive_order"][:, :3]),
                "Changed earlier choices",
            )
        result[name] = score
        result[name + "_order"] = actions
    np.savez_compressed(OUT / (stage + ".npz"), **result)
    return d, result


def main():
    torch.set_num_threads(2)
    agents = policies()
    model = detector()
    gate = OUT / "thresholds.json"
    if not gate.exists():
        require(
            not (OUT / "test.npz").exists(), "New predictions predate threshold lock"
        )
        data, cal = score(model, agents, "calibration")
        frozen = {}
        for k in ALL:
            records = [
                dict(group_id=g, target=int(y), score=p)
                for g, y, p in zip(data["group_id"], data["y"], cal[k], strict=True)
            ]
            frozen[k] = select_threshold(records, target_fpr=0.01)
            require(frozen[k]["calibration_fpr"] == 0.01, "Calibration count")
        write_json(
            gate,
            dict(
                frozen_at=now(),
                policies=file_digest(OUT / "frozen.json"),
                source=file_digest(__file__),
                scores=file_digest(OUT / "calibration.npz"),
                thresholds=frozen,
            ),
        )
    meta = load(gate)
    require(
        meta["policies"] == file_digest(OUT / "frozen.json")
        and meta["source"] == file_digest(__file__)
        and meta["scores"] == file_digest(OUT / "calibration.npz"),
        "Frozen inputs changed",
    )
    start = now()
    score(model, agents, "test")
    write_json(
        OUT / "scored.json",
        dict(
            start=start,
            end=now(),
            thresholds=file_digest(gate),
            predictions=file_digest(OUT / "test.npz"),
        ),
    )
    print("Scored", len(ALL), "methods")


if __name__ == "__main__":
    main()
