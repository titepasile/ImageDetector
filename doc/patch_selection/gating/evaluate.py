"""Freeze independent operating points and keep final fusion identical across methods."""

import numpy as np
import torch
from src.holdout_evaluation import select_threshold
from ..attention.evaluate import heads, key
from ..attention.features import (
    detector,
    read,
    file_digest,
    require,
    write_json,
    load,
    now,
)
from ..residual.evaluate import OUT as BASELINE
from .train import HERE, OUT, SEEDS, RUNS, load_module, plan, features
from .channel import load_channel, ChannelGate
from .modules import forward, pool, dispersion, Query

REFERENCE = {"equal": "equal", "half": "content_50", "content": "content_100"}
DYNAMIC = ("agreement", "spread", "global", "joint")
PAIRS = (
    [(k, "half") for k in DYNAMIC]
    + [(k, "fixed_" + k) for k in DYNAMIC]
    + [
        ("cross_half", "half"),
        ("cross_half", "query_half"),
        ("channel_half", "half"),
        ("channel_half", "local_half"),
        ("query_half", "half"),
        ("local_half", "half"),
        ("cross", "query"),
        ("channel", "local"),
        ("joint", "global"),
    ]
)


def settings(seed):
    base = load(OUT / "frozen.json")["models"][str(seed)]
    channels = load(OUT / "channels.json")["models"][str(seed)]
    result = {
        "equal": dict(fraction=0.0),
        "half": dict(fraction=0.5),
        "content": dict(fraction=1.0),
        "agreement": dict(scale=base["scale"]),
        "fixed_agreement": dict(fraction=base["agreement"]["mean_alpha"]),
    }
    for k, info in base["heads"].items():
        head = load_module(seed, k, info)
        if isinstance(head, Query):
            result[k + "_half"] = dict(head=head, fraction=0.5)
            if k in ("cross", "query"):
                result[k] = dict(head=head)
        else:
            result[k] = dict(head=head)
            if k in DYNAMIC:
                result["fixed_" + k] = dict(fraction=info["validation"]["mean_alpha"])
    for k, info in channels.items():
        head = load_channel(seed, k, info)
        result[k + "_half"] = dict(head=head, fraction=0.5)
        if k in ("channel", "local"):
            result[k] = dict(head=head, fraction=1.0)
    return result


def arguments(spec, x, valid, content):
    if isinstance(spec.get("head"), ChannelGate):
        return spec["head"](x, valid), dict(fraction=spec["fraction"])
    return content, spec


def lock_inputs():
    ch = load(OUT / "channel-plan.json")
    require(
        load(OUT / "plan.json") == plan()
        and file_digest(OUT / "plan.json")
        == ch["base"]
        == load(OUT / "frozen.json")["plan"],
        "Base plan changed",
    )
    require(
        file_digest(HERE / "channel.py") == ch["source"]
        and load(OUT / "channels.json")["plan"]
        == file_digest(OUT / "channel-plan.json"),
        "Channel plan changed",
    )
    return {p: file_digest(OUT / p) for p in ("frozen.json", "channels.json")}


@torch.inference_mode()
def score(stage):
    d = read(stage)
    ref = dict(np.load(BASELINE / (stage + ".npz")))
    scores = {}
    details = {}
    for s in SEEDS:
        model = detector(s)
        g, local, valid, x, base = features(model, d, s)
        details[str(s) + "-spread"] = dispersion(x, valid).numpy()
        for method, spec in settings(s).items():
            content, args = arguments(spec, x, valid, base)
            z, w, alpha = forward(model, g, local, valid, x, content, **args)
            torch.testing.assert_close(w.sum(1), torch.ones(len(w)))
            require(
                bool(
                    (w >= 0).all()
                    and (w[~valid] == 0).all()
                    and torch.isfinite(z).all()
                ),
                "Invalid predictions",
            )
            k = key(s, method)
            scores[k] = z.sigmoid().double().numpy()
            details[k + "-alpha"] = alpha.numpy()
            details[k + "-weights"] = w.numpy()
            one = valid.sum(1).numpy() == 1
            np.testing.assert_array_equal(scores[k][one], ref[key(s, "equal")][one])
            if method in REFERENCE:
                np.testing.assert_array_equal(scores[k], ref[key(s, REFERENCE[method])])
    np.savez_compressed(OUT / (stage + ".npz"), **scores)
    if stage == "test":
        np.savez_compressed(OUT / "weights.npz", **details)
    return d, scores


def main():
    torch.set_num_threads(2)
    locked = lock_inputs()
    path = OUT / "thresholds.json"
    if not path.exists():
        require(not (OUT / "test.npz").exists(), "Existing scores without calibration")
        d, scores = score("calibration")
        thresholds = {}
        for k, p in scores.items():
            records = [
                dict(group_id=g, target=int(y), score=v)
                for g, y, v in zip(d["group_id"], d["y"], p, strict=True)
            ]
            r = select_threshold(records, target_fpr=0.01)
            require(
                r["calibration_fpr"] == 0.01, "Unexpected ties at calibration cutoff"
            )
            thresholds[k] = r["threshold"]
        write_json(
            path,
            dict(
                at=now(),
                thresholds=thresholds,
                models=locked,
                scorer=file_digest(__file__),
                calibration=file_digest(OUT / "calibration.npz"),
            ),
        )
    gate = load(path)
    require(
        gate["models"] == locked
        and gate["scorer"] == file_digest(__file__)
        and gate["calibration"] == file_digest(OUT / "calibration.npz"),
        "Gate changed",
    )
    start = now()
    require(
        max(load(OUT / f)["end"] for f in locked) <= gate["at"] <= start,
        "Invalid order",
    )
    d, scores = score("test")
    require(set(scores) == set(gate["thresholds"]), "Wrong test inventory")
    write_json(
        OUT / "scored.json",
        dict(
            start=start,
            end=now(),
            thresholds=file_digest(path),
            scores=file_digest(OUT / "test.npz"),
            weights=file_digest(OUT / "weights.npz"),
        ),
    )
    print(
        len(scores), "calibrations and test score arrays. All references match exactly."
    )


if __name__ == "__main__":
    main()
