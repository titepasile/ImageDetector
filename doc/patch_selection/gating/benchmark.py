"""Verify the original live detector path with only its pooling function replaced."""

import json
import time

import numpy as np
import torch
from ..attention.benchmark import live
from ..attention.features import (
    DATA,
    SEEDS,
    read,
    detector,
    require,
    write_json,
    file_digest,
)
from .evaluate import heads, key, settings, arguments, OUT, pool
from .channel import ChannelGate
from .modules import Query

NAMES = (
    "half",
    "agreement",
    "global",
    "joint",
    "cross_half",
    "query_half",
    "channel_half",
    "local_half",
)


def scorer(spec, content):
    def get_weights(x, valid):
        base = (
            None
            if isinstance(spec.get("head"), (ChannelGate, Query))
            else content(x, valid)
        )
        weights, args = arguments(spec, x, valid, base)
        return pool(x, valid, weights, **args)[0]

    return get_weights


def main():
    torch.set_num_threads(2)
    d = read("test")
    raw = dict(np.load(OUT / "test.npz"))
    w = dict(np.load(OUT / "weights.npz"))
    rows = list(map(json.loads, (DATA / "test.jsonl").read_text().splitlines()))
    rng = np.random.default_rng(412)
    chosen = np.stack(
        [
            rng.choice(np.flatnonzero(np.array(d["cohort"]) == c), 50, replace=False)
            for c in ("real_ood", "generated_ood")
        ],
        1,
    ).ravel()
    models = {s: detector(s) for s in SEEDS}
    fns = {}
    for s in SEEDS:
        content = heads(s)["content"]
        for k, spec in settings(s).items():
            if k in NAMES:
                fns[key(s, k)] = scorer(spec, content)
    log = {m: [] for m in NAMES}
    for j, i in enumerate(chosen):
        row = rows[i]
        require(row["sample_id"] == d["sample_id"][i], "Mismatched input")
        row["path"] = DATA / row["path"]
        for s in rng.permutation(SEEDS):
            for m in rng.permutation(NAMES):
                k = key(s, m)
                start = time.perf_counter()
                score, weights, order = live(row, models[s], fns[k])
                ms = (time.perf_counter() - start) * 1000
                diff = abs(score - raw[k][i])
                delta = float(abs(w[k + "-weights"][i] - weights).max())
                require(
                    torch.equal(order, d["order"][i]) and max(diff, delta) < 1e-4,
                    "Cache replay mismatch",
                )
                if j >= 4:
                    log[m].append((ms, diff, delta))
        if j % 25 == 24:
            print(j + 1, flush=True)
    result = {}
    for m, values in log.items():
        ms, diff, delta = np.array(values).T
        result[m] = dict(
            n=len(ms),
            mean=float(ms.mean()),
            median=float(np.median(ms)),
            p90=float(np.quantile(ms, 0.9)),
            max_score_error=float(diff.max()),
            max_weight_error=float(delta.max()),
        )
    write_json(
        OUT / "latency.json",
        dict(
            methods=result,
            device="cpu",
            threads=2,
            batch=1,
            warmup=4,
            seed=412,
            sample="48 COCO photos and 48 Midjourney images per detector, randomized order",
            scores=file_digest(OUT / "test.npz"),
        ),
    )


if __name__ == "__main__":
    main()
