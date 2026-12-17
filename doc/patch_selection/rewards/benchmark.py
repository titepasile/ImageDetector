"""Randomized live CPU replay on the same balanced sample as the original pilot."""

import json
import time
import numpy as np
import torch
from ..rl.cache import DATA, get_cache, detector, write_json, require, file_digest
from .evaluate import OUT, ALL, policies, timed


def main():
    torch.set_num_threads(2)
    agents = policies()
    model = detector()
    data = get_cache("test")
    raw = np.load(OUT / "test.npz")
    records = [
        json.loads(line) for line in (DATA / "test.jsonl").read_text().splitlines()
    ]
    rng = np.random.default_rng(412)
    chosen = np.stack(
        [
            rng.choice(np.flatnonzero(np.array(data["cohort"]) == c), 50, replace=False)
            for c in ("real_ood", "generated_ood")
        ],
        1,
    ).ravel()
    log = {k: [] for k in ALL}
    for j, i in enumerate(chosen):
        row = records[i]
        require(row["sample_id"] == data["sample_id"][i], "Unexpected record")
        row["path"] = DATA / row["path"]
        for k in rng.permutation(ALL):
            start = time.perf_counter()
            score, actions = timed(model, row, k, agents)
            ms = (time.perf_counter() - start) * 1000
            err = abs(score - raw[k][i])
            expected = raw[k + "_order"][i]
            require(
                err < 1e-4 and actions == expected[expected >= 0].tolist(),
                "Cached/live mismatch",
            )
            if j >= 4:
                log[k].append((ms, len(actions), err))
        if (j + 1) % 25 == 0:
            print(j + 1, flush=True)
    metrics = {}
    for k, samples in log.items():
        ms, n, err = np.array(samples).T
        metrics[k] = dict(
            n=len(ms),
            mean_ms=float(ms.mean()),
            median_ms=float(np.median(ms)),
            p90_ms=float(np.quantile(ms, 0.9)),
            mean_patches=float(n.mean()),
            max_error=float(err.max()),
        )
        print(k, round(ms.mean(), 2), round(np.quantile(ms, 0.9), 2))
    write_json(
        OUT / "latency.json",
        dict(
            methods=metrics,
            threads=2,
            batch=1,
            warmups=4,
            seed=412,
            sample="48 COCO + 48 Midjourney, random method order",
            predictions=file_digest(OUT / "test.npz"),
        ),
    )


if __name__ == "__main__":
    main()
