"""Paired comparison of branch dependence at one vs three local patches."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.stats import rankdata

from .run import (
    HERE,
    PLAN_STUDY,
    PRIMARY,
    SEEDS,
    SUITES,
    draws,
    file_digest,
    inputs,
    interval,
    load,
    permutations,
    read,
    require,
    score,
    write_json,
)
from ..multipatch.analyze import bootstrap_auc

METHODS = ("center", "high", "equal", PRIMARY)
SHUFFLES_PER_DRAW = 25


def all_pairs(model, g, local):
    """Cache P(g_i, local_j) once, splitting the first affine layer for speed."""
    first, relu, dropout, last = model.fusion_head.layers
    a, b = first.weight.split(g.shape[1], dim=1)
    glob = g @ a.T + first.bias
    loc = local @ b.T
    p = []
    for chunk in glob.split(16):
        out = last(dropout(relu(chunk[:, None] + loc[None, :])))
        p.append((out[:, :, 1] - out[:, :, 0]).sigmoid())
    table = torch.cat(p).numpy()
    np.testing.assert_allclose(np.diag(table), score(model, g, local), atol=2e-6)
    return table


def auc(rows):
    """Rows consist of 1,000 real then 1,000 generated scores. Average tied ranks."""
    ranks = rankdata(rows, axis=1)
    return (ranks[:, 1000:].sum(1) - 500500) / 1e6


def shuffled(table, ix, perm):
    # Reassign donors *after* resampling. The same permutation of sample slots
    # applies to both branches and to every method and detector.
    other = ix[:, perm]
    own = ix[:, None, :]
    return np.stack(
        [
            auc(p.reshape(-1, 2000)).reshape(len(ix), -1).mean(1)
            for p in (table[own, other], table[other, own])
        ]
    )


def effects(a):
    local = a["intact"] - a["shuffle_local"]
    glob = a["intact"] - a["shuffle_global"]
    require(np.all(glob > 0), "Shuffle ratio has an unstable denominator")
    return dict(
        intact=a["intact"],
        local_shuffle_drop=local,
        global_shuffle_drop=glob,
        shuffle_ratio=local / glob,
        local_share=local / (local + glob),
        local_zero_drop=a["intact"] - a["zero_local"],
        global_zero_drop=a["intact"] - a["zero_global"],
        zero_gap=a["zero_global"] - a["zero_local"],
    )


def estimate(v):
    return dict(estimate=float(v[0]), ci95=interval(v[1:]))


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    ref = load(HERE / "metrics.json")
    require(ref["source_sha256"] == file_digest(HERE / "run.py"), "Runner changed")
    old = ref["suites"]["both_ood"]
    d = read("test")
    co = np.asarray(d["cohort"])
    ids = np.concatenate([np.flatnonzero(co == k) for k in SUITES["both_ood"]])
    np.testing.assert_array_equal(d["y"][ids], np.repeat([0, 1], 1000))
    require(len(set(np.array(d["group_id"])[ids])) == 2000, "Repeated groups")
    require(bool(d["valid"][ids].all()), "Expected three local patches throughout")
    plan = dict(**PLAN_STUDY, shuffles_per_draw=SHUFFLES_PER_DRAW)
    counts, _ = draws(plan)
    indices = np.random.default_rng(plan["bootstrap_seed"]).integers(
        0, 1000, (plan["bootstrap"], 2, 1000)
    )
    indices[:, 1] += 1000
    indices = indices.reshape(-1, 2000)
    perms = permutations(2000, plan["shuffles"], plan["shuffle_seed"]).numpy()
    raw = {m: {} for m in METHODS}
    cases = [case for case in inputs(d) if case[0] in METHODS]
    # Slot 0 is center, slot 1 the highest-entropy remaining patch.
    # Ties go to the center. Verify against the full-grid single-patch study.
    ix = d["meta"][:, :2, 0].argmax(1)
    high = load(HERE.parent / "multipatch/metrics.json")["suites"]["both_ood"]
    for m, seed, model, g, local, t in list(cases):
        if m == "center":
            one = d[seed]["local"][torch.arange(len(ix)), ix]
            cases.append(("high", seed, model, g, one, None))
    for m, seed, model, g, local, _ in cases:
        g, local = g[ids], local[ids]
        z = torch.zeros_like(g)
        original = (
            old[m]["by_seed"][str(seed)]
            if m != "high"
            else {"intact": high["by_seed"]["high"][str(seed)]}
        )
        samples = {}
        for name, (a, b) in {
            "intact": (g, local),
            "zero_local": (g, z),
            "zero_global": (z, local),
        }.items():
            p = score(model, a, b)
            actual = auc(p[None])[0]
            if name in original:
                np.testing.assert_allclose(actual, original[name]["auroc"])
            else:
                original[name] = {"auroc": actual}
            samples[name] = bootstrap_auc(*np.split(p, 2), *counts)
        table = all_pairs(model, g, local)
        prior = shuffled(table, np.arange(2000)[None, :], perms)
        # Rotate through the original 100 shuffles in disjoint batches.
        batches = np.array_split(perms, len(perms) // SHUFFLES_PER_DRAW)

        def run(i):
            return shuffled(table, indices[i : i + 8], batches[(i // 8) % len(batches)])

        with ThreadPoolExecutor(max_workers=4) as pool:
            samples_shuffled = np.concatenate(
                list(pool.map(run, range(0, len(indices), 8))), axis=1
            )
        for j, name in enumerate(("shuffle_local", "shuffle_global")):
            if name in original:
                np.testing.assert_allclose(
                    prior[j, 0], original[name]["auroc"], atol=1e-6
                )
            else:
                original[name] = {"auroc": prior[j, 0]}
            samples[name] = samples_shuffled[j]
        raw[m][seed] = {k: np.r_[original[k]["auroc"], v] for k, v in samples.items()}
        print(m, seed, "verified", flush=True)

    stats = {}
    for m, per_seed in raw.items():
        stats[m] = effects(
            {k: np.mean([per_seed[s][k] for s in SEEDS], axis=0) for k in per_seed[17]}
        )
    for one in ("center", "high"):
        for m in ("equal", PRIMARY):
            stats[one + "_minus_" + m] = {
                k: stats[one][k] - v for k, v in stats[m].items()
            }
    result = {m: {k: estimate(v) for k, v in r.items()} for m, r in stats.items()}
    write_json(
        HERE / "patch_count.json",
        dict(
            plan=plan,
            results=result,
            source_sha256=file_digest(__file__),
            metrics_sha256=file_digest(HERE / "metrics.json"),
        ),
    )


if __name__ == "__main__":
    main()
