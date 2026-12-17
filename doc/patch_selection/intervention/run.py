"""Perturb one projected feature vector immediately before frozen fusion."""

from pathlib import Path

import numpy as np
import torch

from src.data.holdout import SUITES, write_json
from ..attention.analyze import bootstrap, summarize
from ..attention.features import SEEDS, file_digest, load, read, require
from ..local_scorer.evaluate import OUT as SCORER, key, locked
from ..local_scorer.predict import blend, load_candidate
from ..multipatch.analyze import draws, interval
from ..rewards.analyze import OUT as REWARDS, check as check_rewards
from ..rl.cache import PLAN, get_cache
from ..rl.policy import fusion

HERE = Path(__file__).resolve().parent
PRIMARY = "local_60"
PPO = ("ppo3", "adaptive", "bce3", "threshold3")
PLAN_STUDY = dict(bootstrap=1000, bootstrap_seed=732, shuffles=100, shuffle_seed=1712)
FIELDS = ("auroc", "partial_auc", "tpr", "fpr")


def permutations(n, count, seed):
    """Shuffle whole vectors across both classes, never pairing an image with itself."""
    rng = np.random.default_rng(seed)
    ids = np.arange(n)
    result = []
    while len(result) < count:
        p = rng.permutation(n)
        if (p != ids).all():
            result.append(p)
    return torch.from_numpy(np.stack(result))


def score(model, g, local):
    return fusion(model, g, local).sigmoid().double().numpy()


def inputs(d):
    """Reproduce saved scores before making any changes to the fusion inputs."""
    selected, gate = locked()
    stamp = load(SCORER / "scored.json")
    require(
        selected == 60
        and file_digest(SCORER / "thresholds.json") == stamp["thresholds"]
        and file_digest(SCORER / "test.npz") == stamp["scores"],
        "Unexpected scorer or predictions",
    )
    center = load(HERE.parent / "multipatch/metrics.json")["suites"]["both_ood"]
    valid = d["valid"]
    require(bool((d["order"][:, 0] == 0).all()), "Missing center")
    with np.load(SCORER / "test.npz") as ref:
        for seed in SEEDS:
            c = load_candidate(seed)
            require(c.fraction == selected / 100, "Unexpected pooling")
            g, x = d[seed]["g"], d[seed]["local"]
            model = c.model
            _, weights = blend(model, g, x, valid, c.head(x, valid), c.fraction)
            vectors = {
                PRIMARY: (x * weights[:, :, None]).sum(1),
                "equal": x.masked_fill(~valid[:, :, None], 0).sum(1)
                / valid.sum(1, keepdim=True),
            }
            for name, local in vectors.items():
                k = key(seed, name)
                baseline = score(model, g, local)
                np.testing.assert_array_equal(baseline, ref[k])
                cutoff = gate["thresholds"][k]
                if name == PRIMARY:
                    np.testing.assert_array_equal(
                        baseline >= cutoff, baseline >= c.threshold
                    )
                    cutoff = c.threshold
                yield name, seed, model, g, local, cutoff
            original = center["by_seed"]["center"][str(seed)]
            yield "center", seed, model, g, x[:, 0], original["threshold"]

    # Keep each PPO trajectory (including its stop decision) exactly as observed.
    gates = check_rewards()
    cache = get_cache("test")
    require(cache["sample_id"] == d["sample_id"], "Policy sample order")
    g = cache["g"]
    torch.testing.assert_close(g, d[17]["g"], rtol=0, atol=0)
    model = load_candidate(17).model
    with np.load(REWARDS / "test.npz") as ref:
        for name in PPO:
            order = torch.from_numpy(ref[name + "_order"])
            total = torch.zeros_like(g)
            for loc in order.T:
                ids = torch.where(loc >= 0)[0]
                total[ids] += cache["local"][ids, loc[ids]]
            local = total / (order >= 0).sum(1, keepdim=True)
            # Match the original 512-image matrix multiplies for exact replay.
            logits = torch.cat(
                [fusion(model, g[i], local[i]) for i in torch.arange(len(g)).split(512)]
            )
            np.testing.assert_array_equal(logits.sigmoid().numpy(), ref[name])
            yield name, 17, model, g, local, gates[name]["threshold"]


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def intervene(model, g, local, y, cutoff, perms, counts):
    z = torch.zeros_like(g)
    fixed = {
        "intact": score(model, g, local),
        "zero_global": score(model, z, local),
        "zero_local": score(model, g, z),
        "mean_global": score(model, g.mean(0).expand_as(g), local),
        "mean_local": score(model, g, local.mean(0).expand_as(local)),
    }
    metrics = {k: summarize(y, p, cutoff) for k, p in fixed.items()}
    samples = {}
    if counts is not None:
        # Keep the intact threshold fixed, even in the paired bootstrap.
        for k, p in fixed.items():
            samples[k] = bootstrap(p, counts, cutoff, np.full(len(counts[0]), cutoff))
    for name in ("shuffle_global", "shuffle_local"):
        rows = []
        for p in perms:
            a, b = (g[p], local) if name == "shuffle_global" else (g, local[p])
            rows.append(summarize(y, score(model, a, b), cutoff))
        metrics[name] = average(rows)
    return metrics, samples


def contrasts(samples, means):
    result = {}
    for name in samples[0]:
        if name == "intact":
            continue
        result[name] = {}
        for k in FIELDS:
            delta = np.mean([s[name][k] - s["intact"][k] for s in samples], axis=0)
            result[name][k] = dict(
                delta=means[name][k] - means["intact"][k], ci95=interval(delta)
            )
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    d = read("test")
    require(len(set(d["group_id"])) == len(d["y"]) == 4000, "Test groups")
    cases = list(inputs(d))
    counts, _ = draws(PLAN_STUDY)
    perms = permutations(2000, PLAN_STUDY["shuffles"], PLAN_STUDY["shuffle_seed"])
    result = dict(
        plan=PLAN_STUDY,
        checkpoints=PLAN["checkpoints"],
        cutoffs={key(s, m): t for m, s, _, _, _, t in cases},
        source_sha256=file_digest(__file__),
        suites={},
    )
    cohort = np.array(d["cohort"])
    for suite in ("both_ood", "id", "generator_ood", "real_ood"):
        ids = np.concatenate([np.flatnonzero(cohort == k) for k in SUITES[suite]])
        y = d["y"][ids].numpy()
        np.testing.assert_array_equal(y, np.repeat([0, 1], 1000))
        methods = {}
        samples = []
        for name, seed, model, g, local, cutoff in cases:
            if suite != "both_ood" and name != PRIMARY:
                continue
            metrics, boot = intervene(
                model,
                g[ids],
                local[ids],
                y,
                cutoff,
                perms,
                counts if name == PRIMARY and suite in ("both_ood", "id") else None,
            )
            if name == "center":
                ref = load(HERE.parent / "multipatch/metrics.json")["suites"][suite]
                old = ref["by_seed"][name][str(seed)]
                for k in ("auroc", "tpr", "fpr"):
                    np.testing.assert_allclose(metrics["intact"][k], old[k], atol=1e-5)
            if boot:
                samples.append(boot)
            methods.setdefault(name, {})[seed] = metrics
            print(
                suite,
                seed,
                name,
                *(round(v["auroc"], 5) for v in metrics.values()),
                flush=True
            )
        result["suites"][suite] = {}
        for name, by_seed in methods.items():
            means = {k: average([r[k] for r in by_seed.values()]) for k in by_seed[17]}
            record = dict(means=means, by_seed=by_seed)
            if name == PRIMARY and samples:
                record["vs_intact"] = contrasts(samples, means)
            result["suites"][suite][name] = record
    write_json(HERE / "metrics.json", result)


if __name__ == "__main__":
    main()
