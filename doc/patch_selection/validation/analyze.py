"""Run after run.py. Report per-checkpoint metrics and paired bootstrap intervals."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parent
DRAWS = 4000
RNG_SEED = 703


def auc_bootstrap(negative, positive, wneg, wpos):
    # Each row of weights is one resample. Give tied pairs half credit.
    order = np.argsort(negative)
    sorted_neg = negative[order]
    low = np.searchsorted(sorted_neg, positive, side="left")
    high = np.searchsorted(sorted_neg, positive, side="right")
    cumulative = np.empty((len(wneg), len(negative) + 1), dtype=np.int32)
    cumulative[:, 0] = 0
    np.cumsum(wneg[:, order], axis=1, out=cumulative[:, 1:])
    twice_wins = cumulative[:, low] + cumulative[:, high]
    return np.einsum("ij,ij->i", twice_wins, wpos, dtype=np.int64) / (
        2 * len(negative) * len(positive)
    )


def analyze():
    manifest = json.loads((OUT / "manifest.json").read_text())
    seeds = list(manifest["checkpoints"])
    policies = manifest["policies"]
    rows = list(map(json.loads, (OUT / "predictions.jsonl").read_text().splitlines()))
    assert len(rows) == manifest["n"] == len(set(r["group_id"] for r in rows))
    assert len(rows) == len(set(r["sample_id"] for r in rows))
    classes = np.array([r["generator_family"] or "real" for r in rows])
    assert np.array_equal(classes != "real", [r["label"] for r in rows])
    families = sorted(set(classes) - {"real"})
    counts = Counter(classes.tolist())
    metrics = {
        "samples": counts,
        "candidates": Counter(r["candidates"] for r in rows),
        "draws": DRAWS,
        "bootstrap_seed": RNG_SEED,
        "policy": {},
        "archived_center_max_abs_difference": {},
    }
    scores = np.asarray(
        [[[r["scores"][s][p] for r in rows] for s in seeds] for p in policies]
    )
    assert np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 1).all()
    metrics["max_global_difference"] = float(np.ptp(scores[:, :, :, 0], axis=0).max())
    assert metrics["max_global_difference"] < 1e-5
    thresholds = {}
    frozen = json.loads(
        Path("doc/branch_holdout_results/thresholds-frozen.json").read_text()
    )
    for si, (s, record) in enumerate(manifest["checkpoints"].items()):
        key = f"seed-{s}/lr-0.0003/scratch"
        path = Path("outputs/branch-pretraining-lr-holdout") / key / "threshold.json"
        assert sha256(path.read_bytes()).hexdigest() == frozen["threshold_sha256"][key]
        op = json.loads(path.read_text())
        assert op["checkpoint_sha256"] == record["sha256"]
        assert op["positive_rule"] == "score >= threshold"
        thresholds[s] = op["threshold"]
        saved = json.loads(
            Path(record["path"]).with_name("best-validation.json").read_text()
        )
        diff = {}
        for hi, head in enumerate(manifest["heads"]):
            archived = {r["sample_id"]: r for r in saved[head]}
            assert len(archived) == len(rows)
            assert all(archived[r["sample_id"]]["target"] == r["label"] for r in rows)
            previous = np.array([archived[r["sample_id"]]["score"] for r in rows])
            diff[head] = float(np.max(np.abs(scores[0, si, :, hi] - previous)))
            assert diff[head] < 0.0001
        metrics["archived_center_max_abs_difference"][s] = diff
    # All group IDs are unique, so resampling images also resamples groups.
    # Keep the same real group resample across all family comparisons and
    # reuse all resamples across crops, heads and the three model seeds.
    rng = np.random.default_rng(RNG_SEED)
    weights = {}
    for family in ["real", *families]:
        n = counts[family]
        weights[family] = np.vstack(
            (np.ones(n, dtype=np.int32), rng.multinomial(n, np.full(n, 1 / n), DRAWS))
        ).astype(np.int32)
    metrics["frozen_thresholds"] = thresholds
    decisions = (
        scores[:, :, :, 2] >= np.asarray(list(thresholds.values()))[None, :, None]
    )
    bootstrap = {}
    for pi, policy in enumerate(policies):
        result = {
            "n_different_from_center": sum(
                r["choices"][policy]["xy"] != r["choices"]["center"]["xy"] for r in rows
            )
        }
        for key in ("entropy", "texture"):
            result["mean_" + key] = float(
                np.mean([r["choices"][policy][key] for r in rows])
            )
        for hi, head in enumerate(manifest["heads"][1:], 1):
            all_auc = []
            for s, vals in zip(seeds, scores[pi, :, :, hi]):
                by_family = []
                for f in families:
                    a = auc_bootstrap(
                        vals[classes == "real"],
                        vals[classes == f],
                        weights["real"],
                        weights[f],
                    )
                    subset = (classes == "real") | (classes == f)
                    ref = roc_auc_score(classes[subset] == f, vals[subset])
                    assert abs(ref - a[0]) < 1e-12
                    by_family.append(a)
                all_auc.append(by_family)
            a = np.array(all_auc)
            macro = a.mean(axis=(0, 1))
            bootstrap[policy, head] = macro
            delta = macro - bootstrap["center", head]
            result[head] = {
                "macro_auroc": float(macro[0]),
                "delta_vs_center": float(delta[0]),
                "paired_95ci_delta": np.quantile(delta[1:], [0.025, 0.975]).tolist(),
                "per_seed": dict(zip(seeds, a[:, :, 0].mean(axis=1).tolist())),
                "per_generator": dict(zip(families, a[:, :, 0].mean(axis=0).tolist())),
            }
        for field, group in (("fpr", ["real"]), ("tpr", families)):
            rates = []
            for family in group:
                mean_prediction = decisions[pi][:, classes == family].mean(axis=0)
                rates.append(np.einsum("ij,j->i", weights[family], mean_prediction))
            rate = sum(rates) / sum(counts[f] for f in group)
            bootstrap[policy, field] = rate
            delta = rate - bootstrap["center", field]
            result["fused"][field] = {
                "mean": float(rate[0]),
                "delta_vs_center": float(delta[0]),
                "paired_95ci_delta": np.quantile(delta[1:], [0.025, 0.975]).tolist(),
            }
        metrics["policy"][policy] = result
        print(policy, result["local"]["macro_auroc"], result["fused"], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    analyze()
