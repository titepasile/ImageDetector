"""Exploratory stopping, pooling and spatial diagnostics. Read frozen test outputs only."""

from itertools import combinations
import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from src.data.holdout import SUITES
from ..rl.cache import get_cache, detector, DATA, write_json, load
from ..rl.policy import observe, margin, fusion, STOP
from .evaluate import OUT, ALL, CONFIGS, policies
from .analyze import check
from .oracle import metrics, prefix, best_prefix
from .train import COST, utility


def area(xy, used):
    """Union of unit patch squares by inclusion-exclusion, in patch areas."""
    result = np.zeros(len(used))
    for size in range(1, used.shape[1] + 1):
        for group in combinations(range(used.shape[1]), size):
            sel = used[:, group[-1]]
            if not sel.any():
                continue
            span = np.ptp(xy[sel][:, group], axis=1)
            result[sel] += (-1) ** (size - 1) * np.maximum(0, 1 - span).prod(1)
    return result


def geometry(d, order, groups):
    i = np.arange(len(order))[:, None]
    used = order >= 0
    n = used.sum(1)
    picked = order.clip(min=0)
    cheap = d["cheap"].numpy()
    entropy = cheap[i, picked, 0]
    xy = cheap[i, picked, 2:]
    common = d["overlap"].numpy()[i[:, :, None], picked[:, :, None], picked[:, None, :]]
    overlap = np.tril(common, -1).max(2)
    union = area(xy, used)
    assert (union >= 1).all() and (union <= n).all()
    best = (
        np.argmax(np.where(d["valid"].numpy(), cheap[:, :, 0], -np.inf)[:, 1:], 1) + 1
    )
    result = {}
    for k, index in groups.items():
        extra = used & index[:, None]
        extra[:, 0] = False
        active = index & (n > 1)
        stats = dict(
            extra=int(extra.sum()),
            unique_areas=float(union[index].mean()),
            unique_fraction=float((union[index] / n[index]).mean()),
        )
        if active.any():
            stats.update(
                mean_entropy=float(entropy[extra].mean()),
                entropy_quantiles=np.quantile(entropy[extra], [0.1, 0.5, 0.9]).tolist(),
                mean_max_overlap=float(overlap[extra].mean()),
                second_is_top=float((order[active, 1] == best[active]).mean()),
            )
        result[k] = stats
    return result


def regroup(model, d, order):
    """Best mean over any subset of patches actually read, with and without center."""
    y = d["y"]
    s = 2 * y - 1
    m = order.shape[1]
    pools = d["local"][torch.arange(len(order))[:, None], order.clamp_min(0)]
    masks = ((torch.arange(1, 2**m)[:, None] >> torch.arange(m)) & 1).float()
    weights = masks / masks.sum(1, keepdim=True)
    all_scores = []
    for ids in torch.arange(len(order)).split(128):
        pooled = weights @ pools[ids]
        g = d["g"][ids, None, :].expand_as(pooled)
        z = fusion(model, g.reshape(-1, 128), pooled.reshape(-1, 128)).view(
            len(ids), -1
        )
        valid = ((order[ids] < 0).float() @ masks.T) == 0
        all_scores.append((s[ids, None] * z).masked_fill(~valid, -torch.inf))
    best = torch.cat(all_scores)
    return dict(
        any_subset=s * best.max(1).values,
        keep_center=s * best[:, masks[:, 0] == 1].max(1).values,
    )


def auc(y, values):
    return float(roc_auc_score(y, values)) if len(np.unique(y)) == 2 else None


def within(y, score, keys):
    """Fraction of correctly ranked cross-domain pairs within matched strata."""
    bins = {}
    for j, key in enumerate(keys):
        bins.setdefault(key, []).append(j)
    count = 0
    correct = 0.0
    images = 0
    for ids in bins.values():
        labels = y[ids]
        pairs = int(labels.sum()) * int(len(labels) - labels.sum())
        if pairs:
            count += pairs
            images += len(ids)
            correct += pairs * auc(labels, score[ids])
    return dict(pairs=count, images=images, auroc=correct / count if count else None)


def stop_signal(model, d, agents, rows, cohort):
    seen = torch.zeros_like(d["valid"])
    seen[:, 0] = True
    z = fusion(model, d["g"], d["local"][:, 0])
    size = [(r["width"], r["height"]) for r in rows]
    count = d["valid"].sum(1).tolist()
    signal = {"uncertainty": -z.abs().numpy()}
    for name in ["adaptive", *CONFIGS]:
        budget = CONFIGS[name].budget if name in CONFIGS else 8
        x, c, ok = observe(
            model,
            d["g"],
            d["local"][:, 0],
            d["cheap"],
            d["valid"],
            seen,
            d["overlap"][:, 0],
            budget,
            z,
        )
        # Higher score means the policy is more willing to continue.
        lp, _ = agents[name](x, c, ok, True)
        signal[name] = -lp[:, STOP].numpy()
    out = {}
    for label in ("real", "generated"):
        ids = np.flatnonzero(
            (d["valid"].sum(1).numpy() > 1) & np.char.startswith(cohort, label)
        )
        ood = np.char.endswith(cohort[ids], "_ood").astype(int)
        key = [(count[i], int(abs(z[i]) // 0.5)) for i in ids]
        matched = [(*v, *size[i]) for i, v in zip(ids, key)]
        out[label] = {
            k: dict(
                n=len(ids),
                auroc=auc(ood, x[ids]),
                grid_conf=within(ood, x[ids], key),
                size_grid_conf=within(ood, x[ids], matched),
            )
            for k, x in signal.items()
        }
    return out


def usefulness(model, d, order, mask, threshold):
    """Does disagreement predict that another observed patch can fix an error?"""
    z = prefix(model, d, order)
    y = d["y"].numpy()
    local = margin(model.local_head, d["local"].flatten(0, 1)).view(len(y), -1)
    read = local.gather(1, order.clamp_min(0))
    glob = margin(model.global_head, d["g"])
    right = (z.sigmoid().double().numpy() >= threshold) == y[:, None]
    out = []
    for i in range(order.shape[1] - 1):
        use = mask & (order.numpy()[:, i + 1] >= 0)
        if not use.any():
            break
        disagreement = (glob - read[:, : i + 1].mean(1)).abs().numpy()
        variation = read[:, : i + 1].var(1, unbiased=False).numpy()
        before = right[:, i]
        after = right[:, i + 1]
        later = right[:, i + 1 :].any(1)

        def describe(sel):
            return dict(
                n=int(sel.sum()),
                future_fixes=int((later & sel).sum()),
                disagreement_auc=auc(later[sel], disagreement[sel]),
                variance_auc=auc(later[sel], variation[sel]) if i else None,
            )

        out.append(
            dict(
                n=int(use.sum()),
                fixed=int((use & ~before & after).sum()),
                broken=int((use & before & ~after).sum()),
                wrong_now=describe(use & ~before),
                correct_at_stop=int((right[:, -1] & use).sum()),
            )
        )
    return out


def rank_headroom(model):
    d = get_cache("development")
    train = torch.tensor([s == "train" for s in d["split"]])
    y = d["y"]
    z = fusion(model, d["g"], d["local"][:, 0])
    ref = {i: z[train & (y == i)].sort().values for i in (0, 1)}
    choice = train & (d["valid"].sum(1) > 1)
    gain = 1 - utility("rank", z[choice], y[choice], ref)
    return dict(
        n=len(gain), cannot_repay=int((gain < COST).sum()), median=float(gain.median())
    )


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    gate = check()
    d = get_cache("test")
    model = detector()
    cohort = np.array(d["cohort"])
    raw = np.load(OUT / "test.npz")
    rows = list(map(json.loads, (DATA / "test.jsonl").read_text().splitlines()))
    assert [r["sample_id"] for r in rows] == d["sample_id"]
    groups = {c: cohort == c for c in np.unique(cohort)}
    groups.update({k: np.isin(cohort, v) for k, v in SUITES.items()})
    out = dict(
        rank_headroom=rank_headroom(model),
        geometry={},
        pool={},
        utility={},
        stop_signal=stop_signal(model, d, policies(), rows, cohort),
    )
    common = gate["adaptive"]["threshold"]
    y = d["y"]
    for k in ALL:
        order = raw[k + "_order"]
        out["geometry"][k] = geometry(d, order, groups)
        p = torch.from_numpy(order)
        if k in (
            "adaptive",
            "ppo3",
            "center_diverse_2",
            "pilot_cap3",
            "bce3",
            "threshold3",
            "bce8",
            "rising8",
        ):
            z = prefix(model, d, p)
            vals = dict(
                original=z[:, -1],
                best_stop=best_prefix(z, y)[:, -1],
                **regroup(model, d, p)
            )
            assert (
                (vals["keep_center"] - vals["best_stop"]) * (2 * y - 1) >= -2e-5
            ).all()
            out["pool"][k] = {
                s: {
                    name: metrics(
                        y.numpy()[groups[s]],
                        v.sigmoid().double().numpy()[groups[s]],
                        common,
                    )
                    for name, v in vals.items()
                }
                for s in SUITES
            }
        out["utility"][k] = {
            s: usefulness(model, d, p, groups[s], gate[k]["threshold"])
            for s in ("id", "both_ood", "generated_ood")
        }
    # Same 8-patch path irrespective of early stopping, as an additional control.
    prior = load(OUT.parent / "patch-rl-seed17" / "test-results.json")
    assert prior["sample_id"] == d["sample_id"]
    p = torch.tensor(prior["methods"]["ppo8"]["order"])
    z = prefix(model, d, p)
    vals = dict(
        original=z[:, -1], best_stop=best_prefix(z, y)[:, -1], **regroup(model, d, p)
    )
    out["pool"]["ppo8"] = {
        s: {
            name: metrics(
                y.numpy()[groups[s]], v.sigmoid().double().numpy()[groups[s]], common
            )
            for name, v in vals.items()
        }
        for s in SUITES
    }
    write_json(OUT / "diagnostics.json", out)
    for k, v in out["pool"].items():
        print(
            k,
            [
                (name, round(m["auroc"], 5), m["tpr"])
                for name, m in v["both_ood"].items()
            ],
        )
    for g, v in out["stop_signal"].items():
        print(g, v["adaptive"])


if __name__ == "__main__":
    main()
