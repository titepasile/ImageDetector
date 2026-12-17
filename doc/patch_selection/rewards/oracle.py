"""Label-aware diagnostics on the original evaluation only. Never imported by fitting."""

import ctypes
from math import comb
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from ..rl.cache import (
    OUT as OLD,
    detector,
    get_cache,
    load,
    require,
    write_json,
    file_digest,
)
from ..rl.policy import fusion
from src.data.holdout import SUITES

HERE = Path(__file__).resolve().parent
OUT = OLD.parent / "patch-rewards-seed17"


def metrics(y, z, threshold):
    return dict(
        auroc=float(roc_auc_score(y, z)),
        partial_auc=float(roc_auc_score(y, z, max_fpr=0.05)),
        tpr=float((z[y == 1] >= threshold).mean()),
        fpr=float((z[y == 0] >= threshold).mean()),
    )


def exact(model, d):
    """Find the best signed margin at each feasible size, then rescore in PyTorch."""
    first, relu, dropout, last = model.fusion_head.layers
    assert isinstance(relu, torch.nn.ReLU) and not dropout.training
    n = len(d["g"])
    valid = d["valid"].sum(1).int().numpy()
    assert np.array_equal(d["valid"].numpy(), np.arange(25)[None, :] < valid[:, None])
    sign = (2 * d["y"] - 1).int().numpy()
    assert np.all(np.abs(sign) == 1) and (valid >= 1).all()
    cat = torch.cat([d["g"][:, None].expand(-1, 25, -1), d["local"]], 2)
    f = (
        torch.nn.functional.linear(
            cat.double(), first.weight.double(), first.bias.double()
        )
        .contiguous()
        .numpy()
    )
    w = (last.weight[1].double() - last.weight[0].double()).contiguous().numpy()
    assert f.shape == (n, 25, 128) and w.shape == (128,)
    result = np.zeros((n, 8), dtype=np.int32)
    with TemporaryDirectory() as tmp:
        lib = Path(tmp) / "enumerate.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-march=native",
                "-fopenmp",
                "-shared",
                "-fPIC",
                str(HERE / "enumerate.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(lib)).enumerate_sets
        ptr = np.ctypeslib.ndpointer
        fp = ptr(dtype=np.float64, flags="C_CONTIGUOUS")
        ip = ptr(dtype=np.int32, flags="C_CONTIGUOUS")
        fn.argtypes = [ctypes.c_int, fp, fp, ip, ip, ip]
        fn.restype = None
        fn(n, f, w, valid, sign, result)
    bits = (torch.from_numpy(result)[:, :, None] >> torch.arange(25)) & 1
    size = bits.sum(2)
    assert not (bits.bool() & ~d["valid"][:, None, :]).any()
    assert (
        size
        == torch.where(
            torch.arange(1, 9)[None, :] <= torch.tensor(valid)[:, None],
            torch.arange(1, 9),
            0,
        )
    ).all()
    assert (bits[:, :, 0] == (size > 0)).all()
    pooled = bits.float().bmm(d["local"]) / size.clamp_min(1)[:, :, None]
    z = torch.stack([fusion(model, d["g"], v) for v in pooled.unbind(1)], dim=1)
    idx = (
        torch.minimum(torch.arange(1, 9)[None, :], torch.tensor(valid)[:, None]).long()
        - 1
    )
    return z.gather(1, idx), result


def prefix(model, d, picks):
    loc = d["local"][torch.arange(len(picks))[:, None], picks.clamp_min(0)]
    pooled = (loc * (picks >= 0)[:, :, None]).cumsum(1) / (picks >= 0).cumsum(1)[
        :, :, None
    ]
    return torch.stack([fusion(model, d["g"], v) for v in pooled.unbind(1)], dim=1)


def best_prefix(z, y):
    sign = 2 * y[:, None] - 1
    return (sign * z).cummax(1).values * sign


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    model = detector()
    d = get_cache("test")
    raw = load(OLD / "test-results.json")
    require(
        d["sample_id"] == raw["sample_id"] and d["y"].tolist() == raw["y"],
        "sample order",
    )
    threshold = load(OLD / "thresholds-frozen.json")["thresholds"]["adaptive"][
        "threshold"
    ]
    y = d["y"]
    sizes = d["valid"].sum(1)
    count = sum(sum(comb(int(k) - 1, i) for i in range(8)) for k in sizes)
    print("Enumerating", count, "center-anchored sets", flush=True)
    z, bits = exact(model, d)
    cohort = np.array(d["cohort"])
    out = dict(
        combinations=count,
        threshold=threshold,
        search_sha256=file_digest(HERE / "enumerate.cpp"),
        suites={},
        steps={},
    )
    scores = {"exact_size": z, "best_set": best_prefix(z, y)}
    for name in ("ppo8", "adaptive"):
        r = raw["methods"][name]
        picks = torch.tensor(r["order"])
        pred = prefix(model, d, picks)
        torch.testing.assert_close(
            pred[:, -1].sigmoid(), torch.tensor(r["score"]), atol=2e-6, rtol=1e-5
        )
        scores[name] = pred
        scores[name + "_best_stop"] = best_prefix(pred, y)
        # Select one already observed local vector or retain the original prefix mean.
        single = torch.stack(
            [
                fusion(
                    model,
                    d["g"],
                    d["local"][torch.arange(len(picks)), loc.clamp_min(0)],
                )
                for loc in picks.T
            ],
            1,
        )
        sign = 2 * y[:, None] - 1
        scores[name + "_best_read"] = sign * torch.maximum(
            sign * best_prefix(single, y), sign * best_prefix(pred, y)
        )
        assert (
            ((z - pred) * sign >= -2e-5).all()
            if name == "ppo8"
            else ((scores["best_set"] - pred) * sign >= -2e-5).all()
        )
    torch.testing.assert_close(z[:, 0], pred[:, 0])
    for suite, pair in SUITES.items():
        m = np.isin(cohort, pair)
        out["suites"][suite] = {
            k: [
                metrics(y.numpy()[m], v.sigmoid().double().numpy()[m], threshold)
                for v in seq.T
            ]
            for k, seq in scores.items()
        }
    for suite in ("id", "both_ood"):
        for k, t in out["suites"][suite].items():
            print(
                suite,
                k,
                [
                    (round(t[i]["auroc"], 5), t[i]["tpr"], t[i]["fpr"])
                    for i in (0, 1, 2, 7)
                ],
                flush=True,
            )
    # All possible one-step deviations from observed adaptive decisions.
    seen = torch.zeros_like(d["valid"])
    total = torch.zeros_like(d["g"])
    ids = torch.arange(len(y))
    n = (picks >= 0).sum(1)
    correct = (pred.sigmoid().double() >= threshold) == y.bool()[:, None]
    for i in range(7):
        take = picks[:, i] >= 0
        seen[ids[take], picks[take, i]] = True
        total[take] += d["local"][ids[take], picks[take, i]]
        allowed = d["valid"] & ~seen
        candidates = torch.stack(
            [
                fusion(model, d["g"], (total + v) / (i + 2))
                for v in d["local"].unbind(1)
            ],
            1,
        )
        good = (candidates.sigmoid().double() >= threshold) == y.bool()[:, None]
        correct_prob = (good & allowed).sum(1).double() / allowed.sum(1).clamp_min(1)
        for group in (*np.unique(cohort), "mj_at_cap"):
            groupmask = (
                (torch.tensor(cohort == "generated_ood") & (n == 8))
                if group == "mj_at_cap"
                else torch.tensor(cohort == group)
            )
            step = {}
            for action, mask in [("continued", n > i + 1), ("stopped", n == i + 1)]:
                sample = groupmask & mask & allowed.any(1)
                wrong = sample & ~correct[:, i]
                right = sample & correct[:, i]
                step[action] = dict(
                    n=int(sample.sum()),
                    wrong=int(wrong.sum()),
                    possible=int((wrong & (correct_prob > 0)).sum()),
                    random_fixes=float(correct_prob[wrong].sum()),
                    random_breaks=float((1 - correct_prob[right]).sum()),
                    fixed=int((wrong & correct[:, i + 1]).sum()),
                    broken=int((right & ~correct[:, i + 1]).sum()),
                )
            out["steps"].setdefault(group, []).append(step)
    print("Fourth decision", out["steps"]["mj_at_cap"][2], flush=True)
    np.savez_compressed(
        OUT / "oracle-local.npz", bits=bits, **{k: v.numpy() for k, v in scores.items()}
    )
    write_json(OUT / "oracle.json", out)


if __name__ == "__main__":
    main()
