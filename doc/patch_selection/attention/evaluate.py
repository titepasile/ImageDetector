"""Calibrate separately for each detector and pooling head before test encoding."""

import argparse
import numpy as np
import torch
from src.holdout_evaluation import select_threshold
from .features import (
    OUT,
    SEEDS,
    read,
    load,
    now,
    write_json,
    require,
    file_digest,
    detector,
)
from .train import METHODS, plan, load_head, batch, predict


def key(seed, name):
    return f"{seed}-{name}"


def heads(seed):
    info = load(OUT / "frozen.json")["heads"][str(seed)]
    return {k: load_head(seed, k, info[k]) if k != "equal" else None for k in METHODS}


@torch.inference_mode()
def run(stage):
    d = read(stage)
    out = {}
    for seed in SEEDS:
        model = detector(seed)
        b = batch(model, d, seed)
        for name, head in heads(seed).items():
            z, w = predict(model, *b, head)
            torch.testing.assert_close(w.sum(1), torch.ones(len(z)))
            require(
                bool(
                    (w >= 0).all()
                    and (w[~d["valid"]] == 0).all()
                    and torch.isfinite(z).all()
                ),
                "Invalid prediction",
            )
            k = key(seed, name)
            out[k] = z.sigmoid().double().numpy()
            out[k + "-weights"] = w.numpy()
            single = d["valid"].sum(1) == 1
            np.testing.assert_array_equal(
                out[k][single], out[key(seed, "equal")][single]
            )
    np.savez_compressed(OUT / (stage + "-scores.npz"), **out)
    return d, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibration", "test"))
    stage = parser.parse_args().stage
    torch.set_num_threads(2)
    frozen = OUT / "frozen.json"
    gate = OUT / "thresholds.json"
    require(
        plan() == load(OUT / "plan.json")
        and load(frozen)["plan"] == file_digest(OUT / "plan.json"),
        "Changed training inputs",
    )
    if stage == "calibration" and not gate.exists():
        require(not (OUT / "test.pt").exists(), "Test predates calibration")
        d, out = run(stage)
        thresholds = {}
        for k, score in out.items():
            if k.endswith("-weights"):
                continue
            records = [
                dict(score=s, group_id=g, target=int(t))
                for s, g, t in zip(score, d["group_id"], d["y"], strict=True)
            ]
            thresholds[k] = select_threshold(records, target_fpr=0.01)
            require(thresholds[k]["calibration_fpr"] == 0.01, "Calibration count")
        write_json(
            gate,
            dict(
                frozen=file_digest(frozen),
                at=now(),
                source=file_digest(__file__),
                calibration=file_digest(OUT / "calibration-scores.npz"),
                thresholds=thresholds,
            ),
        )
    lock = load(gate)
    require(
        lock["frozen"] == file_digest(frozen)
        and lock["calibration"] == file_digest(OUT / "calibration-scores.npz")
        and lock["source"] == file_digest(__file__),
        "Calibration inputs changed",
    )
    if stage == "test":
        require(
            lock["at"] <= load(OUT / "test.json")["start"],
            "Test features predate calibration",
        )
        run(stage)
        write_json(
            OUT / "scored.json",
            dict(
                at=now(),
                thresholds=file_digest(gate),
                scores=file_digest(OUT / "test-scores.npz"),
            ),
        )
    print(stage, len(lock["thresholds"]), "detector and pooling combinations")


if __name__ == "__main__":
    main()
