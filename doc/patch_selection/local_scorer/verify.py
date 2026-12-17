"""Replay a stratified sample and images nearest each decision boundary on CPU."""

import json
import time

import numpy as np
import torch

from ..attention.features import DATA, PLAN
from .evaluate import (
    OUT,
    SEEDS,
    file_digest,
    key,
    load,
    locked,
    name,
    read,
    require,
    write_json,
)
from .predict import load_candidate, predict


def replay(candidate, d, row, i, expected, study_threshold):
    require(row["sample_id"] == d["sample_id"][i], "Manifest order")
    start = time.perf_counter()
    out = predict(candidate, DATA / row["path"])
    ms = (time.perf_counter() - start) * 1000
    picks = [p["grid_index"] for p in out["patches"]]
    mask = d["valid"][i]
    require(picks == d["order"][i][mask].tolist(), "Different crops")
    local = d[candidate.seed]["local"][i : i + 1]
    n = int(mask.sum())
    w = candidate.head(local, mask[None])[0, mask].numpy()
    mixed = candidate.fraction * w + (1 - candidate.fraction) / n
    weights = [p["weight"] for p in out["patches"]]
    difference = max(abs(out["score"] - expected), float(abs(mixed - weights).max()))
    require(difference < 1e-4, "Live score or weight mismatch")
    changed = (out["decision"] == "generated") != bool(expected >= study_threshold)
    return ms, difference, changed


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    selected, gate = locked()
    stamp = load(OUT / "scored.json")
    require(
        file_digest(OUT / "test.npz") == stamp["scores"]
        and file_digest(OUT / "thresholds.json")
        == stamp["thresholds"]
        == load(OUT / "candidates.json")["thresholds"],
        "Run mismatch",
    )
    models = {s: load_candidate(s) for s in SEEDS}
    bundles = load(OUT / "candidates.json")["bundles"]
    rng = np.random.default_rng(412)
    results = dict(
        threads=2,
        batch=1,
        rng=412,
        per_cohort=50,
        warmup_images=4,
        candidates=file_digest(OUT / "candidates.json"),
        scored=file_digest(OUT / "scored.json"),
    )
    for stage in ("calibration", "test"):
        d = read(stage)
        path = DATA / (stage + ".jsonl")
        require(
            file_digest(path) == PLAN["manifests"][path.name], "Unexpected manifest"
        )
        rows = list(map(json.loads, path.read_text().splitlines()))
        raw = dict(np.load(OUT / (stage + ".npz")))
        nearest = {}
        for seed, candidate in models.items():
            k = key(seed, name("local", selected))
            study_threshold = gate["thresholds"][k]
            calibration = bundles[str(seed)]["cpu_calibration"]
            require(
                candidate.threshold == calibration["threshold"]
                and study_threshold == calibration["study_threshold"]
                and candidate.fraction == selected / 100,
                "Wrong candidate",
            )
            if stage == "test":
                np.testing.assert_array_equal(
                    raw[k] >= candidate.threshold, raw[k] >= study_threshold
                )
            ids = np.argsort(abs(raw[k] - study_threshold))[:10]
            log = [
                replay(candidate, d, rows[i], i, raw[k][i], study_threshold)
                for i in ids
            ]
            nearest[str(seed)] = dict(
                n=len(log),
                max_error=max(v[1] for v in log),
                changed=sum(v[2] for v in log),
            )
        results[stage + "_nearest"] = nearest
        require(
            all(v["changed"] == 0 for v in nearest.values()),
            "Changed boundary decisions",
        )
        print(stage, nearest, flush=True)
        if stage != "test":
            continue
        cohorts = np.array(d["cohort"])
        chosen = np.stack(
            [
                rng.choice(np.flatnonzero(cohorts == g), 50, replace=False)
                for g in np.unique(cohorts)
            ],
            axis=1,
        ).ravel()
        times = []
        errors = []
        changed = 0
        for j, i in enumerate(chosen):
            for s in rng.permutation(SEEDS):
                k = key(s, name("local", selected))
                ms, err, change = replay(
                    models[s], d, rows[i], i, raw[k][i], gate["thresholds"][k]
                )
                errors.append(err)
                changed += change
                if j >= 4:
                    times.append(ms)
        results["sample"] = dict(
            images=len(chosen),
            predictions=len(errors),
            changed=changed,
            max_error=max(errors),
            timed=len(times),
            median_ms=float(np.median(times)),
            p90_ms=float(np.quantile(times, 0.9)),
        )
        require(changed == 0, "Changed test decisions")
        print(results["sample"])
    write_json(OUT / "replay.json", results)


if __name__ == "__main__":
    main()
