"""Package one frozen detector, local scorer and matching decision rule per seed."""

import numpy as np
import torch

from src.data.dataset import read_manifest
from src.holdout_evaluation import select_threshold
from ..attention.features import DATA, PLAN, VIEW, SELECTION, detector, read
from ..gating.channel import load_channel
from .predict import Candidate, predict
from .evaluate import (
    OUT,
    SOURCE,
    SEEDS,
    file_digest,
    key,
    load,
    locked,
    name,
    require,
    write_json,
)


def calibrate_cpu(candidate, rows, cached):
    """Calibrate on the same real groups with the CLI's batch size and precision."""
    records = [
        dict(
            group_id=r["group_id"],
            target=r["label"],
            score=predict(candidate, r["path"])["score"],
        )
        for r in rows
    ]
    result = select_threshold(records, target_fpr=0.01)
    scores = np.array([r["score"] for r in records])
    err = float(abs(scores - cached).max())
    require(
        err < 1e-4 and result["calibration_fpr"] == 0.01, "Unexpected CPU calibration"
    )
    expected = cached >= candidate.threshold
    require(
        np.array_equal(expected, scores >= result["threshold"]), "Calibration decisions"
    )
    return dict(
        threshold=result["threshold"],
        study_threshold=candidate.threshold,
        max_error=err,
        changed_before=int(((scores >= candidate.threshold) != expected).sum()),
        groups=len(rows),
        false_positives=int((scores >= result["threshold"]).sum()),
    )


def main():
    torch.set_num_threads(2)
    selected, gate = locked()
    path = DATA / "calibration.jsonl"
    require(file_digest(path) == PLAN["manifests"][path.name], "Calibration manifest")
    rows = read_manifest(path)
    require(
        [r["sample_id"] for r in rows] == read("calibration")["sample_id"]
        and len(rows) == 1000,
        "Calibration order",
    )
    raw = dict(np.load(OUT / "calibration.npz"))
    channels = load(SOURCE / "channels.json")["models"]
    bundles = {}
    for seed in SEEDS:
        entry = PLAN["checkpoints"][str(seed)]
        require(
            file_digest(entry["path"]) == entry["sha256"],
            "Unexpected detector checksum",
        )
        # Only the verified original training checkpoint contains optimizer and RNG state.
        source = torch.load(entry["path"], map_location="cpu", weights_only=False)
        cfg = source["config"]
        require(
            cfg["seed"] == seed
            and cfg["views"] == VIEW
            and cfg["spectral"]["objective"] == "none"
            and source["epoch"] + 1 == entry["selected_epoch"],
            "Incompatible detector",
        )
        info = channels[str(seed)]["local"]
        head = load_channel(seed, "local", info)
        k = key(seed, name("local", selected))
        candidate = Candidate(
            detector(seed), head, seed, selected / 100, gate["thresholds"][k]
        )
        calibration = calibrate_cpu(candidate, rows, raw[k])
        meta = dict(
            seed=seed,
            views=VIEW,
            selection=SELECTION,
            learned_fraction=selected / 100,
            threshold=calibration["threshold"],
            calibration_fpr=0.01,
            detector_sha256=entry["sha256"],
            scorer_sha256=info["sha256"],
        )
        path = OUT / f"candidate-{seed}.pt"
        torch.save(
            dict(
                meta=meta,
                model_config=cfg["model"],
                model=source["model"],
                head=head.state_dict(),
            ),
            path,
        )
        bundles[str(seed)] = dict(
            meta=meta, sha256=file_digest(path), cpu_calibration=calibration
        )
        print(path, calibration, flush=True)
    write_json(
        OUT / "candidates.json",
        dict(bundles=bundles, thresholds=file_digest(OUT / "thresholds.json")),
    )


if __name__ == "__main__":
    main()
