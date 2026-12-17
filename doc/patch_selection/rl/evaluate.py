"""Freeze all calibration cutoffs before test image encoding or scoring."""

import argparse
import json
import torch

from src.holdout_evaluation import select_threshold
from .cache import (
    DATA,
    OUT,
    ENTRY,
    detector,
    now,
    require,
    file_digest,
    load,
    get_cache,
    check_gate,
    write_json,
)
from .train import training_plan, load_policy
from .policy import STRATEGIES, subset
from .control import ALL, apply, RULE, fit


def frozen():
    manifest = load(OUT / "policies.json")
    require(
        training_plan() == load(OUT / "training-plan.json")
        and file_digest(OUT / "training-plan.json") == manifest["plan_sha256"],
        "Training changed",
    )
    return {RULE: fit(), **{name: load_policy(name, manifest) for name in STRATEGIES}}


def cohorts(stage, data):
    ids = set(data["group_id"])
    require(len(ids) == len(data["sample_id"]), "Repeated groups")
    for prior in (
        ["development"] if stage == "calibration" else ["development", "calibration"]
    ):
        with (DATA / f"{prior}.jsonl").open() as f:
            require(
                not ids.intersection(json.loads(line)["group_id"] for line in f),
                "Group overlap",
            )


@torch.no_grad()
def scores(stage, policies):
    model = detector()
    data = get_cache(stage)
    cohorts(stage, data)
    expected = 1000 if stage == "calibration" else 4000
    require(len(data["g"]) == expected, "Wrong number of examples")
    out = {}
    for name in ALL:
        margins, actions = zip(
            *(
                apply(model, subset(data, ix), name, policies)
                for ix in torch.arange(expected).split(512)
            )
        )
        logits = torch.cat(margins)
        picks = torch.cat(actions)
        require(torch.isfinite(logits).all().item(), "Non-finite margin")
        probabilities = logits.sigmoid().tolist()
        out[name] = dict(score=probabilities, order=picks.tolist())
    results = {
        k: data[k] for k in ("sample_id", "group_id", "generator_family", "cohort")
    }
    results.update(y=data["y"].tolist(), methods=out)
    write_json(OUT / f"{stage}-results.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["calibration", "test"])
    stage = parser.parse_args().stage
    torch.set_num_threads(2)
    policies = frozen()
    gate = OUT / "thresholds-frozen.json"
    if stage == "calibration":
        if gate.exists():
            check_gate()
            print("Reusing frozen calibration")
            return
        require(not (OUT / "test.pt").exists(), "Test cache predates calibration")
        r = scores(stage, policies)
        thresholds = {}
        for name in ALL:
            predictions = [
                dict(group_id=g, target=y, score=s)
                for g, y, s in zip(
                    r["group_id"], r["y"], r["methods"][name]["score"], strict=True
                )
            ]
            thresholds[name] = select_threshold(predictions, target_fpr=0.01)
            print(
                name, thresholds[name]["calibration_fpr"], thresholds[name]["threshold"]
            )
        write_json(
            gate,
            dict(
                frozen_at=now(),
                policy_manifest=file_digest(OUT / "policies.json"),
                calibration_sha256=file_digest(OUT / "calibration-results.json"),
                checkpoint=ENTRY["sha256"],
                rule_sha256=file_digest(OUT / "confidence.json"),
                thresholds=thresholds,
                code=file_digest(__file__),
            ),
        )
    else:
        check_gate()
        barrier = load(gate)
        require(
            barrier["rule_sha256"] == file_digest(OUT / "confidence.json"),
            "Rule changed",
        )
        require(barrier["code"] == file_digest(__file__), "Scoring code changed")
        require(
            barrier["frozen_at"] <= load(OUT / "test.json")["start"],
            "Calibration barrier",
        )
        scores(stage, policies)
        write_json(
            OUT / "scored.json",
            dict(
                completed=now(),
                barrier=file_digest(gate),
                test_sha256=file_digest(OUT / "test-results.json"),
            ),
        )
    print(stage, "complete", now(), flush=True)


if __name__ == "__main__":
    main()
