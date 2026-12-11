"""Run a small real-data compatibility check, not an accuracy benchmark."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from hydra import compose, initialize_config_dir
from PIL import Image
import torch

from src.data.dataset import build_datasets
from src.data.views import canonical_image, image_tensor
from src.model.model import build_model
from src.prediction import load_detector, predict_image
from src.runtime import seed_everything
from src.training import detection_loss, make_loader, run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/tiny-genimage-jpeg96/samples.jsonl")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    groups = defaultdict(list)
    for line in args.manifest.open():
        record = json.loads(line)
        path = Path(record["path"])
        record["path"] = str(
            (args.manifest.parent / path).resolve() if not path.is_absolute() else path
        )
        groups[record["split"], record.get("generator_family") or "Real"].append(record)
    families = sorted({family for _, family in groups if family != "Real"})
    subset = []
    for split, per_family in (("train", 2), ("val_id", 1)):
        for family in ["Real", *families]:
            count = per_family * len(families) if family == "Real" else per_family
            if len(groups[split, family]) < count:
                raise ValueError(f"Too few {split}/{family} images")
            subset.extend(groups[split, family][:count])
    manifest = args.output / "compatibility.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in subset))
    root = Path(__file__).resolve().parents[1]

    def configuration(*overrides, pretrain=False):
        with initialize_config_dir(
            config_dir=str(root / "configs"), version_base="1.3"
        ):
            config = compose(
                config_name="pretrain" if pretrain else "config",
                overrides=[
                    "data=tiny_genimage_jpeg96",
                    "model=dual_resolution",
                    "device=cpu",
                    "threads=2",
                    "epochs=1",
                    "loader.batch_size=4",
                    "tracking.experiment=tiny-genimage-mitigation",
                    *overrides,
                ],
            )
        config.data.manifest = str(manifest)
        return config

    seed_everything(17, threads=2)
    config = configuration()
    datasets, _ = build_datasets(config)
    assert config.views.global_size == config.views.local_size == 128
    assert config.views.geometry == "shared_square" and config.views.border_trim == 2
    for dataset in datasets.values():
        for index, item in enumerate(dataset):
            assert item["global"].shape == (3, 128, 128)
            assert item["local_mask"].all()
            with Image.open(dataset.records[index]["path"]) as original:
                image = canonical_image(original)
            sx, sy, sw, sh = item["source_crop_box"].tolist()
            expected = image.crop((sx, sy, sx + sw, sy + sh)).resize(
                (128, 128), Image.Resampling.BILINEAR
            )
            torch.testing.assert_close(
                item["global"], image_tensor(expected), rtol=0, atol=0
            )
            for local, box in zip(item["local"], item["crop_boxes"]):
                x, y, w, h = box.tolist()
                assert sx <= x <= sx + sw - w and sy <= y <= sy + sh - h
                torch.testing.assert_close(
                    local,
                    image_tensor(image.crop((x, y, x + w, y + h))),
                    rtol=0,
                    atol=0,
                )
    batch = next(iter(make_loader(datasets["train"], config)))
    for name in ("baseline", "dual_resolution", "dual_imagenet"):
        cfg = configuration(f"model={name}")
        model = build_model(cfg, download_weights=False)
        loss = detection_loss(model(batch), batch, cfg.loss)
        assert torch.isfinite(loss)
        loss.backward()
        print(f"{name}: 128x128 forward/backward passed", flush=True)

    checkpoint = run_training(config, args.output / "dual")
    model, saved, _ = load_detector(checkpoint, "cpu")
    biggan = next(
        r
        for r in subset
        if r["split"] == "val_id" and r.get("generator_family") == "BigGAN"
    )
    prediction = predict_image(model, biggan["path"], saved, "cpu")
    assert prediction["route"] == "fused" and prediction["source_crop_box"] == [
        0,
        0,
        128,
        128,
    ]
    for objective in ("reconstruction", "flow"):
        cfg = configuration(f"spectral={objective}", pretrain=True)
        reference = run_training(cfg, args.output / f"pretrain-{objective}")
        cfg = configuration(f"spectral={objective}")
        cfg.pretrained_reference = str(reference)
        path = run_training(cfg, args.output / f"detector-{objective}")
        model, saved, _ = load_detector(path, "cpu")
        result = predict_image(model, biggan["path"], saved, "cpu")
        assert result["route"] == "fused" and 0 <= result["score"] <= 1
        print(
            f"{objective}: real-only pretraining, detector transfer and reload passed",
            flush=True,
        )
    summary = {
        "source_manifest": str(args.manifest.resolve()),
        "subset": str(manifest),
        "counts": {split: len(dataset) for split, dataset in datasets.items()},
        "views": {
            "global": 128,
            "local": 128,
            "geometry": "shared_square",
            "border_trim": 2,
        },
        "native_pixels_shared_roi": "passed",
        "models_forward_backward": [
            "baseline",
            "dual_resolution",
            "dual_imagenet (no pretrained weight download)",
        ],
        "one_epoch_training": [
            "dual",
            "pretrain-reconstruction",
            "detector-reconstruction",
            "pretrain-flow",
            "detector-flow",
        ],
        "checkpoint_reload_biggan": "fused",
        "interpretation": "Compatibility only; these few images/one epoch do not establish detector accuracy or shortcut independence",
    }
    (args.output / "compatibility-report.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
