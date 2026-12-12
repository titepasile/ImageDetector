import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from scripts.eval_branch_holdout import freeze_checkpoints, freeze_thresholds
from src.data.dataset import file_digest
from src.data.holdout import write_json, write_manifest
from src.holdout_evaluation import group_bootstrap


class BranchHoldoutTests(unittest.TestCase):
    def test_bootstrap_uses_explicit_development_selected_reference(self):
        rows = [
            dict(
                sample_id=str(i),
                group_id=str(i),
                target=i // 2,
                score=0.1 if i < 2 else 0.9,
            )
            for i in range(4)
        ]
        reversed_rows = [{**r, "score": 1 - r["score"]} for r in rows]
        result = group_bootstrap(
            {("scratch-low", 17): rows, ("other", 17): reversed_rows},
            {("scratch-low", 17): 0.5, ("other", 17): 0.5},
            repeats=20,
            baseline_variant="scratch-low",
        )
        self.assertEqual(result["baseline_variant"], "scratch-low")
        self.assertEqual(
            result["paired_difference_vs_baseline_ci95"]["other"]["auroc"], [-1.0, -1.0]
        )
        self.assertNotIn("scratch-low", result["paired_difference_vs_baseline_ci95"])

    def test_checkpoint_freezing_does_not_link_or_modify_training_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "training.pt"
            source.write_bytes(b"original checkpoint")
            model = {
                "name": "seed-17/variant",
                "source_checkpoint": str(source),
                "checkpoint_sha256": file_digest(source),
            }
            freeze_checkpoints([model], root / "evaluation")
            source.write_bytes(b"different training file")
            copied = root / "evaluation/seed-17/variant/best.pt"
            self.assertEqual(copied.read_bytes(), b"original checkpoint")
            copied.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                freeze_checkpoints([model], root / "evaluation")

    def test_all_calibrations_are_required_and_thresholds_are_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, output = root / "data", root / "evaluation"
            data.mkdir()
            manifest, predictions = [], []
            for i in range(4):
                image = data / f"{i}.png"
                Image.new("RGB", (8, 8), (i * 50, 0, 0)).save(image)
                manifest.append(
                    dict(
                        path=str(image),
                        label=0,
                        split="calibration",
                        sample_id=str(i),
                        group_id=str(i),
                        source_domain="fixture",
                    )
                )
                predictions.append(
                    dict(
                        target=0,
                        score=0.1 * i,
                        sample_id=str(i),
                        group_id=str(i),
                        source_domain="fixture",
                        generator_family="real",
                    )
                )
            digest = write_manifest(data / "calibration.jsonl", manifest)
            protocol = {"manifests": {"calibration.jsonl": digest}}
            models = [
                {"name": f"seed-17/model-{i}", "checkpoint_sha256": f"checkpoint-{i}"}
                for i in range(2)
            ]

            def complete(model):
                folder = output / model["name"] / "calibration"
                folder.mkdir(parents=True)
                path = folder / "predictions.jsonl"
                path.write_text("".join(json.dumps(r) + "\n" for r in predictions))
                stamp = (
                    output
                    / "completed"
                    / (model["name"].replace("/", "--") + "--calibration.json")
                )
                write_json(
                    stamp,
                    {
                        "checkpoint_sha256": model["checkpoint_sha256"],
                        "artifacts": {str(path): file_digest(path)},
                    },
                )

            complete(models[0])
            with self.assertRaises(FileNotFoundError):
                freeze_thresholds(models, data, output, protocol)
            self.assertFalse((output / "thresholds-frozen.json").exists())
            complete(models[1])
            freeze_thresholds(models, data, output, protocol)
            original = (output / "thresholds-frozen.json").read_bytes()
            freeze_thresholds(models, data, output, protocol)
            self.assertEqual((output / "thresholds-frozen.json").read_bytes(), original)
            threshold = output / models[0]["name"] / "threshold.json"
            value = json.loads(threshold.read_text())
            self.assertLessEqual(value["calibration_fpr"], 0.01)
            value["threshold"] = 0.0
            write_json(threshold, value)
            with self.assertRaisesRegex(ValueError, "Frozen threshold changed"):
                freeze_thresholds(models, data, output, protocol)


if __name__ == "__main__":
    unittest.main()
