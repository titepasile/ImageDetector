import copy
import json
from pathlib import Path
import tempfile
import unittest

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import torch

from scripts.run_branch_experiment import build_report, plan_commands
from src.branch_training import (
    RECIPES,
    make_optimizer,
    run_branch_experiment,
    tensor_digest,
    train_epoch,
    transfer_encoders,
    validate_config,
)
from src.data.dataset import build_datasets
from src.model.masked_reconstruction import (
    ReconstructionDecoder,
    mask_patches,
    reconstruction_losses,
)
from src.model.model import build_model
from src.prediction import load_detector
from src.runtime import load_checkpoint, seed_everything
from src.training import make_loader

ROOT = Path(__file__).resolve().parents[1]


def configuration(root, recipe="masked_spectral", warmup=1, joint=1):
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = compose(
            config_name="branch_experiment",
            overrides=[
                "data=synthetic",
                "device=cpu",
                "loader.workers=0",
                "loader.batch_size=4",
                "views.global_size=32",
                "views.local_size=32",
                "branch.mask_block=8",
                "model.global_encoder.base_channels=4",
                "model.local_encoder.base_channels=4",
                "model.global_encoder.blocks=[1,1]",
                "model.local_encoder.blocks=[1,1]",
                "model.embedding_dim=8",
                "branch.decoder_channels=4",
                "data.train_samples=8",
                "data.val_samples=8",
                "data.test_samples=8",
                "data.image_size=48",
                "branch.diagnostic_batches=1",
                "branch.probe_real=4",
                "branch.probe_per_family=4",
            ],
        )
    cfg.branch.recipe = recipe
    cfg.branch.warmup_epochs, cfg.branch.joint_epochs = warmup, joint
    cfg.epochs = warmup + joint
    cfg.tracking.uri = f"sqlite:///{root / 'mlflow.db'}"
    cfg.tracking.experiment = "branch-integration-tests"
    return cfg


class BranchExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        seed_everything(17)

    def test_mask_is_exact_deterministic_and_does_not_consume_global_rng(self):
        x = torch.rand(3, 3, 32, 32)
        before = torch.get_rng_state()
        masked, mask = mask_patches(x, 8, 0.5, 123)
        torch.testing.assert_close(before, torch.get_rng_state(), rtol=0, atol=0)
        self.assertTrue((mask.sum((1, 2, 3)) == 512).all())
        other, other_mask = mask_patches(x, 8, 0.5, 123)
        torch.testing.assert_close(masked, other, rtol=0, atol=0)
        torch.testing.assert_close(mask, other_mask, rtol=0, atol=0)
        torch.testing.assert_close(masked[~mask.expand_as(x)], x[~mask.expand_as(x)])
        zero, spectral = reconstruction_losses(x, x, mask)
        self.assertEqual(float(zero.sum() + spectral.sum()), 0)
        changed = x + mask.float()
        loss, _ = reconstruction_losses(changed, x, mask)
        torch.testing.assert_close(loss, torch.ones(3))

    def test_encoder_transfer_discards_heads_and_decoder(self):
        cfg = configuration(self.root)
        source = build_model(cfg)
        target = copy.deepcopy(source)
        original = copy.deepcopy(target.state_dict())
        with torch.no_grad():
            for parameter in source.parameters():
                parameter.add_(1)
        transfer_encoders(source, target)
        for key, value in target.state_dict().items():
            expected = (
                source.state_dict()[key]
                if key.startswith(("global_encoder.", "local_encoder."))
                else original[key]
            )
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
        self.assertFalse(any("decoder" in key for key in target.state_dict()))

    def test_global_warmup_is_identical_across_local_objectives_and_local_encoder_updates(
        self,
    ):
        globals_after = []
        initial_hashes = []
        for recipe in RECIPES[1:]:
            cfg = configuration(self.root, recipe)
            seed_everything(cfg.seed)
            model = build_model(cfg)
            initial_hashes.append(tensor_digest(model.state_dict()))
            before = tensor_digest(model.local_encoder.state_dict())
            decoder = None if recipe == "supervised" else ReconstructionDecoder(8, 1, 4)
            optimizer = make_optimizer(model, decoder, cfg, True)
            datasets, _ = build_datasets(cfg)
            train_epoch(
                model,
                decoder,
                make_loader(datasets["train"], cfg, training=True),
                optimizer,
                cfg,
                torch.device("cpu"),
                0,
                True,
            )
            globals_after.append(tensor_digest(model.global_encoder.state_dict()))
            self.assertNotEqual(before, tensor_digest(model.local_encoder.state_dict()))
            self.assertTrue(all(p.grad is None for p in model.fusion_head.parameters()))
            if recipe != "supervised":
                self.assertTrue(
                    all(p.grad is None for p in model.local_head.parameters())
                )
                self.assertTrue(
                    any(
                        p.grad is not None and p.grad.abs().sum() > 0
                        for p in decoder.parameters()
                    )
                )
        self.assertEqual(len(set(initial_hashes)), 1)
        self.assertEqual(len(set(globals_after)), 1)

    def test_matrix_contains_both_rates_and_no_holdout_commands(self):
        commands = plan_commands(self.root / "data", self.root / "outputs")
        self.assertEqual(len(commands), 24)
        self.assertEqual({c["lr"] for c in commands}, {0.001, 0.0003})
        self.assertEqual({c["recipe"] for c in commands}, set(RECIPES))
        self.assertEqual(len({c["name"] for c in commands}), 24)
        self.assertTrue(all("scripts.train_branches" in c["argv"] for c in commands))
        self.assertFalse(any("scripts.eval" in c["argv"] for c in commands))

    def test_leakage_rejected_before_images_are_read(self):
        cfg = configuration(self.root)
        cfg.data.name = "manifest"
        OmegaConf.update(
            cfg, "data.manifest", str(self.root / "bad.jsonl"), force_add=True
        )
        for record in (
            dict(split="test", source_domain="camera"),
            dict(split="train", source_domain="coco2017"),
            dict(
                split="val_id", source_domain="genimage", generator_family="Midjourney"
            ),
        ):
            Path(cfg.data.manifest).write_text(json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, "development data only"):
                validate_config(cfg)

    def test_every_recipe_finishes_and_report_verifies_paired_initializations(self):
        commands = []
        for recipe in RECIPES:
            cfg = configuration(self.root, recipe)
            folder = self.root / recipe
            path = run_branch_experiment(cfg, folder)
            model, saved, state = load_detector(path, torch.device("cpu"))
            self.assertIsNone(model.reference)
            self.assertEqual(state["task"], "train")
            self.assertEqual(
                state["optimizer"]["param_groups"][0]["lr"], cfg.optimizer.lr
            )
            self.assertTrue((folder / "final-probe.json").exists())
            if recipe != "scratch":
                transition = json.loads((folder / "transition.json").read_text())
                initial = json.loads((folder / "initialization.json").read_text())
                self.assertEqual(
                    transition["heads_sha256"], initial["downstream_heads_sha256"]
                )
                self.assertIsNone(load_checkpoint(folder / "last.pt")["decoder"])
            commands.append({"directory": str(folder)})
        report = build_report(commands, self.root)
        self.assertEqual(len(report["runs"]), 4)
        self.assertTrue((self.root / "report.md").exists())

    def test_resume_matches_full_training_before_at_and_after_transition(self):
        cfg = configuration(self.root, warmup=2, joint=2)
        run_branch_experiment(cfg, self.root / "full")
        expected = load_checkpoint(self.root / "full/last.pt")
        for stop in (1, 2, 3):
            partial, resumed = (
                self.root / f"partial-{stop}",
                self.root / f"resumed-{stop}",
            )
            cfg.resume = None
            run_branch_experiment(cfg, partial, stop_after_epoch=stop)
            cfg.resume = str(partial / "last.pt")
            run_branch_experiment(cfg, resumed)
            actual = load_checkpoint(resumed / "last.pt")
            self.assertIsNone(actual["decoder"])
            for key, value in expected["model"].items():
                torch.testing.assert_close(value, actual["model"][key], rtol=0, atol=0)
            self.assertEqual(actual["best_value"], expected["best_value"])
            self.assertEqual(actual["best_epoch"], expected["best_epoch"])
            self.assertEqual(
                len((resumed / "metrics.jsonl").read_text().splitlines()), cfg.epochs
            )


if __name__ == "__main__":
    unittest.main()
