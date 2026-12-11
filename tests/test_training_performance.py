"""Guard preprocessing and loading semantics while optimizing throughput."""

import io
import copy
from pathlib import Path
import types
import unittest

from hydra import compose, initialize_config_dir
import numpy as np
from PIL import Image, ImageOps
import torch

from src.data.views import ImageViews, canonical_image
from src.model.model import build_model
from src.runtime import move_batch, seed_everything
from src.training import detection_loss


def boolean_forward(self, batch):
    """Pre-optimization routing, retained as an output/gradient oracle."""
    global_features = self.global_projection(self.global_encoder(batch["global"]))
    mask = batch["local_mask"]
    valid = mask.any(dim=1)
    local_features = global_features.new_zeros((*mask.shape, global_features.shape[1]))
    if mask.any():
        encoded = self.local_encoder(batch["local"][mask])
        local_features[mask] = self.local_projection(encoded)
    local_features = local_features.sum(dim=1) / mask.sum(
        dim=1, keepdim=True
    ).clamp_min(1)
    global_logits = self.global_head(global_features)
    local_logits = self.local_head(local_features)
    fused_logits = self.fusion_head(torch.cat([global_features, local_features], dim=1))
    return dict(
        logits=torch.where(valid[:, None], fused_logits, global_logits),
        global_logits=global_logits,
        local_logits=local_logits,
        local_valid=valid,
    )


def legacy_canonical(image):
    image.seek(0)
    oriented = ImageOps.exif_transpose(image).convert("RGBA")
    background = Image.new("RGBA", oriented.size, "white")
    background.alpha_composite(oriented)
    return background.convert("RGB")


class PreprocessingParityTests(unittest.TestCase):
    def test_selective_views_preserve_pixels_masks_coordinates_and_epoch_seeds(self):
        torch.set_num_threads(1)
        for geometry, trim in (("letterbox", 0), ("shared_square", 2)):
            for training in (False, True):
                for patches in (1, 4):
                    for size in ((16, 80), (32, 32), (36, 80), (90, 66)):
                        image = Image.fromarray(
                            np.random.default_rng(7).integers(
                                0, 256, (size[1], size[0], 3), dtype=np.uint8
                            )
                        )
                        settings = dict(
                            global_size=32,
                            local_size=32,
                            patches=patches,
                            seed=17,
                            training=training,
                            geometry=geometry,
                            border_trim=trim,
                        )
                        for epoch in (0, 1):
                            full = ImageViews(**settings)
                            full.epoch = epoch
                            expected = full(image, "sample")
                            for mode in ("global", "local"):
                                with self.subTest(
                                    geometry=geometry,
                                    training=training,
                                    patches=patches,
                                    size=size,
                                    epoch=epoch,
                                    mode=mode,
                                ):
                                    selected = ImageViews(**settings, view_mode=mode)
                                    selected.epoch = epoch
                                    actual = selected(image, "sample")
                                    self.assertNotIn(
                                        "local" if mode == "global" else "global",
                                        actual,
                                    )
                                    self.assertEqual(
                                        set(actual),
                                        (
                                            {"global", "source_crop_box"}
                                            if mode == "global"
                                            else {
                                                "local",
                                                "local_mask",
                                                "crop_boxes",
                                                "source_crop_box",
                                            }
                                        ),
                                    )
                                    for key, value in actual.items():
                                        torch.testing.assert_close(
                                            value, expected[key], rtol=0, atol=0
                                        )

    def test_rgb_fast_path_matches_legacy_for_jpeg_orientation_and_transparency(self):
        pixels = np.random.default_rng(1).integers(0, 256, (49, 83, 3), dtype=np.uint8)
        rgb = Image.fromarray(pixels)
        fixtures = [rgb, rgb.convert("L"), rgb.convert("CMYK"), rgb.convert("P")]
        rgba = rgb.convert("RGBA")
        rgba.putalpha(117)
        fixtures.extend([rgba, rgba.convert("LA")])
        transparent = rgb.copy()
        transparent.info["transparency"] = tuple(int(v) for v in pixels[0, 0])
        fixtures.append(transparent)
        palette = rgb.convert("P")
        palette.info["transparency"] = 0
        fixtures.append(palette)
        for orientation in range(1, 9):
            stream = io.BytesIO()
            exif = Image.Exif()
            exif[274] = orientation
            rgb.save(stream, "JPEG", exif=exif)
            stream.seek(0)
            fixtures.append(Image.open(stream))
        for image in fixtures:
            with self.subTest(mode=image.mode, exif=image.getexif().get(274)):
                expected = legacy_canonical(image)
                actual = canonical_image(image)
                self.assertEqual(actual.mode, "RGB")
                self.assertEqual(actual.size, expected.size)
                self.assertEqual(actual.tobytes(), expected.tobytes())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_pinned_async_transfer_preserves_tensors_and_metadata(self):
        batch = {
            "global": torch.rand(2, 3, 32, 32).pin_memory(),
            "local_mask": torch.tensor([[True], [False]]).pin_memory(),
            "target": torch.tensor([0, 1]).pin_memory(),
            "sample_id": ["real", "generated"],
        }
        moved = move_batch(batch, torch.device("cuda"))
        torch.cuda.synchronize()
        returned = move_batch(moved, torch.device("cpu"))
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                self.assertEqual(moved[key].device.type, "cuda")
                torch.testing.assert_close(moved[key].cpu(), value, rtol=0, atol=0)
                torch.testing.assert_close(returned[key], value, rtol=0, atol=0)
            else:
                self.assertEqual(moved[key], value)


class PatchRoutingTests(unittest.TestCase):
    def check_routing(self, device):
        seed_everything(17)
        with initialize_config_dir(
            config_dir=str(Path(__file__).resolve().parents[1] / "configs"),
            version_base="1.3",
        ):
            config = compose(
                config_name="config",
                overrides=["model=dual_resolution", "model.dropout=0"],
            )
        template = build_model(config).to(device)
        for patches in (1, 4):
            for kind in ("full", "mixed", "empty"):
                cpu_mask = torch.ones(3, patches, dtype=torch.bool)
                if kind == "mixed":
                    cpu_mask[0] = False
                    cpu_mask[1, 1:] = False
                if kind == "empty":
                    cpu_mask.zero_()
                batch = {
                    "global": torch.rand(3, 3, 32, 32),
                    "local": torch.rand(3, patches, 3, 32, 32),
                    "local_mask": cpu_mask,
                    "target": torch.tensor([0, 1, 0]),
                    "loss_weight": torch.ones(3),
                }
                batch = move_batch(batch, device)
                old, new = copy.deepcopy(template), copy.deepcopy(template)
                old.forward = types.MethodType(boolean_forward, old)
                with self.subTest(device=device, patches=patches, mask=kind):
                    expected, actual = old(batch), new(batch)
                    for key in expected:
                        torch.testing.assert_close(
                            actual[key], expected[key], rtol=0, atol=0
                        )
                    detection_loss(expected, batch, config.loss).backward()
                    detection_loss(actual, batch, config.loss).backward()
                    for (name, a), (_, b) in zip(
                        old.named_parameters(), new.named_parameters()
                    ):
                        if a.grad is None:
                            self.assertIsNone(b.grad, name)
                        else:
                            torch.testing.assert_close(
                                b.grad, a.grad, rtol=0, atol=0, msg=name
                            )

    def test_indexed_routing_matches_boolean_outputs_and_gradients_cpu(self):
        self.check_routing("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_indexed_routing_matches_boolean_outputs_and_gradients_cuda(self):
        self.check_routing("cuda")


if __name__ == "__main__":
    unittest.main()
