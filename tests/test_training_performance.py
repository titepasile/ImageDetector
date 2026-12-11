"""Guard preprocessing and loading semantics while optimizing throughput."""

import io
import unittest

import numpy as np
from PIL import Image, ImageOps
import torch

from src.data.views import canonical_image
from src.runtime import move_batch


def legacy_canonical(image):
    image.seek(0)
    oriented = ImageOps.exif_transpose(image).convert("RGBA")
    background = Image.new("RGBA", oriented.size, "white")
    background.alpha_composite(oriented)
    return background.convert("RGB")


class PreprocessingParityTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
