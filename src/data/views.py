"""Shared square context and native-pixel patches for training and inference."""

import hashlib
import random

import numpy as np
from PIL import Image, ImageOps
import torch


def canonical_image(image):
    image.seek(0)
    oriented = ImageOps.exif_transpose(image)
    # Opaque RGB is already canonical. Avoid three full-resolution allocations
    # and alpha compositing on every JPEG, while retaining transparency handling
    # (including RGB PNGs with a tRNS key) for all other inputs.
    if oriented.mode == "RGB" and "transparency" not in oriented.info:
        return oriented
    oriented = oriented.convert("RGBA")
    background = Image.new("RGBA", oriented.size, "white")
    background.alpha_composite(oriented)
    return background.convert("RGB")


def image_tensor(image):
    return (
        torch.from_numpy(np.array(image, dtype=np.uint8, copy=True))
        .permute(2, 0, 1)
        .float()
        / 255
    )


def view_policy(settings):
    """Missing settings retain the preprocessing of historical checkpoints."""
    return {
        "geometry": settings.get("geometry", "letterbox"),
        "border_trim": settings.get("border_trim", 0),
    }


def required_views(config):
    """Execution-only selection; geometry and checkpoint preprocessing stay fixed."""
    if config.task == "pretrain":
        return "local"
    return "global" if config.model.name == "baseline" else "both"


class ImageViews:
    def __init__(
        self,
        global_size,
        local_size,
        patches,
        seed,
        training=False,
        geometry="letterbox",
        border_trim=0,
        view_mode="both",
    ):
        if min(global_size, local_size) < 32 or patches not in (1, 4):
            raise ValueError("View sizes must be >= 32; patches must be 1 or 4")
        self.global_size = global_size
        self.local_size = local_size
        self.patches = patches
        self.seed = seed
        self.training = training
        if geometry not in ("letterbox", "shared_square"):
            raise ValueError("Unknown view geometry")
        if type(border_trim) is not int or border_trim < 0:
            raise ValueError("border_trim must be a nonnegative integer")
        if geometry == "letterbox" and border_trim:
            raise ValueError("Legacy letterboxing requires border_trim=0")
        self.geometry = geometry
        self.border_trim = border_trim
        if view_mode not in ("both", "global", "local"):
            raise ValueError("view_mode must be both, global, or local")
        self.view_mode = view_mode
        self.epoch = 0

    def __call__(self, image, sample_id):
        seed_text = f"{self.seed}:{self.epoch}:{sample_id}".encode()
        rng = random.Random(int.from_bytes(hashlib.sha256(seed_text).digest()[:8]))
        width, height = image.size
        offset_x = offset_y = 0
        if self.geometry == "shared_square":
            # Never remove the last native local patch, notably on 128px BigGAN.
            margin = (
                self.border_trim
                if min(width, height) >= self.local_size + 2 * self.border_trim
                else 0
            )
            width, height = width - 2 * margin, height - 2 * margin
            side = min(width, height)
            max_x, max_y = width - side, height - side
            if self.training:
                offset_x, offset_y = rng.randint(0, max_x), rng.randint(0, max_y)
            else:
                offset_x, offset_y = max_x // 2, max_y // 2
            offset_x, offset_y = offset_x + margin, offset_y + margin
            if self.view_mode != "local":
                image = image.crop(
                    (offset_x, offset_y, offset_x + side, offset_y + side)
                )
            width = height = side
            if self.view_mode != "local":
                global_view = image_tensor(
                    image.resize(
                        (self.global_size, self.global_size), Image.Resampling.BILINEAR
                    )
                )
        elif self.view_mode != "local":
            scale = self.global_size / max(width, height)
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            resized = image.resize(size, Image.Resampling.BILINEAR)
            mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
            global_view = mean.expand(3, self.global_size, self.global_size).clone()
            x, y = (self.global_size - size[0]) // 2, (self.global_size - size[1]) // 2
            global_view[:, y : y + size[1], x : x + size[0]] = image_tensor(resized)

        result = {"source_crop_box": torch.tensor([offset_x, offset_y, width, height])}
        if self.view_mode != "local":
            result["global"] = global_view
        if self.view_mode == "global":
            return result

        local_views = torch.zeros(self.patches, 3, self.local_size, self.local_size)
        mask = torch.zeros(self.patches, dtype=torch.bool)
        boxes = torch.full((self.patches, 4), -1, dtype=torch.long)
        if width >= self.local_size and height >= self.local_size:
            max_x, max_y = width - self.local_size, height - self.local_size
            if self.training:
                count = (max_x + 1) * (max_y + 1)
                positions = rng.sample(range(count), min(self.patches, count))
                coordinates = [(p % (max_x + 1), p // (max_x + 1)) for p in positions]
            elif self.patches == 1:
                coordinates = [(max_x // 2, max_y // 2)]
            else:
                coordinates = list(
                    dict.fromkeys([(0, 0), (max_x, 0), (0, max_y), (max_x, max_y)])
                )
            for index, (x, y) in enumerate(coordinates):
                # Local-only execution crops directly from the canonical source,
                # avoiding a full-size square copy and an unused global resize.
                ix = x + (offset_x if self.view_mode == "local" else 0)
                iy = y + (offset_y if self.view_mode == "local" else 0)
                patch = image.crop((ix, iy, ix + self.local_size, iy + self.local_size))
                local_views[index] = image_tensor(patch)
                mask[index] = True
                boxes[index] = torch.tensor(
                    [x + offset_x, y + offset_y, self.local_size, self.local_size]
                )
        result.update(local=local_views, local_mask=mask, crop_boxes=boxes)
        return result
