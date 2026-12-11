"""JPEG table matching describes the final encode, never its prior history."""

from functools import lru_cache
import io

from PIL import Image, JpegImagePlugin


def quantization_key(image):
    return tuple(tuple(image.quantization[k]) for k in sorted(image.quantization))


@lru_cache(maxsize=100)
def standard_tables(quality):
    stream = io.BytesIO()
    Image.new("RGB", (8, 8)).save(stream, "JPEG", quality=quality, subsampling=0)
    with Image.open(io.BytesIO(stream.getvalue())) as image:
        return quantization_key(image)


@lru_cache(maxsize=1)
def quality_lookup():
    result = {}
    for quality in range(1, 101):
        result.setdefault(standard_tables(quality), []).append(quality)
    return result


def image_codec(image):
    result = {
        "codec": image.format or "unknown",
        "jpeg_quality": "not_jpeg",
        "jpeg_subsampling": "not_jpeg",
    }
    if image.format == "JPEG":
        matches = quality_lookup().get(quantization_key(image), [])
        result["jpeg_quality"] = "+".join(map(str, matches)) or "nonstandard_tables"
        result["jpeg_subsampling"] = str(JpegImagePlugin.get_sampling(image))
    return result


def resolution_stratum(width, height):
    side = min(width, height)
    if side < 128:
        return "below128"
    if side in (128, 256, 512, 1024):
        return str(side)
    if side < 256:
        return "129to255"
    if side < 512:
        return "257to511"
    if side < 1024:
        return "513to1023"
    return "above1024"
