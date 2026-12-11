import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from src.data.dataset import read_manifest
from src.data.tiny_genimage import export_rows


def image_bytes(color, compress_level=6, mode="RGB"):
    buffer = io.BytesIO()
    Image.new(mode, (320, 256), color).save(
        buffer, "PNG", compress_level=compress_level
    )
    return buffer.getvalue()


def row(split, index, payload, label=0, generator=0):
    return (
        split,
        f"data/{split}-00000-of-00001.parquet",
        index,
        {
            "image": {"bytes": payload, "path": "../../untrusted.png"},
            "label": label,
            "generator": generator,
        },
    )


class TinyGenImageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_original_bytes_labels_and_pixel_duplicates_across_splits(self):
        validation = image_bytes("red", compress_level=0)
        reencoded = image_bytes("red", compress_level=9)
        self.assertNotEqual(validation, reencoded)
        rgba = image_bytes((0, 0, 255, 128), mode="RGBA")
        rows = [
            row("validation", 0, validation),
            row("validation", 1, image_bytes("green"), 1, 6),
            row("train", 0, reencoded),
            row("train", 1, image_bytes("yellow")),
            row("train", 2, rgba, 1, 1),
            row("train", 3, rgba, 1, 1),
        ]
        report = export_rows(rows, self.root, {"validation": 2, "train": 4})
        records = read_manifest(self.root / "samples.jsonl")
        self.assertEqual(report["accepted_rows"], {"val_id": 2, "train": 2})
        self.assertEqual(
            report["excluded_rows"],
            {"duplicate_across_splits": 1, "duplicate_within_split": 1},
        )
        self.assertEqual(report["patch_compatibility"]["train"]["native_256"], 2)
        self.assertEqual(
            {record["generator_family"] for record in records if record["label"]},
            {"SD15", "ADM"},
        )
        for record in records:
            self.assertTrue(Path(record["path"]).is_relative_to(self.root / "images"))
        exported = next(
            record for record in records if record["original_mode"] == "RGBA"
        )
        self.assertEqual(Path(exported["path"]).read_bytes(), rgba)
        before = (self.root / "samples.jsonl").read_bytes()
        export_rows(rows, self.root, {"validation": 2, "train": 4})
        self.assertEqual((self.root / "samples.jsonl").read_bytes(), before)

    def test_conflicting_labels_do_not_publish_manifest(self):
        payload = image_bytes("red")
        rows = [row("validation", 0, payload), row("train", 0, payload, 1, 1)]
        with self.assertRaisesRegex(ValueError, "Conflicting labels"):
            export_rows(rows, self.root)
        self.assertFalse((self.root / "samples.jsonl").exists())

    def test_incomplete_inventory_and_inconsistent_labels_fail(self):
        rows = [
            row("validation", 0, image_bytes("red")),
            row("train", 0, image_bytes("blue")),
        ]
        with self.assertRaisesRegex(ValueError, "Unexpected source counts"):
            export_rows(rows, self.root, {"validation": 1, "train": 2})
        self.assertFalse((self.root / "samples.jsonl").exists())
        with self.assertRaisesRegex(ValueError, "Inconsistent label"):
            export_rows([row("validation", 0, image_bytes("red"), 0, 1)], self.root)

    def test_unreadable_images_are_audited_and_small_images_keep_native_size(self):
        small = io.BytesIO()
        Image.new("L", (128, 96), 45).save(small, "PNG")
        rows = [
            row("validation", 0, small.getvalue()),
            row("train", 0, image_bytes("blue")),
            row("train", 1, b"broken"),
        ]
        report = export_rows(rows, self.root)
        self.assertEqual(report["excluded_rows"], {"unreadable_image": 1})
        self.assertEqual(report["patch_compatibility"]["val_id"]["global_only"], 1)
        excluded = json.loads((self.root / "excluded.jsonl").read_text())
        self.assertEqual(excluded["source_row"], 1)
        records = read_manifest(self.root / "samples.jsonl")
        small_record = next(record for record in records if record["split"] == "val_id")
        with Image.open(small_record["path"]) as image:
            self.assertEqual(image.size, (128, 96))
            self.assertEqual(image.mode, "L")


if __name__ == "__main__":
    unittest.main()
