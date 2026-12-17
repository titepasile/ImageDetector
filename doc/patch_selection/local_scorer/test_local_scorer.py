"""Single-image pooling and boundary checks without training data or weights."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from . import export
from .predict import Candidate, load_candidate, predict


class TestCandidate(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.path = self.folder / "test.png"
        self.captured = []
        self.model = SimpleNamespace(
            global_encoder=lambda x: torch.full((1, 128), -7.0),
            global_projection=nn.Identity(),
            global_head=lambda g: torch.zeros(1, 2),
            local_encoder=lambda x: torch.arange(1.0, len(x) + 1)[:, None].expand(
                -1, 128
            ),
            local_projection=nn.Identity(),
            fusion_head=lambda x: self.captured.append(x) or torch.zeros(1, 2),
        )
        self.candidate = Candidate(
            self.model,
            lambda x, valid: valid.float().cumsum(1).eq(1).float() * valid,
            17,
            0.6,
            0.5,
        )

    def test_exact_concatenation(self):
        Image.new("RGB", (280, 400)).save(self.path)
        out = predict(self.candidate, self.path)
        self.assertEqual(out["decision"], "generated")
        boxes = [tuple(p["box_xywh"]) for p in out["patches"]]
        self.assertEqual(boxes[0], (76, 136, 128, 128))
        self.assertEqual(len(set(boxes)), 3)
        np.testing.assert_allclose(
            [p["weight"] for p in out["patches"]], [0.6 + 0.4 / 3, 0.4 / 3, 0.4 / 3]
        )
        (fused,) = self.captured
        torch.testing.assert_close(fused[:, :128], torch.full((1, 128), -7.0))
        torch.testing.assert_close(fused[:, 128:], torch.full((1, 128), 1.4))

    def test_single_native_patch(self):
        Image.new("RGBA", (128, 128)).save(self.path)
        out = predict(self.candidate, self.path)
        self.assertEqual(
            out["patches"], [dict(box_xywh=[0, 0, 128, 128], grid_index=0, weight=1.0)]
        )
        torch.testing.assert_close(self.captured[0][:, 128:], torch.ones(1, 128))

    def test_no_native_patch(self):
        Image.new("L", (127, 300)).save(self.path)
        out = predict(self.candidate, self.path)
        self.assertEqual(out["branch"], "global_only")
        self.assertIsNone(out["decision"])
        self.assertIsNone(out["threshold"])
        self.assertEqual(self.captured, [])

    def test_modified_bundle_rejected_before_deserialization(self):
        (self.folder / "candidates.json").write_text(
            json.dumps({"bundles": {"17": {"sha256": "old"}}})
        )
        (self.folder / "candidate-17.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_candidate(17, self.folder)

    def test_precision_at_calibration_boundary(self):
        rows = [dict(path=i, group_id=i, label=0) for i in range(100)]
        scores = np.linspace(0.001, 0.99, 100)
        candidate = SimpleNamespace(threshold=np.nextafter(scores[-2], np.inf))
        with patch.object(
            export, "predict", side_effect=lambda _, i: dict(score=scores[i] + 1e-6)
        ):
            result = export.calibrate_cpu(candidate, rows, scores)
        self.assertEqual(result["changed_before"], 1)
        self.assertEqual(result["false_positives"], 1)
        self.assertAlmostEqual(result["threshold"], candidate.threshold + 1e-6)
