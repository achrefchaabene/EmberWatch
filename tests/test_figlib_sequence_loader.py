"""Unit tests for the M1 frame loader."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from src.data.figlib.sequence_loader import (
    build_records,
    load_rgb_frame,
    parse_smoke_label,
)


class FrameLoaderTests(unittest.TestCase):

    def setUp(self):
        self.temp = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "seq").mkdir()

        for name in ("a.jpg", "b.jpg"):
            Image.new("RGB", (8, 6), (100, 120, 140)).save(
                self.root / "seq" / name
            )

        self.rows = [
            {
                "sequence_id": "seq",
                "filename": "a.jpg",
                "timestamp_utc": "2016-01-01T12:00:00+00:00",
                "relative_seconds": "-60",
                "width": "8",
                "height": "6",
                "image_path": "seq/a.jpg",
                "split": "train",
                "smoke_present": "",
            },
            {
                "sequence_id": "seq",
                "filename": "b.jpg",
                "timestamp_utc": "2016-01-01T12:01:00+00:00",
                "relative_seconds": "0",
                "width": "8",
                "height": "6",
                "image_path": "seq/b.jpg",
                "split": "train",
                "smoke_present": "true",
            },
        ]

    def test_unknown_label(self):
        self.assertIsNone(parse_smoke_label(""))
        self.assertIsNone(parse_smoke_label(None))

    def test_binary_labels(self):
        self.assertEqual(parse_smoke_label("true"), 1)
        self.assertEqual(parse_smoke_label("false"), 0)

    def test_invalid_label(self):
        with self.assertRaises(ValueError):
            parse_smoke_label("fire")

    def test_chronological_order(self):
        records = build_records(self.rows[::-1], self.root)
        self.assertEqual(records[0].filename, "a.jpg")
        self.assertIsNone(records[0].smoke_label)
        self.assertEqual(records[1].smoke_label, 1)

    def test_original_shape(self):
        r = build_records(self.rows, self.root)[0]
        image = load_rgb_frame(r)
        self.assertEqual(image.shape, (3, 6, 8))
        self.assertEqual(image.dtype, np.uint8)

    def test_m3_candidate_shape(self):
        r = build_records(self.rows, self.root)[0]
        image = load_rgb_frame(r, (1536, 1024))
        self.assertEqual(image.shape, (3, 1024, 1536))

    def test_dimension_mismatch(self):
        self.rows[0]["width"] = "9"
        r = build_records(self.rows, self.root)[0]
        with self.assertRaises(ValueError):
            load_rgb_frame(r)

    def test_path_mismatch(self):
        self.rows[0]["image_path"] = "../a.jpg"
        with self.assertRaises(ValueError):
            build_records(self.rows, self.root)

    def test_duplicate_identity(self):
        with self.assertRaises(ValueError):
            build_records(self.rows + self.rows, self.root)

    def test_invalid_timestamp_alignment(self):
        self.rows[1]["relative_seconds"] = "10"
        with self.assertRaises(ValueError):
            build_records(self.rows, self.root)

    def test_nontrain_rejected(self):
        self.rows[0]["split"] = "val"
        with self.assertRaises(ValueError):
            build_records(self.rows, self.root)

    def test_missing_image(self):
        (self.root / "seq" / "a.jpg").unlink()
        with self.assertRaises(FileNotFoundError):
            build_records(self.rows, self.root)
