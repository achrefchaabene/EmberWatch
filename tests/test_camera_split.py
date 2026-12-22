"""Unit tests for the provisional station-held-out protocol."""

import unittest
from copy import deepcopy

from src.data.figlib.camera_split import (
    build_camera_split,
    station_group,
)


def row(sid, camera, day, split="train"):
    return {
        "sequence_id": sid,
        "camera_base": camera,
        "event_day": day,
        "split": split,
    }


def dataset():
    return [
        row("h1", "hp-n-mobo", "20160101"),
        row("d1", "rm-n-mobo", "20160102"),
        row("f1", "lp-s-mobo", "20160103"),
        row("f2", "lp-n-mobo", "20160101"),
        row("f3", "lp-w-mobo", "20160102"),
    ]


def build(rows):
    return build_camera_split(
        rows,
        holdout_groups={"hp"},
        dev_groups={"rm"},
    )


class CameraSplitTests(unittest.TestCase):

    def test_station_grouping(self):
        self.assertEqual(station_group("lp-n-mobo"), "lp")
        self.assertEqual(station_group("lp-s-iqeye"), "lp")
        self.assertEqual(station_group("lo-s-mobo"), "lo_mlo")
        self.assertEqual(station_group("mlo-n-mobo"), "lo_mlo")

    def test_event_day_exclusions(self):
        result = build(dataset())

        labels = {
            r["sequence_id"]: r["camera_pilot_split"]
            for r in result
        }

        self.assertEqual(labels["h1"], "CAMERA_HOLDOUT")
        self.assertEqual(labels["d1"], "CAMERA_DEV")
        self.assertEqual(labels["f1"], "CAMERA_FIT")
        self.assertEqual(labels["f2"], "EXCLUDED")
        self.assertEqual(labels["f3"], "EXCLUDED")

    def test_input_preserved(self):
        rows = dataset()
        original = deepcopy(rows)
        build(rows)
        self.assertEqual(rows, original)

    def test_original_split_preserved(self):
        self.assertTrue(
            all(r["split"] == "train" for r in build(dataset()))
        )

    def test_reject_nontrain(self):
        rows = dataset()
        rows[0]["split"] = "val"
        with self.assertRaises(ValueError):
            build(rows)

    def test_reject_duplicate(self):
        rows = dataset()
        rows.append(dict(rows[0]))
        with self.assertRaises(ValueError):
            build(rows)

    def test_reject_invalid_day(self):
        rows = dataset()
        rows[0]["event_day"] = "20160230"
        with self.assertRaises(ValueError):
            build(rows)

    def test_reject_station_conflict(self):
        with self.assertRaises(ValueError):
            build_camera_split(
                dataset(),
                holdout_groups={"hp"},
                dev_groups={"hp"},
            )

    def test_reject_missing_camera(self):
        rows = dataset()
        rows[0]["camera_base"] = ""
        with self.assertRaises(ValueError):
            build(rows)

    def test_reject_unknown_station(self):
        with self.assertRaises(ValueError):
            build_camera_split(
                dataset(),
                holdout_groups={"unknown"},
                dev_groups={"rm"},
            )

    def test_deterministic(self):
        self.assertEqual(build(dataset()), build(dataset()))


if __name__ == "__main__":
    unittest.main()
