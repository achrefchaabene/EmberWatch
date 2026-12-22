import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from collections import namedtuple

import pandas as pd

from src.data.figlib.batch_download import (
    load_inventory,
    check_disk_space,
    run_batch,
)

from src.data.figlib.download_report import (
    load_download_report,
)


MODULE = "src.data.figlib.batch_download"

GIB = 1024 ** 3

DiskUsage = namedtuple(
    "DiskUsage",
    ["total", "used", "free"],
)


class TestBatchDownload(unittest.TestCase):
    """Tester le pipeline global sans telechargement reel."""

    def setUp(self):

        # Creer un environnement temporaire isole.
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)

        self.inventory_path = self.root / "inventory.csv"
        self.report_path = self.root / "report.csv"

        self.sequence_ids = [
            "20200101_FIRE_camera-a",
            "20200102_FIRE_camera-b",
            "20200103_FIRE_camera-c",
            "20200104_FIRE_camera-d",
        ]

        self.inventory = pd.DataFrame([
            {
                "sequence_id": sequence_id,
                "sequence_url": (
                    f"https://example.test/{sequence_id}/index.html"
                ),
                "image_count": 2,
                "status": "success",
            }
            for sequence_id in self.sequence_ids
        ])

    def write_inventory(self, df):

        # Enregistrer un inventaire synthetique.
        df.to_csv(self.inventory_path, index=False)

    def test_valid_inventory(self):

        self.write_inventory(self.inventory)

        result = load_inventory(self.inventory_path)

        self.assertEqual(len(result), 4)
        self.assertEqual(result["image_count"].sum(), 8)

    def test_excluded_sequence(self):

        df = self.inventory.copy()

        df.loc[0, "status"] = "excluded_empty"
        df.loc[0, "image_count"] = 0

        self.write_inventory(df)

        result = load_inventory(self.inventory_path)

        self.assertEqual(len(result), 3)
        self.assertEqual(result["image_count"].sum(), 6)

    def test_duplicate_sequence(self):

        df = pd.concat([
            self.inventory,
            self.inventory.iloc[[0]],
        ])

        self.write_inventory(df)

        with self.assertRaises(ValueError):
            load_inventory(self.inventory_path)

    def test_unresolved_inventory_error(self):

        df = self.inventory.copy()
        df.loc[0, "status"] = "error"

        self.write_inventory(df)

        with self.assertRaises(ValueError):
            load_inventory(self.inventory_path)

    def test_invalid_image_count(self):

        df = self.inventory.copy()
        df.loc[0, "image_count"] = 0

        self.write_inventory(df)

        with self.assertRaises(ValueError):
            load_inventory(self.inventory_path)

    def test_missing_inventory_column(self):

        df = self.inventory.drop(columns=["image_count"])

        self.write_inventory(df)

        with self.assertRaises(ValueError):
            load_inventory(self.inventory_path)

    def test_disk_safety(self):

        # Simuler les six situations de stockage.
        cases = [
            (163, 20, True, True),
            (163, 0, True, False),
            (40, 20, True, False),
            (10, 20, False, True),
            (2, 20, False, False),
            (163, 14, False, False),
        ]

        def disk_usage(free):

            return DiskUsage(
                250 * GIB,
                (250 - free) * GIB,
                free * GIB,
            )

        for data, system, full, allowed in cases:

            with self.subTest(
                data=data,
                system=system,
                full=full,
            ):

                with patch(
                    f"{MODULE}.shutil.disk_usage",
                    side_effect=[
                        disk_usage(data),
                        disk_usage(system),
                    ],
                ):

                    if allowed:

                        check_disk_space(
                            full_download=full
                        )

                    else:

                        with self.assertRaises(RuntimeError):

                            check_disk_space(
                                full_download=full
                            )

    def test_dry_run(self):

        # Verifier que la simulation ne telecharge rien.
        with (
            patch(
                f"{MODULE}.load_inventory",
                return_value=self.inventory,
            ),
            patch(f"{MODULE}.get_archive_urls") as archives,
            patch(f"{MODULE}.process_sequence") as process,
            patch(f"{MODULE}.save_download_result") as save,
        ):

            result = run_batch(dry_run=True)

            self.assertEqual(result["selected"], 4)
            self.assertEqual(result["status"], "dry_run")

            archives.assert_not_called()
            process.assert_not_called()
            save.assert_not_called()

    def test_invalid_limit(self):

        with self.assertRaises(ValueError):
            run_batch(limit=0)

    def test_batch_report_integration(self):

        # Preparer les archives et les images simulees.
        archives = {
            sequence_id: (
                f"https://example.test/{sequence_id}.tgz"
            )
            for sequence_id in self.sequence_ids
        }

        image_urls = [
            "https://example.test/1465063200_-02400.jpg",
            "https://example.test/1465063260_-02340.jpg",
        ]

        statuses = [
            "completed",
            "skipped",
            "manual_review",
        ]

        def fake_process(**kwargs):

            sequence_id = kwargs["sequence_id"]

            index = self.sequence_ids.index(sequence_id)

            if index == 3:
                raise ConnectionError("Erreur reseau simulee")

            return {
                "sequence_id": sequence_id,
                "processing_status": statuses[index],
                "valid_count": 1 if index == 2 else 2,
            }

        # Isoler le traitement du reseau et des donnees reelles.
        with (
            patch(
                f"{MODULE}.load_inventory",
                return_value=self.inventory,
            ),
            patch(
                f"{MODULE}.get_archive_urls",
                return_value=archives,
            ),
            patch(
                f"{MODULE}.get_image_urls",
                return_value=image_urls,
            ),
            patch(f"{MODULE}.check_disk_space"),
            patch(f"{MODULE}.time.sleep"),
            patch(
                f"{MODULE}.REPORT_PATH",
                self.report_path,
            ),
            patch(
                f"{MODULE}.OUTPUT_ROOT",
                self.root / "images",
            ),
            patch(
                f"{MODULE}.ARCHIVE_ROOT",
                self.root / "archives",
            ),
            patch(
                f"{MODULE}.process_sequence",
                side_effect=fake_process,
            ) as mocked_process,
        ):

            counters = run_batch()

            self.assertEqual(
                counters,
                {
                    "completed": 1,
                    "skipped": 1,
                    "manual_review": 1,
                    "error": 1,
                },
            )

            self.assertEqual(mocked_process.call_count, 4)

        # Verifier la persistance des resultats.
        records = load_download_report(self.report_path)

        self.assertEqual(len(records), 4)

        for sequence_id, status in zip(
            self.sequence_ids,
            statuses + ["error"],
        ):

            row = records[sequence_id]

            self.assertEqual(
                row["processing_status"],
                status,
            )

            self.assertTrue(row["updated_at_utc"])

            self.assertGreaterEqual(
                float(row["duration_seconds"]),
                0,
            )

        self.assertIn(
            "Erreur reseau simulee",
            records[self.sequence_ids[3]]["error"],
        )

        self.assertFalse((self.root / "images").exists())
        self.assertFalse((self.root / "archives").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
