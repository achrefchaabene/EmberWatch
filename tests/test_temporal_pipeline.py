"""
Tests d'integration du pipeline temporel FIgLib.

Verification des rapports, des affectations temporelles,
de la conservation des donnees et des erreurs.
"""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.figlib.temporal_pipeline import (
    REPORT_NAMES,
    run_temporal_pipeline,
)


class TestTemporalPipeline(unittest.TestCase):

    def setUp(self):
        """Preparer des donnees synthetiques sur le disque D."""

        self.temp = tempfile.TemporaryDirectory(
            dir=Path.cwd()
        )

        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)

        self.inventory_path = self.root / "inventory.csv"
        self.manifest_path = self.root / "manifest.csv"
        self.output_dir = self.root / "reports"

        # Creer quatre sequences couvrant les trois periodes.
        self.sequences = [
            "20201231_Alpha_rm-n-mobo-c",
            "20220101_Alpha_pi-s-mobo-c",
            "20240101_Beta_rm-n-mobo-c",
            "20240101_Beta_pi-s-mobo-c",
        ]

        self.inventory = pd.DataFrame({
            "sequence_id": self.sequences,
            "image_count": [81, 41, 81, 41],
            "status": ["success"] * 4,
        })

        # Simuler deux images locales avec annotations.
        self.manifest = pd.DataFrame({
            "sequence_id": self.sequences[:2],
            "filename": ["image1.jpg", "image2.jpg"],
            "image_path": [
                "data/image1.jpg",
                "data/image2.jpg",
            ],
            "relative_seconds": [-60, 60],
            "fire_id": [pd.NA, pd.NA],
            "split": [pd.NA, pd.NA],
            "smoke_present": [pd.NA, pd.NA],
            "has_official_bbox": [False, True],
        })

        self.save_inputs()

    def save_inputs(self):
        """Sauvegarder les entrees de test."""

        self.inventory.to_csv(
            self.inventory_path, index=False
        )

        self.manifest.to_csv(
            self.manifest_path, index=False
        )

    def run_pipeline(self):
        """Executer le pipeline avec les chemins de test."""

        return run_temporal_pipeline(
            inventory_path=self.inventory_path,
            manifest_path=self.manifest_path,
            output_dir=self.output_dir,
        )

    def read_report(self, name):
        """Relire un rapport genere."""

        return pd.read_csv(self.output_dir / name)

    def test_complete_pipeline(self):
        """Verifier la generation des cinq rapports."""

        summary = self.run_pipeline()

        self.assertEqual(summary["reports"], 5)
        self.assertEqual(summary["sequences"], 4)
        self.assertEqual(summary["inventory_images"], 244)
        self.assertEqual(summary["event_days"], 3)
        self.assertEqual(summary["local_images"], 2)

        self.assertEqual(
            {path.name for path in self.output_dir.iterdir()},
            set(REPORT_NAMES),
        )

    def test_global_distribution(self):
        """Verifier les statistiques des trois periodes."""

        self.run_pipeline()

        report = self.read_report(
            "global_temporal_summary.csv"
        )

        self.assertEqual(
            report["split"].tolist(),
            ["train", "val", "test"],
        )

        self.assertEqual(
            report["sequences"].tolist(),
            [1, 1, 2],
        )

        self.assertEqual(
            report["images"].tolist(),
            [81, 41, 122],
        )

        self.assertEqual(
            report["days"].tolist(),
            [1, 1, 1],
        )

    def test_local_distribution(self):
        """Verifier les images locales et leurs annotations."""

        summary = self.run_pipeline()

        report = self.read_report(
            "local_temporal_summary.csv"
        )

        self.assertEqual(
            report["images"].tolist(),
            [1, 1, 0],
        )

        self.assertEqual(
            report["annotated_images"].tolist(),
            [0, 1, 0],
        )

        self.assertEqual(
            summary["empty_local_splits"],
            ["test"],
        )

    def test_manifest_preservation(self):
        """Conserver les champs et les labels originaux."""

        self.run_pipeline()

        result = self.read_report(
            "dataset_manifest_temporal.csv"
        )

        original = pd.read_csv(self.manifest_path)

        columns = [
            col for col in original.columns
            if col != "split"
        ]

        pd.testing.assert_frame_equal(
            result[columns],
            original[columns],
            check_dtype=False,
        )

        self.assertTrue(
            result["fire_id"].isna().all()
        )

        self.assertTrue(
            result["smoke_present"].isna().all()
        )

        self.assertEqual(
            result["split"].tolist(),
            ["train", "val"],
        )

    def test_cross_period_links(self):
        """Signaler les liens sans modifier les splits."""

        summary = self.run_pipeline()

        report = self.read_report(
            "cross_period_links.csv"
        )

        self.assertEqual(
            summary["cross_period_links"], 1
        )

        self.assertEqual(len(report), 1)

        self.assertEqual(
            report.iloc[0]["reason"],
            "same_name_across_dates",
        )

        self.assertEqual(
            report.iloc[0]["audit_status"],
            "pending_manual_review",
        )

        self.assertNotEqual(
            report.iloc[0]["split_a"],
            report.iloc[0]["split_b"],
        )

    def test_no_report_overwrite(self):
        """Interdire tout ecrasement des rapports."""

        self.run_pipeline()

        before = {
            path.name: path.read_bytes()
            for path in self.output_dir.iterdir()
        }

        with self.assertRaises(FileExistsError):
            self.run_pipeline()

        after = {
            path.name: path.read_bytes()
            for path in self.output_dir.iterdir()
        }

        self.assertEqual(before, after)

    def test_unknown_local_sequence(self):
        """Refuser une sequence absente de l'inventaire."""

        self.manifest.loc[0, "sequence_id"] = (
            "20230101_Unknown_rm-n-mobo-c"
        )

        self.save_inputs()

        with self.assertRaisesRegex(
            ValueError, "Unknown local sequence"
        ):
            self.run_pipeline()

        self.assertFalse(self.output_dir.exists())

    def test_duplicate_manifest_images(self):
        """Refuser les images locales dupliquees."""

        self.manifest = pd.concat(
            [self.manifest, self.manifest.iloc[:1]],
            ignore_index=True,
        )

        self.save_inputs()

        with self.assertRaisesRegex(
            ValueError, "Duplicate manifest images"
        ):
            self.run_pipeline()

    def test_invalid_annotation_flags(self):
        """Refuser des indicateurs d'annotation invalides."""

        self.manifest["has_official_bbox"] = [
            "invalid", "invalid"
        ]

        self.save_inputs()

        with self.assertRaisesRegex(
            ValueError, "Invalid annotation flags"
        ):
            self.run_pipeline()

    def test_manifest_without_annotations(self):
        """Accepter un manifeste sans annotations officielles."""

        self.manifest = self.manifest.drop(
            columns=["has_official_bbox"]
        )

        self.save_inputs()

        self.run_pipeline()

        report = self.read_report(
            "local_temporal_summary.csv"
        )

        self.assertNotIn(
            "annotated_images", report.columns
        )

        self.assertEqual(
            report["images"].tolist(),
            [1, 1, 0],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
