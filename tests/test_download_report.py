import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.data.figlib.download_report import (
    load_download_report,
    save_download_result,
)


class TestDownloadReport(unittest.TestCase):
    """Tester la persistance et la securite du rapport CSV."""

    def setUp(self):

        # Creer un environnement temporaire isole.
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)
        self.report = self.root / "report.csv"

        self.result = {
            "sequence_id": "sequence_001",
            "action": "download_extract",
            "processing_status": "completed",
            "expected_count": 81,
            "valid_count": 81,
            "archive_path": "archives/sequence.tgz",
            "download_info": {
                "size_bytes": 1000000,
                "sha256": "a" * 64,
                "attempts": 1,
            },
        }

    def test_missing_report(self):

        # Verifier le chargement d'un rapport absent.
        self.assertEqual(
            load_download_report(self.report),
            {},
        )

    def test_report_creation(self):

        # Verifier la creation et les metadonnees.
        save_download_result(self.result, self.report)

        records = load_download_report(self.report)

        self.assertEqual(len(records), 1)

        row = records["sequence_001"]

        self.assertEqual(row["valid_count"], "81")
        self.assertEqual(row["sha256"], "a" * 64)
        self.assertTrue(row["updated_at_utc"])

    def test_new_sequence(self):

        # Ajouter une nouvelle sequence.
        save_download_result(self.result, self.report)

        save_download_result(
            {
                "sequence_id": "sequence_002",
                "processing_status": "error",
                "error": "Erreur reseau",
            },
            self.report,
        )

        records = load_download_report(self.report)

        self.assertEqual(len(records), 2)

        self.assertEqual(
            records["sequence_002"]["error"],
            "Erreur reseau",
        )

    def test_update_without_duplicates(self):

        # Actualiser une sequence existante.
        save_download_result(self.result, self.report)

        updated = {
            **self.result,
            "processing_status": "skipped",
        }

        save_download_result(updated, self.report)

        records = load_download_report(self.report)

        self.assertEqual(len(records), 1)

        self.assertEqual(
            records["sequence_001"]["processing_status"],
            "skipped",
        )

    def test_missing_sequence_id(self):

        # Refuser un resultat sans identifiant.
        with self.assertRaises(ValueError):

            save_download_result(
                {"processing_status": "completed"},
                self.report,
            )

    def test_atomic_write_protection(self):

        # Proteger le rapport si le remplacement echoue.
        save_download_result(self.result, self.report)

        original = self.report.read_bytes()

        with patch(
            "src.data.figlib.download_report.os.replace",
            side_effect=OSError("Erreur simulee"),
        ):

            with self.assertRaises(OSError):

                save_download_result(
                    {
                        "sequence_id": "sequence_002",
                        "processing_status": "completed",
                    },
                    self.report,
                )

        self.assertEqual(
            self.report.read_bytes(),
            original,
        )

        self.assertEqual(
            list(self.root.glob(".download_report_*.tmp")),
            [],
        )

    def test_invalid_csv_structure(self):

        # Refuser une structure CSV incorrecte.
        self.report.write_text(
            "invalid_column\nvalue\n",
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):

            load_download_report(self.report)

    def test_resume_metadata_preservation(self):

        # Conserver les metadonnees apres une reprise.
        save_download_result(self.result, self.report)

        save_download_result(
            {
                "sequence_id": "sequence_001",
                "action": "skip_complete",
                "processing_status": "skipped",
                "valid_count": 81,
            },
            self.report,
        )

        records = load_download_report(self.report)

        row = records["sequence_001"]

        self.assertEqual(len(records), 1)
        self.assertEqual(row["sha256"], "a" * 64)
        self.assertEqual(row["size_bytes"], "1000000")
        self.assertEqual(row["attempts"], "1")

        self.assertEqual(
            row["archive_path"],
            "archives/sequence.tgz",
        )

    def test_new_download_metadata(self):

        # Remplacer les metadonnees apres un nouveau telechargement.
        save_download_result(self.result, self.report)

        updated = {
            **self.result,
            "download_info": {
                "size_bytes": 2000000,
                "sha256": "b" * 64,
                "attempts": 2,
            },
        }

        save_download_result(updated, self.report)

        row = load_download_report(
            self.report
        )["sequence_001"]

        self.assertEqual(row["sha256"], "b" * 64)
        self.assertEqual(row["size_bytes"], "2000000")
        self.assertEqual(row["attempts"], "2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
