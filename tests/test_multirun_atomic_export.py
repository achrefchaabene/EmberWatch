"""Tests fonctionnels de publication atomique multirun."""

import json
import shutil
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import test_multirun_integration as fixtures

from src.false_alarms import multirun_dataset as exporter

from src.false_alarms.contract import DatasetSplit

from src.false_alarms.data_science.dataset_loader import (
    load_verified_dataset,
)


# =========================================================
# 1. Preparer les fixtures physiques existantes
# =========================================================

class TestMultirunAtomicExport(unittest.TestCase):

    def setUp(self):
        """Construire un environnement de test isole."""

        self.fixture = fixtures.TestMultirunIntegration(
            "test_build_multirun_report"
        )

        self.addCleanup(self.fixture.doCleanups)

        self.fixture.setUp()

        temporary = TemporaryDirectory()

        self.addCleanup(temporary.cleanup)

        self.workspace = Path(temporary.name)

        self.output = self.workspace / "dataset_multirun"

        self.registry = self.fixture.registry

        self.items = []

        # Construire des objets intermediaires de test.
        # Les images PNG restent de vrais fichiers.
        for row in self.fixture.rows:

            verified = SimpleNamespace(
                source=SimpleNamespace(
                    image_root=self.fixture.root,
                ),
                bound_run=object(),
            )

            item = SimpleNamespace(
                example=row,
                verified_source=verified,
                split=DatasetSplit(row["split"]),
            )

            self.items.append(item)


    # =====================================================
    # 2. Adapter les PNG existants au staging temporaire
    # =====================================================

    def export_fixture_example(
        self,
        example,
        output_dir,
        image_root,
        bound_run,
    ):
        """Copier les PNG physiques sans modifier leur contenu."""

        row = dict(example)

        for field in (
            "roi_path",
            "context_path",
        ):

            source_path = (
                self.fixture.root / row[field]
            )

            target_path = (
                Path(output_dir) / row[field]
            )

            target_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            shutil.copyfile(
                source_path,
                target_path,
            )

        return row


    def execute_export(
        self,
        items=None,
        export_callback=None,
        output=None,
    ):
        """Executer le vrai exporteur avec des sources simulees."""

        if items is None:
            items = self.items

        if export_callback is None:
            export_callback = self.export_fixture_example

        if output is None:
            output = self.output

        # Simuler uniquement les sources en amont.
        # La publication, les manifestes et les controles
        # physiques restent les fonctions de production.
        with patch.object(
            exporter,
            "load_multirun_sources",
            return_value=(),
        ), patch.object(
            exporter,
            "build_multirun_registry",
            return_value=self.registry,
        ), patch.object(
            exporter,
            "consolidate_multirun_examples",
            return_value=items,
        ), patch.object(
            exporter,
            "validate_multirun_examples",
            return_value={"status": "PASS"},
        ), patch.object(
            exporter,
            "export_verified_example",
            side_effect=export_callback,
        ):

            return exporter.export_multirun_dataset(
                sources=(),
                output_dir=output,
            )


    def assert_no_staging(self):
        """Verifier le nettoyage des fichiers temporaires."""

        remaining = list(
            self.workspace.glob(
                ".dataset_multirun_*"
            )
        )

        self.assertEqual(remaining, [])


    # =====================================================
    # 3. Tests de publication complete
    # =====================================================

    def test_successful_atomic_export(self):
        """Publier un dataset physique complet."""

        report = self.execute_export()

        self.assertTrue(self.output.is_dir())

        self.assertEqual(
            report["dataset_version"],
            "2.0",
        )

        self.assertEqual(
            report["export_status"],
            "completed",
        )

        self.assertEqual(
            report["total_examples"],
            len(self.items),
        )

        self.assert_no_staging()


    def test_exported_dataset_loadable(self):
        """Relire le dataset publie avec le vrai Loader."""

        self.execute_export()

        dataset = load_verified_dataset(
            dataset_root=self.output
        )

        self.assertEqual(
            dataset.report["dataset_version"],
            "2.0",
        )

        self.assertEqual(
            len(dataset.train),
            len(self.fixture.train_rows),
        )

        self.assertEqual(
            len(dataset.val),
            len(self.fixture.val_rows),
        )


    def test_exported_png_count(self):
        """Verifier la presence des deux PNG par observation."""

        report = self.execute_export()

        images = list(
            self.output.rglob("*.png")
        )

        self.assertEqual(
            len(images),
            2 * len(self.items),
        )

        self.assertEqual(
            report["total_exported_png_files"],
            len(images),
        )


    def test_report_written_to_disk(self):
        """Verifier le contenu du rapport publie."""

        report = self.execute_export()

        stored = json.loads(
            (
                self.output / "dataset_report.json"
            ).read_text(encoding="utf-8")
        )

        self.assertEqual(stored, report)

        self.assertEqual(
            stored["source_run_count"],
            2,
        )

        self.assertNotIn(
            "source_run",
            stored,
        )


    # =====================================================
    # 4. Tests de securite et de rollback
    # =====================================================

    def test_existing_dataset_preserved(self):
        """Ne jamais ecraser un dataset existant."""

        self.output.mkdir()

        marker = self.output / "existing.txt"

        marker.write_text(
            "preserve",
            encoding="utf-8",
        )

        with self.assertRaises(FileExistsError):

            self.execute_export()

        self.assertEqual(
            marker.read_text(encoding="utf-8"),
            "preserve",
        )

        self.assert_no_staging()


    def test_partial_export_failure_rollback(self):
        """Nettoyer le staging si une extraction echoue."""

        calls = 0

        def failing_export(**kwargs):

            nonlocal calls

            calls += 1

            if calls == 2:

                raise RuntimeError(
                    "Simulated extraction failure."
                )

            return self.export_fixture_example(
                **kwargs
            )

        with self.assertRaisesRegex(
            RuntimeError,
            "Simulated extraction failure",
        ):

            self.execute_export(
                export_callback=failing_export
            )

        self.assertFalse(self.output.exists())

        self.assert_no_staging()


    def test_invalid_png_hash_rollback(self):
        """Refuser une image alteree avant publication."""

        def corrupted_export(**kwargs):

            row = self.export_fixture_example(
                **kwargs
            )

            target = (
                Path(kwargs["output_dir"])
                / row["roi_path"]
            )

            target.write_bytes(b"invalid PNG")

            return row

        with self.assertRaises(
            (ValueError, OSError)
        ):

            self.execute_export(
                export_callback=corrupted_export
            )

        self.assertFalse(self.output.exists())

        self.assert_no_staging()


    def test_report_failure_rollback(self):
        """Annuler la publication si le rapport echoue."""

        with patch.object(
            exporter,
            "write_verified_dataset_report",
            side_effect=RuntimeError(
                "Simulated report failure."
            ),
        ):

            with self.assertRaises(RuntimeError):

                self.execute_export()

        self.assertFalse(self.output.exists())

        self.assert_no_staging()


    def test_invalid_registry_rollback(self):
        """Refuser un candidat rattache a un run inconnu."""

        def invalid_export(**kwargs):

            row = self.export_fixture_example(
                **kwargs
            )

            row["mining_report_sha256"] = "9" * 64

            return row

        with self.assertRaises(ValueError):

            self.execute_export(
                export_callback=invalid_export
            )

        self.assertFalse(self.output.exists())

        self.assert_no_staging()


    def test_empty_multirun_export(self):
        """Conserver la provenance des runs sans observation."""

        report = self.execute_export(
            items=[]
        )

        self.assertEqual(
            report["export_status"],
            "empty",
        )

        self.assertEqual(
            report["total_examples"],
            0,
        )

        self.assertEqual(
            report["source_run_count"],
            2,
        )

        self.assertEqual(
            report["examples_by_run"],
            {
                run_id: 0
                for run_id in self.registry
            },
        )

        dataset = load_verified_dataset(
            dataset_root=self.output
        )

        self.assertTrue(dataset.train.empty)
        self.assertTrue(dataset.val.empty)

        self.assert_no_staging()


if __name__ == "__main__":
    unittest.main()
