"""Tests d'integration du rapport V2 et du Dataset Loader."""

import json
import unittest

from copy import deepcopy
from pathlib import Path

import test_dataset_loader as fixtures

from src.false_alarms.data_science.dataset_loader import (
    load_verified_dataset,
    load_dataset_report,
    validate_conversion_provenance,
    resolve_dataset_prediction_source,
)

from src.false_alarms.data_science.multirun_validation import (
    validate_multirun_registry,
    validate_multirun_dataset_provenance,
)

from src.false_alarms.multirun_dataset import (
    build_multirun_dataset_report,
    validate_multirun_export_rows,
)

from src.false_alarms.contract import DatasetSplit


# =========================================================
# 1. Construction des donnees de test
# =========================================================

class TestMultirunIntegration(unittest.TestCase):
    """Verifier la compatibilite physique des exports V1/V2."""

    def setUp(self):
        """Reutiliser les images et annotations temporaires."""

        self.fixture = fixtures.TestDatasetLoader(
            "test_complete_dataset_loading"
        )

        self.addCleanup(self.fixture.doCleanups)

        self.fixture.setUp()

        # Construire le dataset monorun de reference.
        self.fixture.create_balanced_dataset()

        # Retrouver son repertoire sans supposer son nom.
        report = self.fixture.read_report()

        roots = set()

        for value in vars(self.fixture).values():

            if not isinstance(value, (str, Path)):
                continue

            try:

                candidate = Path(value)

                if candidate.is_dir():

                    report_path = (
                        candidate / "dataset_report.json"
                    )

                    if report_path.is_file():

                        content = json.loads(
                            report_path.read_text(
                                encoding="utf-8"
                            )
                        )

                        if content == report:

                            roots.add(candidate.resolve())

            except (OSError, ValueError):
                continue

        if len(roots) != 1:

            raise RuntimeError(
                "Cannot uniquely identify fixture dataset."
            )

        self.root = roots.pop()

        self.original_report = deepcopy(report)

        self.dataset = load_verified_dataset(
            dataset_root=self.root
        )

        self.train_rows = self.dataset.train.to_dict(
            orient="records"
        )

        self.val_rows = self.dataset.val.to_dict(
            orient="records"
        )

        self.assertTrue(self.train_rows)
        self.assertTrue(self.val_rows)

        # Creer deux provenances distinctes de test.
        self.registry = {}

        original = report["source_run"]

        for split, rows, digit in (
            ("train", self.train_rows, "a"),
            ("val", self.val_rows, "b"),
        ):

            run_id = digit * 64

            metadata = deepcopy(original)

            metadata.update({
                "prediction_source": "m2",
                "split": split,
                "model_sha256": "c" * 64,
                "evidence_sha256": "d" * 64,
                "min_confidence": 0.0,
                "mining_report_sha256": run_id,
                "manifest_sha256": digit * 63 + "1",
                "predictions_sha256": digit * 63 + "2",
                "conversion_report_sha256": digit * 63 + "3",
                "conversion_binding_verified": True,
                "requested_session_ids": sorted({
                    row["session_id"]
                    for row in rows
                }),
            })

            self.registry[run_id] = metadata

            # Modifier uniquement les metadonnees
            # artificielles dans la fixture temporaire.
            for row in rows:

                for field in (
                    "mining_report_sha256",
                    "manifest_sha256",
                    "predictions_sha256",
                ):

                    row[field] = metadata[field]

        self.rows = (
            self.train_rows + self.val_rows
        )

    def build_report(self):
        """Generer un rapport V2 depuis les observations."""

        return build_multirun_dataset_report(
            train_rows=self.train_rows,
            val_rows=self.val_rows,
            registry=self.registry,
            output_dir=self.root,
        )

    def publish_fixture_v2(self):
        """Publier les manifestes V2 dans la fixture isolee."""

        from src.false_alarms.verified_dataset import (
            write_verified_manifest,
        )

        # Retirer uniquement les manifestes temporaires
        # appartenant a cette fixture.
        for name in self.original_report["manifest_hashes"]:

            manifest = self.root / name

            self.assertEqual(
                manifest.resolve().parent,
                self.root,
            )

            manifest.unlink()

        write_verified_manifest(
            rows=self.train_rows,
            split=DatasetSplit.TRAIN,
            output_dir=self.root,
        )

        write_verified_manifest(
            rows=self.val_rows,
            split=DatasetSplit.VAL,
            output_dir=self.root,
        )

        report = self.build_report()

        self.fixture.write_report(report)

        return report


    # =====================================================
    # 2. Tests des rapports et observations
    # =====================================================

    def test_build_multirun_report(self):
        """Construire un rapport V2 coherent."""

        report = self.build_report()

        self.assertEqual(
            report["dataset_version"],
            "2.0",
        )

        self.assertEqual(
            report["manifest_schema_version"],
            "1.0",
        )

        self.assertEqual(
            report["source_run_count"],
            2,
        )

        self.assertNotIn(
            "source_run",
            report,
        )

        self.assertEqual(
            report["total_examples"],
            len(self.rows),
        )

        validate_multirun_registry(report)

    def test_complete_provenance_validation(self):
        """Verifier les deux partitions et leurs provenances."""

        report = self.build_report()

        validate_multirun_dataset_provenance(
            self.rows,
            report,
        )

    def test_per_run_counts(self):
        """Recalculer les compteurs reels."""

        counts = validate_multirun_export_rows(
            self.train_rows,
            self.val_rows,
            self.registry,
        )

        self.assertEqual(
            counts["a" * 64],
            len(self.train_rows),
        )

        self.assertEqual(
            counts["b" * 64],
            len(self.val_rows),
        )

    def test_unknown_run_rejected(self):

        self.train_rows[0][
            "mining_report_sha256"
        ] = "9" * 64

        with self.assertRaises(ValueError):

            self.build_report()

    def test_duplicate_candidate_rejected(self):

        self.train_rows.append(
            deepcopy(self.train_rows[0])
        )

        with self.assertRaises(ValueError):

            self.build_report()

    def test_duplicate_annotation_rejected(self):

        self.val_rows[0]["annotation_id"] = (
            self.train_rows[0]["annotation_id"]
        )

        with self.assertRaises(ValueError):

            self.build_report()

    def test_cross_split_image_rejected(self):

        self.val_rows[0]["image_sha256"] = (
            self.train_rows[0]["image_sha256"]
        )

        with self.assertRaises(ValueError):

            self.build_report()

    def test_cross_split_crop_rejected(self):

        self.val_rows[0]["context_sha256"] = (
            self.train_rows[0]["roi_sha256"]
        )

        with self.assertRaises(ValueError):

            self.build_report()

    def test_invalid_session_rejected(self):

        self.train_rows[0]["session_id"] = (
            "sess_" + "9" * 32
        )

        with self.assertRaises(ValueError):

            self.build_report()

    def test_unverified_annotation_rejected(self):

        self.train_rows[0]["review_status"] = (
            "ambiguous"
        )

        with self.assertRaises(ValueError):

            self.build_report()

    def test_below_threshold_rejected(self):

        self.registry["a" * 64][
            "min_confidence"
        ] = 0.9

        self.train_rows[0]["confidence"] = 0.1

        with self.assertRaises(ValueError):

            self.build_report()


    # =====================================================
    # 3. Tests du Dataset Loader V2
    # =====================================================

    def test_load_multirun_report(self):
        """Charger le rapport V2 en lecture seule."""

        self.publish_fixture_v2()

        report = load_dataset_report(
            self.root
        )

        self.assertEqual(
            report["dataset_version"],
            "2.0",
        )

        validate_conversion_provenance(report)

        self.assertEqual(
            resolve_dataset_prediction_source(report),
            "m2",
        )

    def test_load_complete_multirun_dataset(self):
        """Charger les deux manifestes physiques."""

        self.publish_fixture_v2()

        dataset = load_verified_dataset(
            dataset_root=self.root
        )

        self.assertEqual(
            len(dataset.train),
            len(self.train_rows),
        )

        self.assertEqual(
            len(dataset.val),
            len(self.val_rows),
        )

        self.assertEqual(
            dataset.report["dataset_version"],
            "2.0",
        )

    def test_monorun_compatibility_preserved(self):
        """Verifier que le format V1 fonctionne toujours."""

        dataset = load_verified_dataset(
            dataset_root=self.root
        )

        self.assertEqual(
            dataset.report["dataset_version"],
            "1.0",
        )

        self.assertEqual(
            resolve_dataset_prediction_source(
                dataset.report
            ),
            "m2",
        )

    def test_tampered_v2_registry_rejected(self):
        """Refuser une modification de provenance V2."""

        report = self.publish_fixture_v2()

        report["source_runs"]["b" * 64][
            "model_sha256"
        ] = "9" * 64

        self.fixture.write_report(report)

        with self.assertRaises(ValueError):

            load_verified_dataset(
                dataset_root=self.root
            )


if __name__ == "__main__":
    unittest.main()
