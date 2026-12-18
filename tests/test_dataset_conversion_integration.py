"""Tests d'integration de la provenance de conversion M4."""

import unittest
from copy import deepcopy

import test_dataset_loader as fixtures

from src.false_alarms.contract import DatasetSplit

from src.false_alarms.data_science.dataset_loader import (
    load_verified_dataset,
    load_candidate_images,
    assess_dataset_quality,
    require_training_readiness,
)


class TestConversionIntegration(unittest.TestCase):
    """Verifier les protections aux points d'entree du loader."""

    def setUp(self):
        """Construire un dataset artificiel temporaire."""

        self.fixture = fixtures.TestDatasetLoader(
            "test_complete_dataset_loading"
        )

        # Garantir le nettoyage des ressources temporaires.
        self.addCleanup(self.fixture.doCleanups)

        self.fixture.setUp()

        self.dataset = (
            self.fixture.create_balanced_dataset()
        )

        self.original_report = deepcopy(
            self.fixture.read_report()
        )

    def test_valid_dataset_loading(self):
        """Accepter une provenance de conversion conforme."""

        dataset = load_verified_dataset(
            self.fixture.output_dir
        )

        self.assertEqual(dataset.total_examples, 4)

        self.assertIs(
            dataset.report["conversion_binding_verified"],
            True,
        )

    def test_missing_hash_blocks_loading(self):
        """Refuser un export M2 sans empreinte de conversion."""

        report = deepcopy(self.original_report)

        del report["source_run"]["conversion_report_sha256"]

        self.fixture.write_report(report)

        with self.assertRaises(ValueError):
            load_verified_dataset(
                self.fixture.output_dir
            )

    def test_invalid_hash_blocks_loading(self):
        """Refuser une empreinte invalide."""

        report = deepcopy(self.original_report)

        report["source_run"][
            "conversion_report_sha256"
        ] = "invalid"

        self.fixture.write_report(report)

        with self.assertRaises(ValueError):
            load_verified_dataset(
                self.fixture.output_dir
            )

    def test_unverified_binding_blocks_loading(self):
        """Refuser une liaison non verifiee."""

        report = deepcopy(self.original_report)

        report["conversion_binding_verified"] = False

        self.fixture.write_report(report)

        with self.assertRaises(ValueError):
            load_verified_dataset(
                self.fixture.output_dir
            )

    def test_modified_binding_blocks_image_loading(self):
        """Bloquer les images si la provenance est modifiee."""

        candidate_id = self.dataset.train.iloc[0][
            "candidate_id"
        ]

        self.dataset.report[
            "conversion_binding_verified"
        ] = False

        with self.assertRaises(ValueError):
            load_candidate_images(
                dataset=self.dataset,
                candidate_id=candidate_id,
                split=DatasetSplit.TRAIN,
            )

    def test_modified_binding_blocks_training(self):
        """Bloquer le train si la provenance est invalide."""

        self.dataset.report[
            "conversion_binding_verified"
        ] = False

        quality = assess_dataset_quality(
            self.dataset
        )

        self.assertEqual(
            quality["status"],
            "BLOCKED",
        )

        self.assertFalse(
            quality["minimum_requirements_met"]
        )

        self.assertTrue(
            any(
                "Invalid conversion provenance" in item
                for item in quality["blockers"]
            )
        )

        with self.assertRaises(ValueError):
            require_training_readiness(
                self.dataset
            )


if __name__ == "__main__":
    unittest.main()
