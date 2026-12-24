"""Tests du contrat de provenance des datasets multirun."""

import unittest
from copy import deepcopy

from src.false_alarms.data_science.multirun_validation import (
    validate_mining_confidence,
    validate_multirun_registry,
    resolve_multirun_row_source,
)


# =========================================================
# 1. Fixtures artificielles TRAIN et VAL
# =========================================================

class TestMultirunValidation(unittest.TestCase):

    def setUp(self):
        """Construire un registre artificiel reproductible."""

        self.train_id = "a" * 64
        self.val_id = "b" * 64

        self.train_session = "sess_" + "a" * 32
        self.val_session = "sess_" + "b" * 32

        self.train = {
            "prediction_source": "m2",
            "model_version": "m2-test-v1",
            "model_sha256": "c" * 64,
            "min_confidence": 0.1,
            "evidence_sha256": "d" * 64,
            "split": "train",
            "mining_report_sha256": self.train_id,
            "manifest_sha256": "e" * 64,
            "predictions_sha256": "f" * 64,
            "conversion_report_sha256": "1" * 64,
            "conversion_binding_verified": True,
            "requested_session_ids": [
                self.train_session
            ],
        }

        self.val = deepcopy(self.train)

        self.val.update({
            "split": "val",
            "mining_report_sha256": self.val_id,
            "manifest_sha256": "2" * 64,
            "predictions_sha256": "3" * 64,
            "conversion_report_sha256": "4" * 64,
            "requested_session_ids": [
                self.val_session
            ],
        })

        self.report = {
            "dataset_version": "2.0",
            "manifest_schema_version": "1.0",
            "provenance_mode": "multirun",
            "conversion_binding_verified": True,
            "model_weights_independently_verified": False,
            "source_runs": {
                self.train_id: self.train,
                self.val_id: self.val,
            },
            "source_run_count": 2,
            "requested_session_ids": [
                self.train_session,
                self.val_session,
            ],
            "examples_by_run": {
                self.train_id: 2,
                self.val_id: 2,
            },
            "total_examples": 4,
        }

        self.row = {
            "prediction_source": "m2",
            "model_version": self.train["model_version"],
            "mining_report_sha256": self.train_id,
            "manifest_sha256": self.train["manifest_sha256"],
            "predictions_sha256": self.train["predictions_sha256"],
            "session_id": self.train_session,
            "split": "train",
            "confidence": 0.5,
        }

    def assert_invalid_registry(self):
        """Verifier le rejet du registre modifie."""

        with self.assertRaises(ValueError):
            validate_multirun_registry(self.report)


    # =====================================================
    # 2. Validation du registre
    # =====================================================

    def test_valid_registry(self):
        """Accepter deux runs compatibles."""

        registry = validate_multirun_registry(
            self.report
        )

        self.assertEqual(len(registry), 2)

    def test_report_preserved(self):
        """Ne pas modifier le rapport pendant la validation."""

        original = deepcopy(self.report)

        validate_multirun_registry(self.report)

        self.assertEqual(original, self.report)

    def test_invalid_report_version(self):
        self.report["dataset_version"] = "3.0"
        self.assert_invalid_registry()

    def test_invalid_manifest_version(self):
        self.report["manifest_schema_version"] = "2.0"
        self.assert_invalid_registry()

    def test_invalid_provenance_mode(self):
        self.report["provenance_mode"] = "monorun"
        self.assert_invalid_registry()

    def test_conflicting_monorun_field(self):
        self.report["source_run"] = self.train
        self.assert_invalid_registry()

    def test_unverified_global_binding(self):
        self.report["conversion_binding_verified"] = False
        self.assert_invalid_registry()

    def test_unverified_independent_model_claim(self):
        self.report[
            "model_weights_independently_verified"
        ] = True

        self.assert_invalid_registry()

    def test_missing_source_run(self):
        del self.report["source_runs"][self.val_id]
        self.assert_invalid_registry()

    def test_invalid_run_count(self):
        self.report["source_run_count"] = 3
        self.assert_invalid_registry()

    def test_conflicting_run_identifier(self):
        self.val["mining_report_sha256"] = "9" * 64
        self.assert_invalid_registry()

    def test_missing_conversion_hash(self):
        del self.val["conversion_report_sha256"]
        self.assert_invalid_registry()

    def test_invalid_conversion_hash(self):
        self.val["conversion_report_sha256"] = "invalid"
        self.assert_invalid_registry()

    def test_duplicate_conversion_hash(self):
        self.val["conversion_report_sha256"] = (
            self.train["conversion_report_sha256"]
        )

        self.assert_invalid_registry()

    def test_synthetic_source_rejected(self):
        self.val["prediction_source"] = "synthetic"
        self.assert_invalid_registry()

    def test_test_partition_rejected(self):
        self.val["split"] = "test"
        self.assert_invalid_registry()

    def test_missing_validation_partition(self):
        self.val["split"] = "train"
        self.assert_invalid_registry()

    def test_incompatible_model_version(self):
        self.val["model_version"] = "m2-test-v2"
        self.assert_invalid_registry()

    def test_incompatible_model_hash(self):
        self.val["model_sha256"] = "8" * 64
        self.assert_invalid_registry()

    def test_unverified_source_binding(self):
        self.val["conversion_binding_verified"] = False
        self.assert_invalid_registry()

    def test_missing_mining_threshold(self):
        del self.val["min_confidence"]
        self.assert_invalid_registry()

    def test_incompatible_mining_threshold(self):
        self.val["min_confidence"] = 0.2
        self.assert_invalid_registry()

    def test_boolean_mining_threshold(self):
        self.val["min_confidence"] = True
        self.assert_invalid_registry()

    def test_nan_mining_threshold(self):
        self.val["min_confidence"] = float("nan")
        self.assert_invalid_registry()

    def test_duplicate_session_across_runs(self):
        self.val["requested_session_ids"] = [
            self.train_session
        ]

        self.assert_invalid_registry()

    def test_missing_global_session(self):
        self.report["requested_session_ids"].pop()
        self.assert_invalid_registry()

    def test_invalid_session_identifier(self):
        self.val["requested_session_ids"] = ["invalid"]
        self.assert_invalid_registry()

    def test_negative_example_count(self):
        self.report["examples_by_run"][self.val_id] = -1
        self.assert_invalid_registry()

    def test_boolean_example_count(self):
        self.report["examples_by_run"][self.val_id] = True
        self.assert_invalid_registry()

    def test_incorrect_total_example_count(self):
        self.report["total_examples"] = 5
        self.assert_invalid_registry()


    # =====================================================
    # 3. Validation individuelle des observations
    # =====================================================

    def test_valid_row_source(self):
        """Retrouver la provenance TRAIN exacte."""

        metadata = resolve_multirun_row_source(
            self.row,
            self.report,
        )

        self.assertEqual(metadata, self.train)

    def test_unknown_row_run(self):
        self.row["mining_report_sha256"] = "7" * 64

        with self.assertRaises(ValueError):
            resolve_multirun_row_source(
                self.row,
                self.report,
            )

    def test_wrong_row_partition(self):
        self.row["split"] = "val"

        with self.assertRaises(ValueError):
            resolve_multirun_row_source(
                self.row,
                self.report,
            )

    def test_wrong_row_session(self):
        self.row["session_id"] = self.val_session

        with self.assertRaises(ValueError):
            resolve_multirun_row_source(
                self.row,
                self.report,
            )

    def test_wrong_row_manifest_hash(self):
        self.row["manifest_sha256"] = "6" * 64

        with self.assertRaises(ValueError):
            resolve_multirun_row_source(
                self.row,
                self.report,
            )

    def test_confidence_below_threshold(self):
        self.row["confidence"] = 0.05

        with self.assertRaises(ValueError):
            resolve_multirun_row_source(
                self.row,
                self.report,
            )

    def test_confidence_equal_threshold(self):
        self.row["confidence"] = 0.1

        metadata = resolve_multirun_row_source(
            self.row,
            self.report,
        )

        self.assertEqual(metadata, self.train)

    def test_invalid_row_confidence(self):
        self.row["confidence"] = float("inf")

        with self.assertRaises(ValueError):
            resolve_multirun_row_source(
                self.row,
                self.report,
            )


    # =====================================================
    # 4. Validation numerique des seuils
    # =====================================================

    def test_valid_confidence_values(self):

        for value in (0, 0.1, 0.38, 0.5, 1):

            with self.subTest(value=value):

                self.assertEqual(
                    validate_mining_confidence(value),
                    value,
                )

    def test_invalid_confidence_values(self):

        for value in (
            True,
            False,
            None,
            "0.1",
            -0.1,
            1.1,
            float("nan"),
            float("inf"),
            float("-inf"),
        ):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):
                    validate_mining_confidence(value)


if __name__ == "__main__":
    unittest.main()
