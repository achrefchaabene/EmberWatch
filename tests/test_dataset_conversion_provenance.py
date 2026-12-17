"""Tests de securite de la provenance de conversion M4."""

import unittest
from copy import deepcopy

from src.false_alarms.data_science.dataset_loader import (
    validate_conversion_provenance,
)


class TestConversionProvenance(unittest.TestCase):
    """Verifier le contrat de provenance du Dataset Loader."""

    def setUp(self):
        """Preparer les rapports artificiels de test."""

        self.m2 = {
            "source_run": {
                "prediction_source": "m2",
                "conversion_report_sha256": "a" * 64,
            },
            "conversion_binding_verified": True,
            "total_examples": 4,
        }

        self.synthetic = {
            "source_run": {
                "prediction_source": "synthetic",
                "conversion_report_sha256": None,
            },
            "conversion_binding_verified": False,
            "total_examples": 0,
        }

    def test_valid_m2(self):
        """Accepter une provenance M2 conforme."""
        validate_conversion_provenance(self.m2)

    def test_missing_conversion_hash(self):
        """Refuser une empreinte absente."""
        del self.m2["source_run"]["conversion_report_sha256"]

        with self.assertRaises(ValueError):
            validate_conversion_provenance(self.m2)

    def test_null_conversion_hash(self):
        """Refuser une empreinte nulle."""
        self.m2["source_run"]["conversion_report_sha256"] = None

        with self.assertRaises(ValueError):
            validate_conversion_provenance(self.m2)

    def test_invalid_hash_length(self):
        """Refuser une empreinte trop courte."""
        self.m2["source_run"]["conversion_report_sha256"] = (
            "a" * 63
        )

        with self.assertRaises(ValueError):
            validate_conversion_provenance(self.m2)

    def test_invalid_hash_characters(self):
        """Refuser une empreinte non hexadecimale."""
        self.m2["source_run"]["conversion_report_sha256"] = (
            "z" * 64
        )

        with self.assertRaises(ValueError):
            validate_conversion_provenance(self.m2)

    def test_unverified_binding(self):
        """Refuser une liaison non verifiee."""
        self.m2["conversion_binding_verified"] = False

        with self.assertRaises(ValueError):
            validate_conversion_provenance(self.m2)

    def test_missing_binding(self):
        """Refuser une liaison absente."""
        del self.m2["conversion_binding_verified"]

        with self.assertRaises(ValueError):
            validate_conversion_provenance(self.m2)

    def test_integer_binding(self):
        """Refuser un entier a la place du booleen."""
        self.m2["conversion_binding_verified"] = 1

        with self.assertRaises(ValueError):
            validate_conversion_provenance(self.m2)

    def test_string_binding(self):
        """Refuser une chaine a la place du booleen."""
        self.m2["conversion_binding_verified"] = "true"

        with self.assertRaises(ValueError):
            validate_conversion_provenance(self.m2)

    def test_valid_empty_synthetic(self):
        """Accepter un export synthetique vide."""
        validate_conversion_provenance(self.synthetic)

    def test_synthetic_with_conversion_hash(self):
        """Refuser une conversion M2 sur un export synthetique."""
        self.synthetic["source_run"]["conversion_report_sha256"] = (
            "b" * 64
        )

        with self.assertRaises(ValueError):
            validate_conversion_provenance(self.synthetic)

    def test_synthetic_verified_binding(self):
        """Refuser une liaison synthetique declaree verifiee."""
        self.synthetic["conversion_binding_verified"] = True

        with self.assertRaises(ValueError):
            validate_conversion_provenance(self.synthetic)

    def test_nonempty_synthetic(self):
        """Refuser un dataset synthetique non vide."""
        self.synthetic["total_examples"] = 1

        with self.assertRaises(ValueError):
            validate_conversion_provenance(self.synthetic)

    def test_unknown_prediction_source(self):
        """Refuser une source de prediction inconnue."""
        self.m2["source_run"]["prediction_source"] = "unknown"

        with self.assertRaises(ValueError):
            validate_conversion_provenance(self.m2)

    def test_invalid_source_run(self):
        """Refuser un objet source_run invalide."""
        self.m2["source_run"] = []

        with self.assertRaises(ValueError):
            validate_conversion_provenance(self.m2)

    def test_report_preserved(self):
        """Verifier que le rapport reste inchange."""
        original = deepcopy(self.m2)

        validate_conversion_provenance(self.m2)

        self.assertEqual(original, self.m2)


if __name__ == "__main__":
    unittest.main()
