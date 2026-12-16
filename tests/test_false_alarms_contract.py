
"""Tests unitaires du contrat de données M4."""

import unittest
from dataclasses import replace

from src.false_alarms.contract import (
    DatasetSplit,
    HardNegativeCandidate,
    NegativeCategory,
    ReviewStatus,
)


class TestFalseAlarmsContract(unittest.TestCase):
    """Vérifier la validité et la cohérence des candidats M4."""

    def setUp(self):
        # Créer un candidat synthétique pour les tests.
        self.candidate = HardNegativeCandidate(
            sequence_id="20210113_Borderfire_pi-s-mobo-c",
            image_path="data/raw/figlib/example.jpg",
            relative_seconds=-60,
            split=DatasetSplit.TRAIN,
            box=(10.0, 20.0, 100.0, 150.0),
            confidence=0.75,
            model_version="yolo-smoke@test",
        )

    def test_default_category(self):
        # Un candidat non vérifié doit rester inconnu.
        self.assertEqual(
            self.candidate.category,
            NegativeCategory.UNKNOWN,
        )

    def test_default_review_status(self):
        # La validation humaine est obligatoire.
        self.assertEqual(
            self.candidate.review_status,
            ReviewStatus.PENDING,
        )

    def test_pending_not_negative(self):
        # Un offset négatif ne prouve pas l'absence de fumée.
        self.assertFalse(self.candidate.is_hard_negative)

    def test_pending_not_trainable(self):
        # Exclure les candidats non vérifiés de l'entraînement.
        self.assertFalse(self.candidate.eligible_for_training)

    def test_verified_hard_negative(self):
        # Vérifier un faux positif de type nuage.
        candidate = replace(
            self.candidate,
            category=NegativeCategory.CLOUD,
            review_status=ReviewStatus.VERIFIED,
            annotation_source="manual_review",
        )

        self.assertTrue(candidate.is_hard_negative)
        self.assertTrue(candidate.eligible_for_training)

    def test_verified_smoke(self):
        # Une véritable fumée est un exemple positif.
        candidate = replace(
            self.candidate,
            category=NegativeCategory.SMOKE,
            review_status=ReviewStatus.VERIFIED,
            annotation_source="manual_review",
        )

        self.assertFalse(candidate.is_hard_negative)
        self.assertTrue(candidate.eligible_for_training)

    def test_validation_excluded_from_training(self):
        # La validation ne doit jamais servir à l'entraînement.
        candidate = replace(
            self.candidate,
            split=DatasetSplit.VAL,
            category=NegativeCategory.FOG,
            review_status=ReviewStatus.VERIFIED,
            annotation_source="manual_review",
        )

        self.assertFalse(candidate.eligible_for_training)

    def test_test_split_excluded_from_training(self):
        # Protéger le jeu de test final.
        candidate = replace(
            self.candidate,
            split=DatasetSplit.TEST,
            category=NegativeCategory.DUST,
            review_status=ReviewStatus.VERIFIED,
            annotation_source="manual_review",
        )

        self.assertFalse(candidate.eligible_for_training)

    def test_ambiguous_excluded(self):
        # Exclure les annotations ambiguës.
        candidate = replace(
            self.candidate,
            category=NegativeCategory.HAZE,
            review_status=ReviewStatus.AMBIGUOUS,
        )

        self.assertFalse(candidate.is_hard_negative)
        self.assertFalse(candidate.eligible_for_training)

    def test_invalid_confidence(self):
        # Rejeter les scores invalides ou non finis.
        for score in (-0.1, 1.1, float("nan"), float("inf"), True):
            with self.subTest(score=score):
                with self.assertRaises(ValueError):
                    replace(self.candidate, confidence=score)

    def test_invalid_box(self):
        # Rejeter les coordonnées et géométries invalides.
        boxes = [
            (10, 20, 5, 100),
            (10, 20, 10, 100),
            (-10, 20, 100, 150),
            (10, 20, 100),
            (10, 20, float("nan"), 150),
        ]

        for box in boxes:
            with self.subTest(box=box):
                with self.assertRaises(ValueError):
                    replace(self.candidate, box=box)

    def test_verified_unknown_rejected(self):
        # Une catégorie inconnue ne peut pas être vérifiée.
        with self.assertRaises(ValueError):
            replace(
                self.candidate,
                review_status=ReviewStatus.VERIFIED,
                annotation_source="manual_review",
            )

    def test_missing_annotation_source(self):
        # Toute annotation vérifiée doit avoir une provenance.
        with self.assertRaises(ValueError):
            replace(
                self.candidate,
                category=NegativeCategory.STEAM,
                review_status=ReviewStatus.VERIFIED,
            )

    def test_invalid_split(self):
        # Rejeter une partition non conforme au contrat.
        with self.assertRaises(ValueError):
            replace(self.candidate, split="invalid")

    def test_invalid_offset(self):
        # L'offset temporel doit être un entier.
        with self.assertRaises(ValueError):
            replace(self.candidate, relative_seconds=1.5)

    def test_empty_sequence_id(self):
        # L'identifiant de séquence est obligatoire.
        with self.assertRaises(ValueError):
            replace(self.candidate, sequence_id="")

    def test_invalid_schema_version(self):
        # Rejeter les versions non prises en charge.
        with self.assertRaises(ValueError):
            replace(self.candidate, schema_version="2.0")


if __name__ == "__main__":
    unittest.main()
