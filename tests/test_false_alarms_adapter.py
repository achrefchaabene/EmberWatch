
"""Tests unitaires et d'intégration de l'adaptateur M4."""

import unittest
from pathlib import Path

import pandas as pd

from src.false_alarms.adapter import create_candidate
from src.false_alarms.contract import (
    DatasetSplit,
    NegativeCategory,
    ReviewStatus,
)


class TestFalseAlarmsAdapter(unittest.TestCase):
    """Vérifier la conversion des données M1/M2 vers M4."""

    def setUp(self):
        # Métadonnées synthétiques respectant le format M1.
        self.row = {
            "sequence_id": "20160604_FIRE_rm-n-mobo-c",
            "image_path": "example.jpg",
            "relative_seconds": -2400,
            "split": "train",
            "width": 2048,
            "height": 1536,
        }

        # Détection synthétique respectant le contrat M2.
        self.detection = {
            "box": [10.0, 20.0, 100.0, 150.0],
            "confidence": 0.75,
            "label": "smoke",
        }

        self.model_version = "yolo-smoke@test"

    def create(self):
        # Centraliser la création du candidat.
        return create_candidate(
            self.row,
            self.detection,
            self.model_version,
        )

    def test_valid_candidate(self):
        # Vérifier la conservation des métadonnées.
        candidate = self.create()

        self.assertEqual(
            candidate.sequence_id,
            self.row["sequence_id"],
        )
        self.assertEqual(
            candidate.image_path,
            self.row["image_path"],
        )
        self.assertEqual(candidate.relative_seconds, -2400)
        self.assertEqual(candidate.split, DatasetSplit.TRAIN)
        self.assertEqual(candidate.confidence, 0.75)
        self.assertEqual(
            candidate.box,
            tuple(self.detection["box"]),
        )
        self.assertEqual(
            candidate.model_version,
            self.model_version,
        )

    def test_unknown_pending(self):
        # Ne jamais attribuer automatiquement un label.
        candidate = self.create()

        self.assertEqual(
            candidate.category,
            NegativeCategory.UNKNOWN,
        )
        self.assertEqual(
            candidate.review_status,
            ReviewStatus.PENDING,
        )
        self.assertFalse(candidate.is_hard_negative)
        self.assertFalse(candidate.eligible_for_training)

    def test_validation_allowed(self):
        # Autoriser la construction des candidats de validation.
        self.row["split"] = "val"

        candidate = self.create()

        self.assertEqual(candidate.split, DatasetSplit.VAL)
        self.assertFalse(candidate.eligible_for_training)

    def test_test_split_forbidden(self):
        # Interdire le mining sur le jeu de test.
        self.row["split"] = "test"

        with self.assertRaises(ValueError):
            self.create()

    def test_invalid_split(self):
        # Rejeter une partition inconnue.
        self.row["split"] = "invalid"

        with self.assertRaises(ValueError):
            self.create()

    def test_missing_manifest_field(self):
        # Vérifier chaque champ obligatoire du manifest.
        for field in tuple(self.row):
            with self.subTest(field=field):
                value = self.row.pop(field)

                try:
                    with self.assertRaises(ValueError):
                        self.create()
                finally:
                    self.row[field] = value

    def test_missing_detection_field(self):
        # Rejeter une détection incomplète.
        for field in ("box", "confidence"):
            with self.subTest(field=field):
                value = self.detection.pop(field)

                try:
                    with self.assertRaises(ValueError):
                        self.create()
                finally:
                    self.detection[field] = value

    def test_unsupported_label(self):
        # Accepter uniquement les détections de fumée.
        self.detection["label"] = "fire"

        with self.assertRaises(ValueError):
            self.create()

    def test_box_outside_width(self):
        # Rejeter une box dépassant la largeur originale.
        self.detection["box"] = [10, 20, 3000, 150]

        with self.assertRaises(ValueError):
            self.create()

    def test_box_outside_height(self):
        # Rejeter une box dépassant la hauteur originale.
        self.detection["box"] = [10, 20, 100, 2000]

        with self.assertRaises(ValueError):
            self.create()

    def test_invalid_dimensions(self):
        # Rejeter les dimensions non conformes.
        for field in ("width", "height"):
            original = self.row[field]

            for value in (0, -1, 10.5, True, "2048"):
                with self.subTest(field=field, value=value):
                    self.row[field] = value

                    with self.assertRaises(ValueError):
                        self.create()

            self.row[field] = original

    def test_invalid_offset(self):
        # Rejeter les offsets non entiers.
        for value in (1.5, True, "-60"):
            with self.subTest(value=value):
                self.row["relative_seconds"] = value

                with self.assertRaises(ValueError):
                    self.create()

    def test_invalid_box_format(self):
        # Rejeter une box qui n'est ni une liste ni un tuple.
        self.detection["box"] = "10,20,100,150"

        with self.assertRaises(ValueError):
            self.create()

    def test_invalid_confidence(self):
        # Vérifier la transmission des validations du contrat.
        self.detection["confidence"] = 1.5

        with self.assertRaises(ValueError):
            self.create()

    def test_box_on_image_boundary(self):
        # Accepter une box couvrant exactement toute l'image.
        self.detection["box"] = [0, 0, 2048, 1536]

        candidate = self.create()

        self.assertEqual(
            candidate.box,
            (0, 0, 2048, 1536),
        )

    def test_positive_offset_remains_unknown(self):
        # Un offset positif ne constitue pas un label vérifié.
        self.row["relative_seconds"] = 60

        candidate = self.create()

        self.assertEqual(
            candidate.category,
            NegativeCategory.UNKNOWN,
        )
        self.assertFalse(candidate.eligible_for_training)


class TestRealManifestIntegration(unittest.TestCase):
    """Vérifier la compatibilité avec le manifest local M1."""

    def test_real_manifest(self):
        # Charger le manifest temporel réel sans le modifier.
        path = Path(
            "data/processed/figlib/temporal_split_v2/"
            "dataset_manifest_temporal.csv"
        )

        # Ignorer ce test si les données locales sont absentes.
        if not path.is_file():
            self.skipTest("Local M1 manifest unavailable")

        manifest = pd.read_csv(path)

        # Utiliser uniquement les images train et validation.
        eligible = manifest[
            manifest["split"].isin(["train", "val"])
        ]

        self.assertGreater(len(eligible), 0)

        count = 0

        # Tester toutes les lignes locales éligibles.
        for row in eligible.to_dict(orient="records"):

            # Construire une détection synthétique valide.
            detection = {
                "box": [
                    0.0,
                    0.0,
                    row["width"] / 2,
                    row["height"] / 2,
                ],
                "confidence": 0.75,
                "label": "smoke",
            }

            candidate = create_candidate(
                row,
                detection,
                "yolo-smoke@synthetic-test",
            )

            self.assertEqual(
                candidate.image_path,
                row["image_path"],
            )
            self.assertEqual(
                candidate.sequence_id,
                row["sequence_id"],
            )
            self.assertEqual(
                candidate.relative_seconds,
                row["relative_seconds"],
            )
            self.assertEqual(
                candidate.split.value,
                row["split"],
            )
            self.assertEqual(
                candidate.category,
                NegativeCategory.UNKNOWN,
            )
            self.assertFalse(candidate.eligible_for_training)

            count += 1

        self.assertEqual(count, len(eligible))

        print(
            f"\nREAL MANIFEST INTEGRATION: "
            f"{count} images validated"
        )


if __name__ == "__main__":
    unittest.main()
