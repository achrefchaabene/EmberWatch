
"""Tests unitaires et d'intégration du Hard Negative Mining M4."""

import json
import tempfile
import unittest

from copy import deepcopy
from pathlib import Path

import pandas as pd

from src.false_alarms.contract import (
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.hard_negative_mining import (
    build_manifest_index,
    expected_split,
    mine_candidates,
    mine_from_files,
    read_m2_predictions,
)


class TestHardNegativeMining(unittest.TestCase):
    """Vérifier la collecte et la cohérence des candidats M4."""

    def setUp(self):
        # Construire un manifest synthétique au format M1.
        self.manifest = pd.DataFrame([
            {
                "sequence_id": "20160604_FIRE_rm-n-mobo-c",
                "filename": "1465063200_-02400.jpg",
                "image_path": (
                    "20160604_FIRE_rm-n-mobo-c/"
                    "1465063200_-02400.jpg"
                ),
                "relative_seconds": -2400,
                "width": 2048,
                "height": 1536,
                "split": "train",
            },
            {
                "sequence_id": "20230101_FIRE_rm-n-mobo-c",
                "filename": "1672531200_+00060.jpg",
                "image_path": (
                    "20230101_FIRE_rm-n-mobo-c/"
                    "1672531200_+00060.jpg"
                ),
                "relative_seconds": 60,
                "width": 2048,
                "height": 1536,
                "split": "val",
            },
        ])

        # Reproduire exactement le format JSONL réel de M2.
        # Les détections utilisées ici restent synthétiques.
        self.predictions = [
            {
                "sequence": "20160604_FIRE_rm-n-mobo-c",
                "file": "1465063200_-02400.jpg",
                "offset": -2400,
                "smoke": False,
                "boxes": [
                    [10, 20, 100, 150, 0.80],
                    [200, 300, 400, 500, 0.30],
                ],
            },
            {
                "sequence": "20230101_FIRE_rm-n-mobo-c",
                "file": "1672531200_+00060.jpg",
                "offset": 60,
                "smoke": True,
                "boxes": [
                    [50, 60, 150, 200, 0.90],
                ],
            },
        ]

        self.model_version = "yolo-smoke@synthetic-test"

    def mine(self, threshold=0.0):
        """Centraliser l'exécution du pipeline de mining."""

        return mine_candidates(
            manifest=self.manifest,
            predictions=self.predictions,
            model_version=self.model_version,
            min_confidence=threshold,
        )

    # =====================================================
    # 1. Tests fonctionnels
    # =====================================================

    def test_complete_mining(self):
        # Vérifier la collecte et les statistiques globales.
        result = self.mine()

        self.assertEqual(len(result.candidates), 3)
        self.assertEqual(result.report.frames_seen, 2)
        self.assertEqual(result.report.frames_matched, 2)
        self.assertEqual(result.report.boxes_seen, 3)
        self.assertEqual(result.report.candidates_created, 3)
        self.assertEqual(result.report.train_candidates, 2)
        self.assertEqual(result.report.val_candidates, 1)
        self.assertEqual(result.report.pre_offset_candidates, 2)
        self.assertEqual(result.report.post_offset_candidates, 1)

    def test_candidate_identity(self):
        # Vérifier la conservation de l'identité M1.
        result = self.mine()
        candidate = result.candidates[0]

        self.assertEqual(
            candidate.sequence_id,
            self.manifest.iloc[0]["sequence_id"],
        )

        self.assertEqual(
            candidate.image_path,
            self.manifest.iloc[0]["image_path"],
        )

        self.assertEqual(candidate.relative_seconds, -2400)
        self.assertEqual(candidate.split.value, "train")
        self.assertEqual(candidate.box, (10, 20, 100, 150))
        self.assertEqual(candidate.confidence, 0.80)
        self.assertEqual(
            candidate.model_version,
            self.model_version,
        )

    def test_confidence_threshold(self):
        # Exclure les scores inférieurs au seuil demandé.
        result = self.mine(threshold=0.50)

        self.assertEqual(len(result.candidates), 2)
        self.assertEqual(result.report.boxes_below_threshold, 1)

    def test_threshold_boundary(self):
        # Conserver une détection égale au seuil.
        result = self.mine(threshold=0.80)

        self.assertEqual(len(result.candidates), 2)

    def test_unknown_pending_candidates(self):
        # Ne jamais transformer le proxy M2 en annotation M4.
        result = self.mine()

        for candidate in result.candidates:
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
            self.assertIsNone(candidate.annotation_source)

    def test_empty_boxes(self):
        # Accepter une image sans détection.
        self.predictions[0]["boxes"] = []

        result = self.mine()

        self.assertEqual(result.report.frames_without_boxes, 1)
        self.assertEqual(len(result.candidates), 1)

    def test_all_boxes_filtered(self):
        # Accepter un résultat sans candidat après filtrage.
        result = self.mine(threshold=1.0)

        self.assertEqual(len(result.candidates), 0)
        self.assertEqual(result.report.boxes_below_threshold, 3)

    def test_all_frames_without_boxes(self):
        # Accepter un export valide sans aucune détection.
        for record in self.predictions:
            record["boxes"] = []

        result = self.mine()

        self.assertEqual(len(result.candidates), 0)
        self.assertEqual(result.report.frames_seen, 2)
        self.assertEqual(result.report.frames_without_boxes, 2)
        self.assertEqual(result.report.boxes_seen, 0)

    def test_report_conservation(self):
        # Vérifier la conservation des détections et des splits.
        result = self.mine(threshold=0.50)
        report = result.report

        self.assertEqual(
            report.boxes_seen,
            report.boxes_below_threshold
            + report.candidates_created,
        )

        self.assertEqual(
            report.candidates_created,
            report.train_candidates
            + report.val_candidates,
        )

        self.assertEqual(
            report.candidates_created,
            report.pre_offset_candidates
            + report.post_offset_candidates,
        )

    # =====================================================
    # 2. Tests de jointure M1/M2
    # =====================================================

    def test_manifest_index(self):
        # Vérifier la construction de la clé de jointure.
        index = build_manifest_index(self.manifest)

        key = (
            "20160604_FIRE_rm-n-mobo-c",
            "1465063200_-02400.jpg",
        )

        self.assertEqual(len(index), 2)
        self.assertIn(key, index)
        self.assertEqual(index[key]["split"], "train")

    def test_duplicate_manifest_image(self):
        # Refuser une identité M1 ambiguë.
        self.manifest = pd.concat(
            [self.manifest, self.manifest.iloc[[0]]],
            ignore_index=True,
        )

        with self.assertRaises(ValueError):
            self.mine()

    def test_duplicate_prediction_frame(self):
        # Refuser une image M2 traitée deux fois.
        self.predictions.append(
            deepcopy(self.predictions[0])
        )

        with self.assertRaises(ValueError):
            self.mine()

    def test_duplicate_detection_box(self):
        # Refuser deux détections strictement identiques.
        self.predictions[0]["boxes"].append(
            deepcopy(self.predictions[0]["boxes"][0])
        )

        with self.assertRaises(ValueError):
            self.mine()

    def test_unknown_image(self):
        # Refuser une image absente du manifest M1.
        self.predictions[0]["file"] = "unknown.jpg"

        with self.assertRaises(ValueError):
            self.mine()

    def test_offset_mismatch(self):
        # Vérifier la cohérence temporelle M1/M2.
        self.predictions[0]["offset"] = -1200

        with self.assertRaises(ValueError):
            self.mine()

    def test_invalid_offset_type(self):
        # Refuser un offset qui n'est pas un entier.
        self.predictions[0]["offset"] = "-2400"

        with self.assertRaises(ValueError):
            self.mine()

    def test_invalid_smoke_proxy(self):
        # Refuser un proxy temporel incohérent.
        self.predictions[0]["smoke"] = True

        with self.assertRaises(ValueError):
            self.mine()

    def test_invalid_smoke_proxy_type(self):
        # Refuser un proxy qui n'est pas booléen.
        self.predictions[0]["smoke"] = "False"

        with self.assertRaises(ValueError):
            self.mine()

    def test_invalid_image_path(self):
        # Refuser un chemin incohérent avec l'identité M1.
        self.manifest.loc[0, "image_path"] = "../image.jpg"

        with self.assertRaises(ValueError):
            self.mine()

    def test_invalid_filename(self):
        # Refuser un chemin à la place du nom de fichier.
        self.predictions[0]["file"] = "../image.jpg"

        with self.assertRaises(ValueError):
            self.mine()

    # =====================================================
    # 3. Tests du protocole temporel et du data leakage
    # =====================================================

    def test_temporal_boundaries(self):
        # Vérifier les bornes du protocole temporel commun.
        periods = {
            2016: "train",
            2021: "train",
            2022: "val",
            2023: "val",
            2024: "test",
            2026: "test",
        }

        for year, split in periods.items():
            with self.subTest(year=year):
                sequence = f"{year}0101_FIRE_rm-n-mobo-c"

                self.assertEqual(
                    expected_split(sequence),
                    split,
                )

    def test_year_outside_protocol(self):
        # Refuser les années hors du protocole commun.
        for year in (2015, 2027):
            with self.subTest(year=year):
                with self.assertRaises(ValueError):
                    expected_split(
                        f"{year}0101_FIRE_rm-n-mobo-c"
                    )

    def test_inconsistent_manifest_split(self):
        # Refuser une séquence train déclarée en validation.
        self.manifest.loc[0, "split"] = "val"

        with self.assertRaises(ValueError):
            self.mine()

    def test_test_sequence_forbidden(self):
        # Interdire une prédiction appartenant au test.
        self.predictions[0]["sequence"] = (
            "20240101_FIRE_rm-n-mobo-c"
        )

        with self.assertRaisesRegex(
            ValueError,
            "Test sequence forbidden",
        ):
            self.mine()

    def test_test_sequence_without_boxes(self):
        # Interdire également le test sans détection.
        self.predictions[0]["sequence"] = (
            "20240101_FIRE_rm-n-mobo-c"
        )

        self.predictions[0]["boxes"] = []

        with self.assertRaisesRegex(
            ValueError,
            "Test sequence forbidden",
        ):
            self.mine()

    def test_test_frame_in_manifest(self):
        # Autoriser un manifest global contenant le test,
        # tant qu'aucune prédiction test n'est exploitée.
        test_row = {
            "sequence_id": "20240101_FIRE_rm-n-mobo-c",
            "filename": "1704067200_-00060.jpg",
            "image_path": (
                "20240101_FIRE_rm-n-mobo-c/"
                "1704067200_-00060.jpg"
            ),
            "relative_seconds": -60,
            "width": 2048,
            "height": 1536,
            "split": "test",
        }

        self.manifest = pd.concat(
            [self.manifest, pd.DataFrame([test_row])],
            ignore_index=True,
        )

        result = self.mine()

        self.assertEqual(len(result.candidates), 3)

        for candidate in result.candidates:
            self.assertNotEqual(candidate.split.value, "test")

        # Une prédiction test doit être rejetée,
        # même si son identité existe dans le manifest.
        self.predictions.append({
            "sequence": test_row["sequence_id"],
            "file": test_row["filename"],
            "offset": -60,
            "smoke": False,
            "boxes": [[10, 20, 100, 150, 0.80]],
        })

        with self.assertRaisesRegex(
            ValueError,
            "Test sequence forbidden",
        ):
            self.mine()

    # =====================================================
    # 4. Tests de validation des bounding boxes
    # =====================================================

    def test_invalid_boxes_collection(self):
        # Refuser une collection qui n'est pas une liste.
        self.predictions[0]["boxes"] = None

        with self.assertRaises(ValueError):
            self.mine()

    def test_invalid_box_format(self):
        # Refuser une box sans score de confiance.
        self.predictions[0]["boxes"] = [
            [10, 20, 100, 150]
        ]

        with self.assertRaises(ValueError):
            self.mine()

    def test_invalid_box_geometry(self):
        # Refuser une box dont les coordonnées sont inversées.
        self.predictions[0]["boxes"] = [
            [100, 20, 10, 150, 0.80]
        ]

        with self.assertRaises(ValueError):
            self.mine()

    def test_zero_area_box(self):
        # Refuser une box de surface nulle après arrondi.
        self.predictions[0]["boxes"] = [
            [10, 20, 10, 150, 0.80]
        ]

        with self.assertRaises(ValueError):
            self.mine()

    def test_box_outside_image(self):
        # Refuser une box dépassant les dimensions M1.
        self.predictions[0]["boxes"] = [
            [10, 20, 3000, 150, 0.80]
        ]

        with self.assertRaises(ValueError):
            self.mine()

    def test_invalid_box_below_threshold(self):
        # Valider la géométrie même sous le seuil demandé.
        self.predictions[0]["boxes"] = [
            [100, 20, 10, 150, 0.01]
        ]

        with self.assertRaises(ValueError):
            self.mine(threshold=0.50)

    def test_invalid_confidence(self):
        # Refuser les scores non conformes.
        for confidence in (
            -0.1,
            1.5,
            True,
            float("nan"),
            float("inf"),
        ):
            with self.subTest(confidence=confidence):
                self.predictions[0]["boxes"][0][4] = confidence

                with self.assertRaises(ValueError):
                    self.mine()

    def test_invalid_threshold(self):
        # Vérifier les seuils non conformes.
        for threshold in (
            -0.1,
            1.1,
            True,
            float("nan"),
            float("inf"),
        ):
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    self.mine(threshold=threshold)

    # =====================================================
    # 5. Tests des entrées et de leur conservation
    # =====================================================

    def test_missing_prediction_field(self):
        # Vérifier la présence des champs obligatoires M2.
        for name in (
            "sequence",
            "file",
            "offset",
            "smoke",
            "boxes",
        ):
            with self.subTest(field=name):
                value = self.predictions[0].pop(name)

                try:
                    with self.assertRaises(ValueError):
                        self.mine()

                finally:
                    self.predictions[0][name] = value

    def test_missing_manifest_column(self):
        # Refuser un manifest incomplet.
        self.manifest = self.manifest.drop(columns=["width"])

        with self.assertRaises(ValueError):
            self.mine()

    def test_empty_manifest(self):
        # Refuser un manifest sans image.
        self.manifest = self.manifest.iloc[0:0]

        with self.assertRaises(ValueError):
            self.mine()

    def test_empty_predictions(self):
        # Refuser un export M2 entièrement vide.
        self.predictions = []

        with self.assertRaises(ValueError):
            self.mine()

    def test_invalid_model_version(self):
        # Exiger une version explicite du détecteur.
        self.model_version = ""

        with self.assertRaises(ValueError):
            self.mine()

    def test_input_preservation(self):
        # Vérifier que les entrées ne sont pas modifiées.
        original_manifest = self.manifest.copy(deep=True)
        original_predictions = deepcopy(self.predictions)

        self.mine()

        pd.testing.assert_frame_equal(
            self.manifest,
            original_manifest,
        )

        self.assertEqual(
            self.predictions,
            original_predictions,
        )

    # =====================================================
    # 6. Tests d'intégration CSV et JSONL
    # =====================================================

    def test_jsonl_integration(self):
        # Tester le pipeline complet depuis les fichiers.
        # Utiliser D: via le répertoire courant du projet.
        with tempfile.TemporaryDirectory(dir=".") as directory:
            root = Path(directory)

            manifest_path = root / "manifest.csv"
            predictions_path = root / "predictions.jsonl"

            self.manifest.to_csv(
                manifest_path,
                index=False,
            )

            with predictions_path.open(
                "w",
                encoding="utf-8",
            ) as stream:
                for record in self.predictions:
                    stream.write(json.dumps(record) + "\n")

            result = mine_from_files(
                manifest_path=manifest_path,
                predictions_path=predictions_path,
                model_version=self.model_version,
                min_confidence=0.50,
            )

            self.assertEqual(len(result.candidates), 2)
            self.assertEqual(result.report.frames_matched, 2)

    def test_invalid_jsonl(self):
        # Refuser une ligne JSON mal formée.
        with tempfile.TemporaryDirectory(dir=".") as directory:
            path = Path(directory) / "invalid.jsonl"

            path.write_text(
                "{invalid json}\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "Invalid JSON at line 1",
            ):
                list(read_m2_predictions(path))

    def test_invalid_jsonl_record(self):
        # Refuser un objet JSON qui n'est pas un dictionnaire.
        with tempfile.TemporaryDirectory(dir=".") as directory:
            path = Path(directory) / "invalid_record.jsonl"

            path.write_text(
                "[1, 2, 3]\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "Invalid record at line 1",
            ):
                list(read_m2_predictions(path))

    def test_jsonl_blank_lines(self):
        # Autoriser les lignes vides entre les prédictions.
        with tempfile.TemporaryDirectory(dir=".") as directory:
            path = Path(directory) / "blank_lines.jsonl"

            content = (
                "\n"
                + json.dumps(self.predictions[0])
                + "\n\n"
                + json.dumps(self.predictions[1])
                + "\n"
            )

            path.write_text(
                content,
                encoding="utf-8",
            )

            records = list(read_m2_predictions(path))

            self.assertEqual(records, self.predictions)

    def test_missing_predictions_file(self):
        # Vérifier le comportement si le JSONL est absent.
        with tempfile.TemporaryDirectory(dir=".") as directory:
            path = Path(directory) / "missing.jsonl"

            with self.assertRaises(FileNotFoundError):
                list(read_m2_predictions(path))

    def test_missing_manifest_file(self):
        # Vérifier le comportement si le manifest est absent.
        with tempfile.TemporaryDirectory(dir=".") as directory:
            root = Path(directory)

            with self.assertRaises(FileNotFoundError):
                mine_from_files(
                    manifest_path=root / "missing.csv",
                    predictions_path=root / "predictions.jsonl",
                    model_version=self.model_version,
                )

    # =====================================================
    # 7. Intégration avec le manifest M1 réel
    # =====================================================

    def test_real_manifest_integration(self):
        # Utiliser les métadonnées réellement produites par M1.
        manifest_path = Path(
            "data/processed/figlib/temporal_split_v2/"
            "dataset_manifest_temporal.csv"
        )

        # Le manifest local n'est pas versionné sur GitHub.
        if not manifest_path.is_file():
            self.skipTest("Local M1 manifest unavailable")

        manifest = pd.read_csv(manifest_path)

        # Exclure explicitement le test de la collecte.
        eligible = manifest[
            manifest["split"].isin(["train", "val"])
        ]

        self.assertGreater(len(eligible), 0)

        predictions = []

        for row in eligible.to_dict(orient="records"):

            # Créer une détection synthétique valide pour
            # chaque image réelle, sans exécuter YOLO.
            offset = int(row["relative_seconds"])
            width = int(row["width"])
            height = int(row["height"])

            predictions.append({
                "sequence": row["sequence_id"],
                "file": row["filename"],
                "offset": offset,
                "smoke": offset >= 0,
                "boxes": [
                    [
                        0,
                        0,
                        width // 2,
                        height // 2,
                        0.75,
                    ]
                ],
            })

        result = mine_candidates(
            manifest=manifest,
            predictions=predictions,
            model_version="yolo-smoke@synthetic-test",
            min_confidence=0.50,
        )

        # Vérifier la conservation de toutes les images.
        self.assertEqual(
            result.report.frames_seen,
            len(eligible),
        )

        self.assertEqual(
            result.report.frames_matched,
            len(eligible),
        )

        self.assertEqual(
            len(result.candidates),
            len(eligible),
        )

        # Vérifier la conservation des identités.
        expected_paths = set(eligible["image_path"])

        actual_paths = {
            candidate.image_path
            for candidate in result.candidates
        }

        self.assertEqual(actual_paths, expected_paths)

        # Aucun candidat ne doit être automatiquement annoté.
        for candidate in result.candidates:
            self.assertIn(
                candidate.split.value,
                {"train", "val"},
            )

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

        print(
            "\nREAL M1 MINING INTEGRATION: "
            f"{len(eligible)} real metadata records, "
            f"{len(result.candidates)} synthetic candidates"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
