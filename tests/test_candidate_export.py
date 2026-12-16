
"""Tests unitaires et d'intégration de l'export des candidats M4."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.false_alarms.contract import (
    DatasetSplit,
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.hard_negative_mining import (
    mine_candidates,
    mine_from_files,
)

from src.false_alarms.candidate_export import (
    CANDIDATE_COLUMNS,
    EXPORT_FILES,
    EXPORT_VERSION,
    atomic_write,
    candidate_to_row,
    compute_file_sha256,
    export_mining_result,
    generate_candidate_id,
    validate_mining_result,
)


class TestCandidateExport(unittest.TestCase):
    """Vérifier la qualité et la sécurité des exports M4."""

    def setUp(self):
        # Utiliser un répertoire temporaire sur le disque D:.
        self.temp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)

        self.manifest_path = self.root / "manifest.csv"
        self.predictions_path = self.root / "predictions.jsonl"
        self.output_dir = self.root / "export"

        self.model_version = "yolo-smoke@synthetic-test"
        self.min_confidence = 0.50

        # Construire un manifest synthétique compatible M1.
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

        # Reproduire le format réel des exports JSONL M2.
        # Les valeurs des détections restent synthétiques.
        self.predictions = [
            {
                "sequence": "20160604_FIRE_rm-n-mobo-c",
                "file": "1465063200_-02400.jpg",
                "offset": -2400,
                "smoke": False,
                "boxes": [
                    [10, 20, 100, 150, 0.80],
                    [200, 300, 400, 500, 0.70],
                    [20, 30, 80, 90, 0.20],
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

        # Sauvegarder les sources utilisées par le mining.
        self.manifest.to_csv(
            self.manifest_path,
            index=False,
        )

        self.write_predictions(self.predictions)

        # Produire un résultat valide avant chaque test.
        self.result = mine_from_files(
            manifest_path=self.manifest_path,
            predictions_path=self.predictions_path,
            model_version=self.model_version,
            min_confidence=self.min_confidence,
        )

    def write_predictions(self, predictions):
        """Sauvegarder les prédictions au format JSONL."""

        with self.predictions_path.open(
            "w",
            encoding="utf-8",
        ) as stream:

            for record in predictions:
                stream.write(json.dumps(record) + "\n")

    def export(self, **overrides):
        """Centraliser les paramètres de l'export."""

        arguments = {
            "result": self.result,
            "output_dir": self.output_dir,
            "model_version": self.model_version,
            "min_confidence": self.min_confidence,
            "manifest_path": self.manifest_path,
            "predictions_path": self.predictions_path,
            "prediction_source": "synthetic",
        }

        arguments.update(overrides)

        return export_mining_result(**arguments)

    def read_csv(self, path):
        """Lire un export CSV sans conversion implicite."""

        with path.open(
            "r",
            encoding="utf-8",
            newline="",
        ) as stream:

            reader = csv.DictReader(stream)

            return reader.fieldnames, list(reader)

    def validate(self):
        """Valider le résultat courant du mining."""

        validate_mining_result(
            result=self.result,
            model_version=self.model_version,
            min_confidence=self.min_confidence,
        )

    # =====================================================
    # 1. Identification stable des candidats
    # =====================================================

    def test_candidate_id_format(self):
        # Vérifier le préfixe et la longueur du SHA-256.
        candidate = self.result.candidates[0]

        candidate_id = generate_candidate_id(candidate)

        self.assertRegex(
            candidate_id,
            r"^m4_[0-9a-f]{64}$",
        )

    def test_candidate_id_reproducibility(self):
        # Une même détection doit conserver le même ID.
        candidate = self.result.candidates[0]

        self.assertEqual(
            generate_candidate_id(candidate),
            generate_candidate_id(deepcopy(candidate)),
        )

    def test_candidate_ids_unique(self):
        # Les différentes détections doivent avoir des ID distincts.
        identifiers = [
            generate_candidate_id(candidate)
            for candidate in self.result.candidates
        ]

        self.assertEqual(
            len(identifiers),
            len(set(identifiers)),
        )

    def test_candidate_id_numeric_normalization(self):
        # Les coordonnées entières et flottantes équivalentes
        # doivent produire le même identifiant.
        candidate = self.result.candidates[0]

        normalized = replace(
            candidate,
            box=tuple(
                float(value)
                for value in candidate.box
            ),
        )

        self.assertEqual(
            generate_candidate_id(candidate),
            generate_candidate_id(normalized),
        )

    def test_candidate_id_annotation_independence(self):
        # L'annotation humaine ne doit pas modifier l'identité.
        candidate = self.result.candidates[0]

        annotated = replace(
            candidate,
            category=NegativeCategory.CLOUD,
            review_status=ReviewStatus.VERIFIED,
            annotation_source="synthetic-review-test",
        )

        self.assertEqual(
            generate_candidate_id(candidate),
            generate_candidate_id(annotated),
        )

    def test_candidate_id_model_version(self):
        # Deux versions du détecteur doivent rester distinctes.
        candidate = self.result.candidates[0]

        modified = replace(
            candidate,
            model_version="yolo-smoke@another-version",
        )

        self.assertNotEqual(
            generate_candidate_id(candidate),
            generate_candidate_id(modified),
        )

    def test_candidate_id_box_change(self):
        # Une modification de la géométrie doit changer l'ID.
        candidate = self.result.candidates[0]

        modified = replace(
            candidate,
            box=(11, 20, 100, 150),
        )

        self.assertNotEqual(
            generate_candidate_id(candidate),
            generate_candidate_id(modified),
        )

    def test_candidate_id_confidence_change(self):
        # Une modification du score doit changer l'identité.
        candidate = self.result.candidates[0]

        modified = replace(
            candidate,
            confidence=0.85,
        )

        self.assertNotEqual(
            generate_candidate_id(candidate),
            generate_candidate_id(modified),
        )

    # =====================================================
    # 2. Conversion et validation des candidats
    # =====================================================

    def test_candidate_row_schema(self):
        # Vérifier la présence et l'ordre des colonnes.
        candidate = self.result.candidates[0]

        row = candidate_to_row(candidate)

        self.assertEqual(
            list(row.keys()),
            CANDIDATE_COLUMNS,
        )

    def test_candidate_row_values(self):
        # Vérifier la conservation des informations M1/M2.
        candidate = self.result.candidates[0]

        row = candidate_to_row(candidate)

        self.assertEqual(
            row["sequence_id"],
            candidate.sequence_id,
        )

        self.assertEqual(
            row["image_path"],
            candidate.image_path,
        )

        self.assertEqual(
            row["relative_seconds"],
            candidate.relative_seconds,
        )

        self.assertEqual(
            row["model_version"],
            self.model_version,
        )

        self.assertEqual(row["split"], "train")
        self.assertEqual(row["confidence"], 0.80)

        self.assertEqual(
            (
                row["x1"],
                row["y1"],
                row["x2"],
                row["y2"],
            ),
            candidate.box,
        )

    def test_candidate_row_pending_status(self):
        # Ne jamais considérer un candidat brut comme annoté.
        row = candidate_to_row(
            self.result.candidates[0]
        )

        self.assertEqual(row["category"], "unknown")
        self.assertEqual(row["review_status"], "pending")
        self.assertEqual(row["annotation_source"], "")
        self.assertFalse(row["is_hard_negative"])
        self.assertFalse(row["eligible_for_training"])

    def test_candidate_row_test_rejected(self):
        # Interdire la conversion d'un candidat test.
        candidate = replace(
            self.result.candidates[0],
            split=DatasetSplit.TEST,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Test candidates cannot be exported",
        ):
            candidate_to_row(candidate)

    def test_candidate_row_temporal_mismatch(self):
        # Refuser une partition incompatible avec la date.
        candidate = replace(
            self.result.candidates[0],
            split=DatasetSplit.VAL,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Candidate temporal split mismatch",
        ):
            candidate_to_row(candidate)

    def test_valid_mining_result(self):
        # Le résultat normal du mining doit être accepté.
        self.validate()

        self.assertEqual(
            len(self.result.candidates),
            3,
        )

    def test_invalid_model_version(self):
        # Refuser une version vide ou non textuelle.
        for version in ("", " ", None, 123):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    self.export(model_version=version)

        self.assertFalse(self.output_dir.exists())

    def test_model_version_mismatch(self):
        # Vérifier la cohérence de la provenance du modèle.
        with self.assertRaisesRegex(
            ValueError,
            "Candidate model version mismatch",
        ):
            self.export(
                model_version="yolo-smoke@wrong-model"
            )

        self.assertFalse(self.output_dir.exists())

    def test_invalid_threshold(self):
        # Refuser les seuils non conformes.
        for threshold in (
            -0.1,
            1.1,
            True,
            float("nan"),
            float("inf"),
        ):
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    self.export(
                        min_confidence=threshold
                    )

        self.assertFalse(self.output_dir.exists())

    def test_candidate_below_threshold(self):
        # Refuser un candidat inférieur au seuil déclaré.
        with self.assertRaisesRegex(
            ValueError,
            "Candidate confidence below mining threshold",
        ):
            self.export(min_confidence=0.95)

    def test_verified_candidate_rejected(self):
        # L'export brut ne doit pas accepter une annotation.
        self.result.candidates[0] = replace(
            self.result.candidates[0],
            category=NegativeCategory.CLOUD,
            review_status=ReviewStatus.VERIFIED,
            annotation_source="synthetic-review-test",
        )

        with self.assertRaises(ValueError):
            self.validate()

    def test_ambiguous_candidate_rejected(self):
        # Un candidat déjà révisé ne fait plus partie
        # de l'export brut initial.
        self.result.candidates[0] = replace(
            self.result.candidates[0],
            review_status=ReviewStatus.AMBIGUOUS,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Raw mining candidate must be pending",
        ):
            self.validate()

    def test_unexpected_annotation_source(self):
        # Refuser une provenance d'annotation prématurée.
        self.result.candidates[0] = replace(
            self.result.candidates[0],
            annotation_source="unexpected-source",
        )

        with self.assertRaisesRegex(
            ValueError,
            "Unexpected annotation source",
        ):
            self.validate()

    def test_duplicate_candidate_id(self):
        # Introduire deux candidats strictement identiques.
        self.result.candidates[1] = (
            self.result.candidates[0]
        )

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate candidate ID",
        ):
            self.validate()

    def test_test_candidate_export_rejected(self):
        # Vérifier la protection du test au niveau du pipeline.
        self.result.candidates[0] = replace(
            self.result.candidates[0],
            split=DatasetSplit.TEST,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Test candidates cannot be exported",
        ):
            self.export()

        self.assertFalse(self.output_dir.exists())

    # =====================================================
    # 3. Conservation des statistiques
    # =====================================================

    def test_invalid_report_counters(self):
        # Refuser les compteurs négatifs ou non entiers.
        original = self.result.report.frames_seen

        for value in (-1, True, 2.5, "2"):
            with self.subTest(value=value):

                self.result.report.frames_seen = value

                with self.assertRaisesRegex(
                    ValueError,
                    "Invalid mining counter",
                ):
                    self.validate()

        self.result.report.frames_seen = original

    def test_candidate_count_mismatch(self):
        # Détecter une perte de candidat dans le rapport.
        self.result.report.candidates_created += 1

        with self.assertRaisesRegex(
            ValueError,
            "Candidate count mismatch",
        ):
            self.validate()

    def test_frame_count_mismatch(self):
        # Détecter une incohérence de jointure M1/M2.
        self.result.report.frames_matched -= 1

        with self.assertRaisesRegex(
            ValueError,
            "Frame conservation mismatch",
        ):
            self.validate()

    def test_invalid_empty_frame_count(self):
        # Le nombre d'images vides ne peut dépasser
        # le nombre d'images traitées.
        self.result.report.frames_without_boxes = 100

        with self.assertRaisesRegex(
            ValueError,
            "Invalid empty frame count",
        ):
            self.validate()

    def test_box_count_mismatch(self):
        # Vérifier la conservation de toutes les détections.
        self.result.report.boxes_seen += 1

        with self.assertRaisesRegex(
            ValueError,
            "Box conservation mismatch",
        ):
            self.validate()

    def test_partition_count_mismatch(self):
        # Recalculer les compteurs de chaque partition.
        for name in (
            "train_candidates",
            "val_candidates",
        ):
            with self.subTest(counter=name):

                original = getattr(
                    self.result.report,
                    name,
                )

                setattr(
                    self.result.report,
                    name,
                    original + 1,
                )

                try:
                    with self.assertRaisesRegex(
                        ValueError,
                        "Mining report mismatch",
                    ):
                        self.validate()

                finally:
                    setattr(
                        self.result.report,
                        name,
                        original,
                    )

    def test_temporal_count_mismatch(self):
        # Recalculer les compteurs avant et après offset zéro.
        for name in (
            "pre_offset_candidates",
            "post_offset_candidates",
        ):
            with self.subTest(counter=name):

                original = getattr(
                    self.result.report,
                    name,
                )

                setattr(
                    self.result.report,
                    name,
                    original + 1,
                )

                try:
                    with self.assertRaisesRegex(
                        ValueError,
                        "Mining report mismatch",
                    ):
                        self.validate()

                finally:
                    setattr(
                        self.result.report,
                        name,
                        original,
                    )

    # =====================================================
    # 4. Export CSV et rapport JSON
    # =====================================================

    def test_complete_export(self):
        # Vérifier la création des trois fichiers attendus.
        report = self.export()

        actual_files = {
            path.name
            for path in self.output_dir.iterdir()
        }

        self.assertEqual(
            actual_files,
            set(EXPORT_FILES),
        )

        self.assertEqual(
            report["export_version"],
            EXPORT_VERSION,
        )

        self.assertEqual(
            report["statistics"]["candidates_created"],
            3,
        )

    def test_train_val_separation(self):
        # Vérifier la séparation physique des partitions.
        self.export()

        train_fields, train_rows = self.read_csv(
            self.output_dir / "candidates_train.csv"
        )

        val_fields, val_rows = self.read_csv(
            self.output_dir / "candidates_val.csv"
        )

        self.assertEqual(
            train_fields,
            CANDIDATE_COLUMNS,
        )

        self.assertEqual(
            val_fields,
            CANDIDATE_COLUMNS,
        )

        self.assertEqual(len(train_rows), 2)
        self.assertEqual(len(val_rows), 1)

        self.assertTrue(
            all(
                row["split"] == "train"
                for row in train_rows
            )
        )

        self.assertTrue(
            all(
                row["split"] == "val"
                for row in val_rows
            )
        )

        train_ids = {
            row["candidate_id"]
            for row in train_rows
        }

        val_ids = {
            row["candidate_id"]
            for row in val_rows
        }

        self.assertTrue(
            train_ids.isdisjoint(val_ids)
        )

    def test_csv_pending_status(self):
        # Vérifier les statuts réellement écrits sur disque.
        self.export()

        for filename in EXPORT_FILES[:2]:

            _, rows = self.read_csv(
                self.output_dir / filename
            )

            for row in rows:

                self.assertEqual(
                    row["category"],
                    "unknown",
                )

                self.assertEqual(
                    row["review_status"],
                    "pending",
                )

                self.assertEqual(
                    row["annotation_source"],
                    "",
                )

                self.assertEqual(
                    row["is_hard_negative"],
                    "False",
                )

                self.assertEqual(
                    row["eligible_for_training"],
                    "False",
                )

    def test_report_content(self):
        # Vérifier la cohérence du rapport JSON sauvegardé.
        returned_report = self.export()

        report_path = (
            self.output_dir / "mining_report.json"
        )

        saved_report = json.loads(
            report_path.read_text(encoding="utf-8")
        )

        self.assertEqual(
            saved_report,
            returned_report,
        )

        self.assertEqual(
            saved_report["prediction_source"],
            "synthetic",
        )

        self.assertEqual(
            saved_report["model_version"],
            self.model_version,
        )

        self.assertEqual(
            saved_report["min_confidence"],
            self.min_confidence,
        )

        self.assertEqual(
            saved_report["files"]["train"]["rows"],
            2,
        )

        self.assertEqual(
            saved_report["files"]["val"]["rows"],
            1,
        )

        self.assertFalse(
            saved_report["temporal_protocol"]
            ["test_export_allowed"]
        )

        self.assertEqual(
            saved_report["annotation"]
            ["verified_hard_negatives"],
            0,
        )

        self.assertEqual(
            saved_report["annotation"]
            ["eligible_for_training"],
            0,
        )

    def test_export_reproducibility(self):
        # Modifier l'ordre des candidats sans modifier
        # les résultats ni les fichiers produits.
        self.export()

        second_result = deepcopy(self.result)
        second_result.candidates.reverse()

        second_dir = self.root / "second_export"

        self.export(
            result=second_result,
            output_dir=second_dir,
        )

        for filename in EXPORT_FILES:

            first_content = (
                self.output_dir / filename
            ).read_bytes()

            second_content = (
                second_dir / filename
            ).read_bytes()

            self.assertEqual(
                first_content,
                second_content,
            )

    def test_empty_candidate_export(self):
        # Produire des CSV valides même sans candidat.
        result = mine_from_files(
            manifest_path=self.manifest_path,
            predictions_path=self.predictions_path,
            model_version=self.model_version,
            min_confidence=1.0,
        )

        report = self.export(
            result=result,
            min_confidence=1.0,
        )

        for filename in EXPORT_FILES[:2]:

            fields, rows = self.read_csv(
                self.output_dir / filename
            )

            self.assertEqual(
                fields,
                CANDIDATE_COLUMNS,
            )

            self.assertEqual(rows, [])

        self.assertEqual(
            report["statistics"]["candidates_created"],
            0,
        )

    def test_train_only_export(self):
        # Accepter un dataset local sans validation.
        manifest = self.manifest.iloc[[0]].copy()
        predictions = self.predictions[:1]

        manifest.to_csv(
            self.manifest_path,
            index=False,
        )

        self.write_predictions(predictions)

        result = mine_from_files(
            manifest_path=self.manifest_path,
            predictions_path=self.predictions_path,
            model_version=self.model_version,
            min_confidence=self.min_confidence,
        )

        self.export(result=result)

        fields, rows = self.read_csv(
            self.output_dir / "candidates_val.csv"
        )

        self.assertEqual(fields, CANDIDATE_COLUMNS)
        self.assertEqual(rows, [])

    def test_invalid_prediction_source(self):
        # Exiger une provenance déclarée et reconnue.
        with self.assertRaisesRegex(
            ValueError,
            "Invalid prediction source",
        ):
            self.export(
                prediction_source="unknown-source"
            )

        self.assertFalse(self.output_dir.exists())

    def test_input_preservation(self):
        # Vérifier que l'export ne modifie pas MiningResult.
        original = deepcopy(self.result)

        self.export()

        self.assertEqual(
            self.result,
            original,
        )

    # =====================================================
    # 5. Traçabilité et empreintes SHA-256
    # =====================================================

    def test_sha256_known_content(self):
        # Comparer l'empreinte avec une valeur indépendante.
        path = self.root / "known.txt"
        path.write_bytes(b"EmberWatch M4")

        expected = hashlib.sha256(
            b"EmberWatch M4"
        ).hexdigest()

        self.assertEqual(
            compute_file_sha256(path),
            expected,
        )

    def test_source_hashes(self):
        # Vérifier les empreintes des fichiers sources.
        report = self.export()

        expected_manifest_hash = hashlib.sha256(
            self.manifest_path.read_bytes()
        ).hexdigest()

        expected_predictions_hash = hashlib.sha256(
            self.predictions_path.read_bytes()
        ).hexdigest()

        self.assertEqual(
            report["sources"]["manifest"]["sha256"],
            expected_manifest_hash,
        )

        self.assertEqual(
            report["sources"]["predictions"]["sha256"],
            expected_predictions_hash,
        )

    def test_exported_file_hashes(self):
        # Vérifier les empreintes des CSV réellement générés.
        report = self.export()

        for split in ("train", "val"):

            metadata = report["files"][split]

            path = (
                self.output_dir / metadata["filename"]
            )

            expected = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            self.assertEqual(
                metadata["sha256"],
                expected,
            )

    def test_modified_file_hash(self):
        # Vérifier qu'une modification change l'empreinte.
        path = self.root / "content.txt"

        path.write_bytes(b"original")
        first_hash = compute_file_sha256(path)

        path.write_bytes(b"modified")
        second_hash = compute_file_sha256(path)

        self.assertNotEqual(
            first_hash,
            second_hash,
        )

    def test_missing_source_files(self):
        # Refuser un export dont les sources sont absentes.
        for name in (
            "manifest_path",
            "predictions_path",
        ):
            with self.subTest(source=name):

                with self.assertRaises(FileNotFoundError):
                    self.export(
                        **{
                            name: self.root / "missing.file"
                        }
                    )

                self.assertFalse(
                    self.output_dir.exists()
                )

    # =====================================================
    # 6. Sécurité des écritures et gestion des erreurs
    # =====================================================

    def test_existing_output_directory(self):
        # Ne jamais écraser un répertoire déjà existant.
        self.output_dir.mkdir()

        sentinel = self.output_dir / "keep.txt"
        sentinel.write_text(
            "preserve",
            encoding="utf-8",
        )

        with self.assertRaises(FileExistsError):
            self.export()

        self.assertEqual(
            sentinel.read_text(encoding="utf-8"),
            "preserve",
        )

    def test_export_no_overwrite(self):
        # Préserver intégralement un export précédent.
        self.export()

        original_files = {
            path.name: path.read_bytes()
            for path in self.output_dir.iterdir()
        }

        with self.assertRaises(FileExistsError):
            self.export()

        actual_files = {
            path.name: path.read_bytes()
            for path in self.output_dir.iterdir()
        }

        self.assertEqual(
            original_files,
            actual_files,
        )

    def test_atomic_write_success(self):
        # Vérifier la publication complète d'un fichier.
        path = self.root / "atomic.txt"

        atomic_write(
            path,
            lambda stream: stream.write("complete"),
        )

        self.assertEqual(
            path.read_text(encoding="utf-8"),
            "complete",
        )

        self.assertEqual(
            list(self.root.glob(".atomic.txt.*.tmp")),
            [],
        )

    def test_atomic_write_no_overwrite(self):
        # Protéger un fichier déjà publié.
        path = self.root / "protected.txt"

        path.write_text(
            "original",
            encoding="utf-8",
        )

        with self.assertRaises(FileExistsError):

            atomic_write(
                path,
                lambda stream: stream.write("modified"),
            )

        self.assertEqual(
            path.read_text(encoding="utf-8"),
            "original",
        )

    def test_atomic_write_failure_cleanup(self):
        # Simuler une erreur pendant l'écriture temporaire.
        path = self.root / "failed.txt"

        def failing_writer(stream):
            stream.write("partial")
            raise OSError("Simulated write failure")

        with self.assertRaisesRegex(
            OSError,
            "Simulated write failure",
        ):
            atomic_write(path, failing_writer)

        self.assertFalse(path.exists())

        self.assertEqual(
            list(self.root.glob(".failed.txt.*.tmp")),
            [],
        )

    def test_atomic_publication_failure(self):
        # Simuler une erreur de publication du fichier final.
        path = self.root / "publication.txt"

        with patch(
            "src.false_alarms.candidate_export.os.link",
            side_effect=OSError("Publication failure"),
        ):

            with self.assertRaisesRegex(
                OSError,
                "Publication failure",
            ):

                atomic_write(
                    path,
                    lambda stream: stream.write("content"),
                )

        self.assertFalse(path.exists())

        self.assertEqual(
            list(
                self.root.glob(
                    ".publication.txt.*.tmp"
                )
            ),
            [],
        )

    def test_export_rollback_on_report_failure(self):
        # Simuler un échec après la création des deux CSV.
        with patch(
            "src.false_alarms.candidate_export.write_report_json",
            side_effect=OSError("Report failure"),
        ):

            with self.assertRaisesRegex(
                OSError,
                "Report failure",
            ):
                self.export()

        # Les fichiers partiels doivent être supprimés.
        self.assertFalse(self.output_dir.exists())

        # Les sources originales doivent être préservées.
        self.assertTrue(self.manifest_path.is_file())
        self.assertTrue(self.predictions_path.is_file())

    # =====================================================
    # 7. Intégration avec le manifest M1 réel
    # =====================================================

    def test_real_manifest_export(self):
        # Utiliser les véritables métadonnées locales M1.
        manifest_path = Path(
            "data/processed/figlib/temporal_split_v2/"
            "dataset_manifest_temporal.csv"
        )

        if not manifest_path.is_file():
            self.skipTest("Local M1 manifest unavailable")

        manifest = pd.read_csv(manifest_path)

        eligible = manifest[
            manifest["split"].isin(["train", "val"])
        ]

        self.assertGreater(len(eligible), 0)

        predictions = []

        for row in eligible.to_dict(orient="records"):

            offset = int(row["relative_seconds"])
            width = int(row["width"])
            height = int(row["height"])

            # Générer une détection synthétique par image.
            # Aucune inférence YOLO réelle n'est exécutée.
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

        self.write_predictions(predictions)

        # Exécuter le mining à partir des sources sauvegardées.
        result = mine_from_files(
            manifest_path=manifest_path,
            predictions_path=self.predictions_path,
            model_version=self.model_version,
            min_confidence=self.min_confidence,
        )

        report = self.export(
            result=result,
            manifest_path=manifest_path,
        )

        # Relire les deux fichiers CSV générés.
        _, train_rows = self.read_csv(
            self.output_dir / "candidates_train.csv"
        )

        _, val_rows = self.read_csv(
            self.output_dir / "candidates_val.csv"
        )

        all_rows = train_rows + val_rows

        self.assertEqual(
            len(all_rows),
            len(eligible),
        )

        self.assertEqual(
            len(train_rows),
            int((eligible["split"] == "train").sum()),
        )

        self.assertEqual(
            len(val_rows),
            int((eligible["split"] == "val").sum()),
        )

        # Vérifier la conservation de toutes les identités.
        self.assertEqual(
            {
                row["image_path"]
                for row in all_rows
            },
            set(eligible["image_path"]),
        )

        # Vérifier l'unicité globale des candidats.
        identifiers = {
            row["candidate_id"]
            for row in all_rows
        }

        self.assertEqual(
            len(identifiers),
            len(all_rows),
        )

        # Vérifier l'absence de labels automatiques.
        for row in all_rows:

            self.assertIn(
                row["split"],
                {"train", "val"},
            )

            self.assertEqual(
                row["category"],
                "unknown",
            )

            self.assertEqual(
                row["review_status"],
                "pending",
            )

            self.assertEqual(
                row["eligible_for_training"],
                "False",
            )

        self.assertEqual(
            report["prediction_source"],
            "synthetic",
        )

        self.assertEqual(
            report["statistics"]["candidates_created"],
            len(eligible),
        )

        print(
            "\nREAL M1 EXPORT INTEGRATION: "
            f"{len(eligible)} real metadata records, "
            f"{len(train_rows)} train candidates, "
            f"{len(val_rows)} validation candidates, "
            "synthetic predictions only"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
