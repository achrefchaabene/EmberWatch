
"""Tests unitaires et d'intégration du Candidate Loader M4."""

from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pandas as pd

from src.false_alarms.contract import (
    DatasetSplit,
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.candidate_export import (
    CANDIDATE_COLUMNS,
    generate_candidate_id,
)

from src.false_alarms.mining_pipeline import (
    run_mining_pipeline,
)

from src.false_alarms.candidate_loader import (
    LoadedCandidate,
    LoadedMiningRun,
    compute_bytes_sha256,
    validate_safe_filename,
    validate_non_negative_integer,
    parse_csv_integer,
    parse_csv_float,
    parse_csv_boolean,
    parse_report_bytes,
    parse_verified_manifest,
    parse_verified_predictions,
    validate_candidate_image_path,
    validate_report_metadata,
    validate_report_sources,
    validate_report_statistics,
    validate_report_annotation,
    validate_report_files,
    load_mining_report,
    parse_candidate_row,
    parse_candidate_csv,
    load_candidate_partition,
    validate_loaded_partitions,
    build_verified_manifest_lookup,
    bind_candidate_to_manifest,
    read_file_bytes,
    read_verified_bytes,
    load_mining_run,
)


class TestCandidateLoader(unittest.TestCase):
    """Vérifier le chargement sécurisé des exports M4."""

    # =====================================================
    # 1. Préparation des fixtures
    # =====================================================

    def setUp(self):
        """Créer un environnement temporaire indépendant."""

        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.root = Path(self.temp_dir.name)

        self.manifest_path = self.root / "manifest.csv"
        self.predictions_path = self.root / "predictions.jsonl"
        self.run_dir = self.root / "mining_run"

        self.train_sequence = "20160604_FIRE_rm-n-mobo-c"
        self.val_sequence = "20230101_FIRE_rm-n-mobo-c"

        self.train_filename = "1465063200_-02400.jpg"
        self.val_filename = "1672531200_+00060.jpg"

        self.model_version = "yolo-smoke@loader-test"

        # Créer deux images fictives dans le manifeste.
        self.manifest = pd.DataFrame([
            {
                "sequence_id": self.train_sequence,
                "filename": self.train_filename,
                "image_path": (
                    f"{self.train_sequence}/"
                    f"{self.train_filename}"
                ),
                "relative_seconds": -2400,
                "width": 2048,
                "height": 1536,
                "split": "train",
            },
            {
                "sequence_id": self.val_sequence,
                "filename": self.val_filename,
                "image_path": (
                    f"{self.val_sequence}/"
                    f"{self.val_filename}"
                ),
                "relative_seconds": 60,
                "width": 2048,
                "height": 1536,
                "split": "val",
            },
        ])

        self.manifest.to_csv(
            self.manifest_path,
            index=False,
            encoding="utf-8",
        )

        # Deux candidats TRAIN et un candidat VAL.
        # Une quatrième détection est sous le seuil.
        self.predictions = [
            {
                "sequence": self.train_sequence,
                "file": self.train_filename,
                "offset": -2400,
                "smoke": False,
                "boxes": [
                    [10, 20, 100, 150, 0.85],
                    [200, 300, 400, 500, 0.75],
                    [20, 30, 80, 90, 0.20],
                ],
            },
            {
                "sequence": self.val_sequence,
                "file": self.val_filename,
                "offset": 60,
                "smoke": True,
                "boxes": [
                    [50, 60, 150, 200, 0.90],
                ],
            },
        ]

        self.write_predictions()

        # Utiliser le véritable pipeline de production.
        self.create_run(self.run_dir)

        self.report_path = (
            self.run_dir / "mining_report.json"
        )

        self.train_path = (
            self.run_dir / "candidates_train.csv"
        )

        self.val_path = (
            self.run_dir / "candidates_val.csv"
        )

    def write_predictions(self):
        """Enregistrer les prédictions au format JSONL."""

        with self.predictions_path.open(
            "w",
            encoding="utf-8",
        ) as stream:

            for prediction in self.predictions:
                stream.write(
                    json.dumps(prediction) + "\n"
                )

    def create_run(
        self,
        output_dir,
        min_confidence=0.50,
        prediction_source="synthetic",
    ):
        """Générer un export M4 à partir des fixtures."""

        return run_mining_pipeline(
            manifest_path=self.manifest_path,
            predictions_path=self.predictions_path,
            output_dir=output_dir,
            model_version=self.model_version,
            min_confidence=min_confidence,
            prediction_source=prediction_source,
        )

    def load_run(self, **overrides):
        """Charger le run avec les paramètres par défaut."""

        parameters = {
            "run_dir": self.run_dir,
            "manifest_path": self.manifest_path,
            "predictions_path": self.predictions_path,
        }

        parameters.update(overrides)

        return load_mining_run(**parameters)

    def read_report(self):
        """Lire une copie du rapport pour les tests."""

        return json.loads(
            self.report_path.read_text(
                encoding="utf-8"
            )
        )

    def write_report(self, report):
        """Modifier le rapport dans le dossier temporaire."""

        self.report_path.write_text(
            json.dumps(
                report,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    def read_rows(self, path=None):
        """Lire les lignes CSV exportées."""

        if path is None:
            path = self.train_path

        with path.open(
            encoding="utf-8",
            newline="",
        ) as stream:

            return list(csv.DictReader(stream))

    def rows_to_bytes(self, rows):
        """Sérialiser des lignes selon le contrat M4."""

        with io.StringIO(newline="") as stream:

            writer = csv.DictWriter(
                stream,
                fieldnames=CANDIDATE_COLUMNS,
            )

            writer.writeheader()
            writer.writerows(rows)

            return stream.getvalue().encode("utf-8")

    def rewrite_partition(
        self,
        rows,
        split="train",
        update_hash=True,
    ):
        """Modifier un CSV et éventuellement son empreinte."""

        path = (
            self.train_path
            if split == "train"
            else self.val_path
        )

        content = self.rows_to_bytes(rows)

        path.write_bytes(content)

        if update_hash:

            report = self.read_report()

            report["files"][split]["sha256"] = (
                compute_bytes_sha256(content)
            )

            self.write_report(report)

    def parse_first_row(self, **overrides):
        """Tester une ligne modifiée indépendamment du CSV."""

        row = self.read_rows()[0]
        row.update(overrides)

        return parse_candidate_row(
            row=row,
            expected_partition=DatasetSplit.TRAIN,
            report=self.read_report(),
        )

    # =====================================================
    # 2. Validation des types et des chemins
    # =====================================================

    def test_valid_safe_filename(self):
        """Accepter les noms FIgLib compatibles."""

        for value in (
            self.train_sequence,
            self.train_filename,
            "1672531200_+00060.jpg",
        ):
            with self.subTest(value=value):
                validate_safe_filename(value, "filename")

    def test_unsafe_filename(self):
        """Refuser les chemins absolus et les traversées."""

        for value in (
            "",
            ".",
            "..",
            "../image.jpg",
            "folder/image.jpg",
            "folder\\image.jpg",
            "C:\\image.jpg",
            "/image.jpg",
            "image.jpg:stream",
            " image.jpg",
            "image.jpg ",
            "image.",
            "image\x00.jpg",
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_safe_filename(
                        value,
                        "filename",
                    )

    def test_windows_reserved_names(self):
        """Refuser les noms réservés sous Windows."""

        for value in (
            "CON",
            "con.jpg",
            "NUL.csv",
            "AUX",
            "PRN.txt",
            "COM1.jpg",
            "LPT9.jpg",
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_safe_filename(
                        value,
                        "filename",
                    )

    def test_valid_non_negative_integer(self):
        """Accepter les compteurs entiers positifs ou nuls."""

        for value in (0, 1, 100):

            validate_non_negative_integer(
                value,
                "count",
            )

    def test_invalid_non_negative_integer(self):
        """Refuser les booléens et compteurs invalides."""

        for value in (-1, True, False, 1.5, "1", None):

            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_non_negative_integer(
                        value,
                        "count",
                    )

    def test_csv_integer(self):
        """Vérifier la conversion des offsets temporels."""

        self.assertEqual(
            parse_csv_integer("-2400", "offset"),
            -2400,
        )

        self.assertEqual(
            parse_csv_integer("0", "offset"),
            0,
        )

        self.assertEqual(
            parse_csv_integer("60", "offset"),
            60,
        )

    def test_invalid_csv_integer(self):
        """Refuser les représentations non entières."""

        for value in (
            "",
            "1.0",
            "1e3",
            "True",
            " 1",
            "01",
            None,
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_csv_integer(value, "offset")

    def test_csv_float(self):
        """Accepter les flottants finis."""

        self.assertEqual(
            parse_csv_float("0.85", "confidence"),
            0.85,
        )

        self.assertEqual(
            parse_csv_float("1e-3", "confidence"),
            0.001,
        )

    def test_invalid_csv_float(self):
        """Refuser NaN, les infinis et les formats invalides."""

        for value in (
            "NaN",
            "inf",
            "-inf",
            "1e999",
            "",
            "True",
            " 0.5",
            "0,5",
            None,
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_csv_float(value, "confidence")

    def test_csv_boolean(self):
        """Respecter les booléens de csv.DictWriter."""

        self.assertTrue(
            parse_csv_boolean("True", "flag")
        )

        self.assertFalse(
            parse_csv_boolean("False", "flag")
        )

    def test_invalid_csv_boolean(self):
        """Refuser les représentations ambiguës."""

        for value in ("true", "false", "1", "0", "", None):

            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_csv_boolean(value, "flag")

    def test_valid_image_path(self):
        """Extraire le nom de fichier d'un chemin M1."""

        filename = validate_candidate_image_path(
            self.train_sequence,
            f"{self.train_sequence}/{self.train_filename}",
        )

        self.assertEqual(
            filename,
            self.train_filename,
        )

    def test_invalid_image_paths(self):
        """Bloquer les chemins non conformes."""

        for path in (
            "../image.jpg",
            "/image.jpg",
            f"{self.train_sequence}/../image.jpg",
            f"{self.train_sequence}/image.png",
            f"{self.train_sequence}\\image.jpg",
            "other_sequence/image.jpg",
            f"{self.train_sequence}/NUL.jpg",
        ):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    validate_candidate_image_path(
                        self.train_sequence,
                        path,
                    )

    # =====================================================
    # 3. Lecture et intégrité des fichiers
    # =====================================================

    def test_read_file_bytes(self):
        """Lire exactement les octets du fichier."""

        path = self.root / "sample.txt"
        path.write_bytes(b"sample")

        self.assertEqual(
            read_file_bytes(path, 100),
            b"sample",
        )

    def test_missing_file(self):
        """Refuser un fichier inexistant."""

        with self.assertRaises(FileNotFoundError):
            read_file_bytes(
                self.root / "missing.txt",
                100,
            )

    def test_empty_file(self):
        """Refuser un fichier sans contenu."""

        path = self.root / "empty.txt"
        path.write_bytes(b"")

        with self.assertRaises(ValueError):
            read_file_bytes(path, 100)

    def test_file_size_limit(self):
        """Appliquer la limite de lecture."""

        path = self.root / "large.txt"
        path.write_bytes(b"123456")

        with self.assertRaises(ValueError):
            read_file_bytes(path, 5)

    def test_verified_bytes(self):
        """Retourner les octets correspondant au SHA-256."""

        content = self.train_path.read_bytes()

        result = read_verified_bytes(
            self.train_path,
            compute_bytes_sha256(content),
            1024 * 1024,
        )

        self.assertEqual(result, content)

    def test_invalid_file_hash(self):
        """Refuser une empreinte incorrecte."""

        with self.assertRaises(ValueError):
            read_verified_bytes(
                self.train_path,
                "a" * 64,
                1024 * 1024,
            )

    # =====================================================
    # 4. Validation du rapport JSON
    # =====================================================

    def test_valid_report(self):
        """Charger un rapport réellement produit par M4."""

        report, digest = load_mining_report(
            self.run_dir
        )

        self.assertEqual(
            report["statistics"]["candidates_created"],
            3,
        )

        self.assertEqual(
            digest,
            compute_bytes_sha256(
                self.report_path.read_bytes()
            ),
        )

    def test_invalid_report_json(self):
        """Refuser un document JSON mal formé."""

        with self.assertRaises(ValueError):
            parse_report_bytes(b'{"invalid":')

    def test_duplicate_json_keys(self):
        """Refuser les clés JSON répétées."""

        with self.assertRaises(ValueError):
            parse_report_bytes(
                b'{"version": 1, "version": 2}'
            )

    def test_nested_duplicate_json_keys(self):
        """Refuser également les doublons imbriqués."""

        with self.assertRaises(ValueError):
            parse_report_bytes(
                b'{"a": {"b": 1, "b": 2}}'
            )

    def test_json_non_finite_constants(self):
        """Refuser les constantes numériques non standard."""

        for content in (
            b'{"value": NaN}',
            b'{"value": Infinity}',
            b'{"value": -Infinity}',
        ):
            with self.subTest(content=content):
                with self.assertRaises(ValueError):
                    parse_report_bytes(content)

    def test_report_not_object(self):
        """Exiger un objet JSON à la racine."""

        for content in (b"[]", b"null", b"123"):

            with self.subTest(content=content):
                with self.assertRaises(ValueError):
                    parse_report_bytes(content)

    def test_missing_report_field(self):
        """Refuser un rapport incomplet."""

        report = self.read_report()
        del report["model_version"]

        with self.assertRaises(ValueError):
            validate_report_metadata(report)

    def test_unexpected_report_field(self):
        """Refuser les champs non prévus."""

        report = self.read_report()
        report["unexpected"] = True

        with self.assertRaises(ValueError):
            validate_report_metadata(report)

    def test_unsupported_export_version(self):
        """Refuser une version d'export inconnue."""

        report = self.read_report()
        report["export_version"] = "99.0"

        with self.assertRaises(ValueError):
            validate_report_metadata(report)

    def test_invalid_report_model(self):
        """Exiger une version de modèle non vide."""

        report = self.read_report()
        report["model_version"] = ""

        with self.assertRaises(ValueError):
            validate_report_metadata(report)

    def test_invalid_report_threshold(self):
        """Refuser les seuils hors de l'intervalle autorisé."""

        for value in (-0.1, 1.1, True, "0.5"):

            report = self.read_report()
            report["min_confidence"] = value

            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_report_metadata(report)

    def test_invalid_prediction_source(self):
        """Refuser une provenance non reconnue."""

        report = self.read_report()
        report["prediction_source"] = "unknown"

        with self.assertRaises(ValueError):
            validate_report_metadata(report)

    def test_invalid_temporal_protocol(self):
        """Refuser une modification des périodes."""

        report = self.read_report()
        report["temporal_protocol"]["train"] = "2016-2026"

        with self.assertRaises(ValueError):
            validate_report_metadata(report)

    def test_test_export_allowed_rejected(self):
        """Interdire toute autorisation d'export TEST."""

        report = self.read_report()

        report["temporal_protocol"][
            "test_export_allowed"
        ] = True

        with self.assertRaises(ValueError):
            validate_report_metadata(report)

    def test_invalid_source_filename(self):
        """Refuser une référence source dangereuse."""

        report = self.read_report()

        report["sources"]["manifest"][
            "filename"
        ] = "../manifest.csv"

        with self.assertRaises(ValueError):
            validate_report_sources(report)

    def test_invalid_source_extension(self):
        """Respecter les formats CSV et JSONL."""

        report = self.read_report()

        report["sources"]["predictions"][
            "filename"
        ] = "predictions.exe"

        with self.assertRaises(ValueError):
            validate_report_sources(report)

    def test_invalid_source_hash(self):
        """Refuser une empreinte source mal formée."""

        report = self.read_report()

        report["sources"]["manifest"][
            "sha256"
        ] = "invalid"

        with self.assertRaises(ValueError):
            validate_report_sources(report)

    def test_invalid_statistics_type(self):
        """Refuser un compteur booléen."""

        report = self.read_report()
        report["statistics"]["frames_seen"] = True

        with self.assertRaises(ValueError):
            validate_report_statistics(report)

    def test_frame_conservation_mismatch(self):
        """Vérifier la conservation des images traitées."""

        report = self.read_report()
        report["statistics"]["frames_matched"] = 1

        with self.assertRaises(ValueError):
            validate_report_statistics(report)

    def test_box_conservation_mismatch(self):
        """Vérifier la conservation des détections."""

        report = self.read_report()
        report["statistics"]["boxes_seen"] = 99

        with self.assertRaises(ValueError):
            validate_report_statistics(report)

    def test_partition_conservation_mismatch(self):
        """Vérifier les compteurs TRAIN et VAL."""

        report = self.read_report()
        report["statistics"]["train_candidates"] = 99

        with self.assertRaises(ValueError):
            validate_report_statistics(report)

    def test_offset_conservation_mismatch(self):
        """Vérifier les compteurs avant et après offset zéro."""

        report = self.read_report()
        report["statistics"]["pre_offset_candidates"] = 99

        with self.assertRaises(ValueError):
            validate_report_statistics(report)

    def test_report_verified_annotation_rejected(self):
        """Refuser un rapport contenant des labels vérifiés."""

        report = self.read_report()
        report["annotation"]["review_status"] = "verified"

        with self.assertRaises(ValueError):
            validate_report_annotation(report)

    def test_report_training_eligibility_rejected(self):
        """Interdire les candidats bruts déjà entraînables."""

        report = self.read_report()
        report["annotation"]["eligible_for_training"] = 1

        with self.assertRaises(ValueError):
            validate_report_annotation(report)

    def test_invalid_export_filename(self):
        """Exiger les noms fixes du contrat d'export."""

        report = self.read_report()

        report["files"]["train"][
            "filename"
        ] = "other.csv"

        with self.assertRaises(ValueError):
            validate_report_files(report)

    def test_invalid_export_row_count(self):
        """Comparer les compteurs des fichiers au rapport."""

        report = self.read_report()
        report["files"]["train"]["rows"] = 99

        with self.assertRaises(ValueError):
            validate_report_files(report)

    # =====================================================
    # 5. Reconstruction des candidats
    # =====================================================

    def test_valid_candidate_row(self):
        """Reconstruire un candidat brut conforme."""

        candidate = self.parse_first_row()

        self.assertEqual(
            candidate.split,
            DatasetSplit.TRAIN,
        )

        self.assertEqual(
            candidate.category,
            NegativeCategory.UNKNOWN,
        )

        self.assertEqual(
            candidate.review_status,
            ReviewStatus.PENDING,
        )

        self.assertIsInstance(candidate.box, tuple)
        self.assertIsNone(candidate.annotation_source)
        self.assertFalse(candidate.is_hard_negative)
        self.assertFalse(candidate.eligible_for_training)

    def test_candidate_id_mismatch(self):
        """Refuser un identifiant différent du contenu."""

        with self.assertRaises(ValueError):
            self.parse_first_row(
                candidate_id="m4_" + "a" * 64
            )

    def test_candidate_schema_mismatch(self):
        """Refuser une version de schéma inconnue."""

        with self.assertRaises(ValueError):
            self.parse_first_row(
                schema_version="99.0"
            )

    def test_candidate_partition_mismatch(self):
        """Interdire un candidat VAL dans le CSV TRAIN."""

        with self.assertRaises(ValueError):
            self.parse_first_row(split="val")

    def test_candidate_test_partition_rejected(self):
        """Interdire un candidat TEST."""

        with self.assertRaises(ValueError):
            self.parse_first_row(split="test")

    def test_candidate_model_mismatch(self):
        """Refuser une autre version du détecteur."""

        with self.assertRaises(ValueError):
            self.parse_first_row(
                model_version="other-model"
            )

    def test_candidate_known_category_rejected(self):
        """Exiger la catégorie UNKNOWN avant annotation."""

        with self.assertRaises(ValueError):
            self.parse_first_row(category="cloud")

    def test_candidate_verified_status_rejected(self):
        """Exiger le statut PENDING."""

        with self.assertRaises(ValueError):
            self.parse_first_row(
                review_status="verified"
            )

    def test_candidate_annotation_source_rejected(self):
        """Refuser une provenance humaine prématurée."""

        with self.assertRaises(ValueError):
            self.parse_first_row(
                annotation_source="human:test"
            )

    def test_candidate_hard_negative_flag_rejected(self):
        """Refuser un hard negative déclaré sans revue."""

        with self.assertRaises(ValueError):
            self.parse_first_row(
                is_hard_negative="True"
            )

    def test_candidate_training_flag_rejected(self):
        """Refuser une éligibilité artificielle."""

        with self.assertRaises(ValueError):
            self.parse_first_row(
                eligible_for_training="True"
            )

    def test_candidate_below_threshold(self):
        """Refuser une confiance inférieure au seuil."""

        with self.assertRaises(ValueError):
            self.parse_first_row(confidence="0.10")

    def test_candidate_invalid_box(self):
        """Refuser une bounding box de surface invalide."""

        with self.assertRaises(ValueError):
            self.parse_first_row(x2="0")

    def test_candidate_invalid_offset(self):
        """Refuser un offset non entier."""

        with self.assertRaises(ValueError):
            self.parse_first_row(
                relative_seconds="1.5"
            )

    def test_candidate_unsafe_path(self):
        """Refuser une traversée de répertoires."""

        with self.assertRaises(ValueError):
            self.parse_first_row(
                image_path="../image.jpg"
            )

    # =====================================================
    # 6. Validation des CSV exportés
    # =====================================================

    def test_valid_train_partition(self):
        """Charger les deux candidats TRAIN."""

        candidates = load_candidate_partition(
            self.run_dir,
            DatasetSplit.TRAIN,
            self.read_report(),
        )

        self.assertEqual(len(candidates), 2)

    def test_valid_val_partition(self):
        """Charger le candidat VAL."""

        candidates = load_candidate_partition(
            self.run_dir,
            DatasetSplit.VAL,
            self.read_report(),
        )

        self.assertEqual(len(candidates), 1)

    def test_test_partition_loading_rejected(self):
        """Bloquer explicitement le chargement TEST."""

        with self.assertRaises(ValueError):
            load_candidate_partition(
                self.run_dir,
                DatasetSplit.TEST,
                self.read_report(),
            )

    def test_modified_csv_hash_mismatch(self):
        """Détecter une modification des octets du CSV."""

        content = self.train_path.read_bytes()
        self.train_path.write_bytes(content + b"\n")

        with self.assertRaises(ValueError):
            self.load_run()

    def test_invalid_csv_header(self):
        """Refuser un en-tête non conforme."""

        with self.assertRaises(ValueError):
            parse_candidate_csv(
                b"invalid,header\n",
                DatasetSplit.TRAIN,
                self.read_report(),
            )

    def test_duplicate_candidate_id(self):
        """Détecter les identifiants répétés."""

        rows = self.read_rows()
        rows[1] = rows[0].copy()

        self.rewrite_partition(rows)

        with self.assertRaises(ValueError):
            self.load_run()

    def test_unsorted_candidate_ids(self):
        """Exiger l'ordre déterministe de l'export."""

        rows = list(reversed(self.read_rows()))

        self.rewrite_partition(rows)

        with self.assertRaises(ValueError):
            self.load_run()

    def test_missing_csv_row(self):
        """Détecter une suppression de candidat."""

        rows = self.read_rows()[:1]

        self.rewrite_partition(rows)

        with self.assertRaises(ValueError):
            self.load_run()

    def test_extra_csv_row(self):
        """Détecter une ligne supplémentaire."""

        rows = self.read_rows()
        rows.append(rows[0].copy())

        self.rewrite_partition(rows)

        with self.assertRaises(ValueError):
            self.load_run()

    def test_csv_null_character(self):
        """Refuser les caractères nuls."""

        content = self.train_path.read_bytes() + b"\x00"

        with self.assertRaises(ValueError):
            parse_candidate_csv(
                content,
                DatasetSplit.TRAIN,
                self.read_report(),
            )

    def test_csv_invalid_encoding(self):
        """Refuser un CSV qui n'est pas en UTF-8."""

        with self.assertRaises(ValueError):
            parse_candidate_csv(
                b"\xff\xfe",
                DatasetSplit.TRAIN,
                self.read_report(),
            )

    def test_cross_partition_offset_mismatch(self):
        """Comparer les offsets reconstruits aux statistiques."""

        report = self.read_report()

        train = load_candidate_partition(
            self.run_dir,
            DatasetSplit.TRAIN,
            report,
        )

        val = load_candidate_partition(
            self.run_dir,
            DatasetSplit.VAL,
            report,
        )

        report["statistics"]["pre_offset_candidates"] = 1
        report["statistics"]["post_offset_candidates"] = 2

        with self.assertRaises(ValueError):
            validate_loaded_partitions(
                train,
                val,
                report,
            )

    # =====================================================
    # 7. Validation des sources M1 et M2
    # =====================================================

    def test_modified_manifest_rejected(self):
        """Détecter une modification du manifeste original."""

        content = self.manifest_path.read_bytes()

        self.manifest_path.write_bytes(
            content + b"\n"
        )

        with self.assertRaises(ValueError):
            self.load_run()

    def test_modified_predictions_rejected(self):
        """Détecter une modification des prédictions."""

        content = self.predictions_path.read_bytes()

        self.predictions_path.write_bytes(
            content + b"\n"
        )

        with self.assertRaises(ValueError):
            self.load_run()

    def test_source_filename_mismatch(self):
        """Refuser une source renommée malgré un contenu égal."""

        other_path = self.root / "other_manifest.csv"

        other_path.write_bytes(
            self.manifest_path.read_bytes()
        )

        with self.assertRaises(ValueError):
            self.load_run(
                manifest_path=other_path
            )

    def test_manifest_missing_columns(self):
        """Refuser un manifeste sans métadonnées requises."""

        with self.assertRaises(ValueError):
            parse_verified_manifest(
                b"sequence_id,filename\nseq,image.jpg\n"
            )

    def test_manifest_duplicate_columns(self):
        """Refuser les colonnes dupliquées."""

        with self.assertRaises(ValueError):
            parse_verified_manifest(
                b"sequence_id,sequence_id\nseq,seq\n"
            )

    def test_manifest_empty(self):
        """Refuser un manifeste sans images."""

        content = self.manifest.iloc[:0].to_csv(
            index=False
        ).encode("utf-8")

        with self.assertRaises(ValueError):
            parse_verified_manifest(content)

    def test_manifest_duplicate_images(self):
        """Refuser plusieurs entrées pour une même image."""

        manifest = pd.concat(
            [self.manifest, self.manifest],
            ignore_index=True,
        )

        with self.assertRaises(ValueError):
            build_verified_manifest_lookup(manifest)

    def test_predictions_invalid_json(self):
        """Refuser une ligne JSONL mal formée."""

        with self.assertRaises(ValueError):
            list(
                parse_verified_predictions(
                    b'{"sequence":\n'
                )
            )

    def test_predictions_duplicate_json_keys(self):
        """Refuser les clés dupliquées dans les prédictions."""

        with self.assertRaises(ValueError):
            list(
                parse_verified_predictions(
                    b'{"offset": 0, "offset": 60}\n'
                )
            )

    def test_predictions_non_object(self):
        """Exiger un objet pour chaque ligne JSONL."""

        with self.assertRaises(ValueError):
            list(
                parse_verified_predictions(b"[]\n")
            )

    def test_predictions_blank_lines(self):
        """Accepter les lignes vides du format existant."""

        records = list(
            parse_verified_predictions(
                b'\n{"sequence": "test"}\n\n'
            )
        )

        self.assertEqual(
            records,
            [{"sequence": "test"}],
        )

    # =====================================================
    # 8. Jointure avec le manifeste
    # =====================================================

    def test_candidate_manifest_binding(self):
        """Associer un candidat aux dimensions M1."""

        candidate = self.parse_first_row()

        lookup = build_verified_manifest_lookup(
            self.manifest
        )

        report, digest = load_mining_report(
            self.run_dir
        )

        loaded = bind_candidate_to_manifest(
            candidate,
            lookup,
            report,
            digest,
        )

        self.assertIsInstance(
            loaded,
            LoadedCandidate,
        )

        self.assertEqual(loaded.image_width, 2048)
        self.assertEqual(loaded.image_height, 1536)

        self.assertEqual(
            loaded.candidate_id,
            generate_candidate_id(candidate),
        )

    def test_candidate_missing_from_manifest(self):
        """Refuser une image absente du manifeste."""

        candidate = self.parse_first_row()

        report, digest = load_mining_report(
            self.run_dir
        )

        with self.assertRaises(ValueError):
            bind_candidate_to_manifest(
                candidate,
                {},
                report,
                digest,
            )

    def test_candidate_manifest_offset_mismatch(self):
        """Refuser un offset différent des métadonnées."""

        candidate = replace(
            self.parse_first_row(),
            relative_seconds=-1200,
        )

        lookup = build_verified_manifest_lookup(
            self.manifest
        )

        report, digest = load_mining_report(
            self.run_dir
        )

        with self.assertRaises(ValueError):
            bind_candidate_to_manifest(
                candidate,
                lookup,
                report,
                digest,
            )

    def test_candidate_box_outside_image(self):
        """Refuser une détection hors des dimensions M1."""

        candidate = replace(
            self.parse_first_row(),
            box=(10.0, 20.0, 3000.0, 4000.0),
        )

        lookup = build_verified_manifest_lookup(
            self.manifest
        )

        report, digest = load_mining_report(
            self.run_dir
        )

        with self.assertRaises(ValueError):
            bind_candidate_to_manifest(
                candidate,
                lookup,
                report,
                digest,
            )

    # =====================================================
    # 9. Reproduction du mining
    # =====================================================

    def test_rehashed_modified_predictions_rejected(self):
        """Détecter une modification malgré un nouveau hash."""

        self.predictions[0]["boxes"][0][4] = 0.95

        self.write_predictions()

        report = self.read_report()

        report["sources"]["predictions"]["sha256"] = (
            compute_bytes_sha256(
                self.predictions_path.read_bytes()
            )
        )

        self.write_report(report)

        # Les compteurs restent identiques mais
        # l'identité d'un candidat a changé.
        with self.assertRaises(ValueError):
            self.load_run()

    def test_rehashed_modified_candidate_rejected(self):
        """Détecter un candidat modifié avec un ID recalculé."""

        rows = self.read_rows()

        original = self.parse_first_row()

        modified = replace(
            original,
            confidence=0.99,
        )

        rows[0]["confidence"] = "0.99"

        rows[0]["candidate_id"] = (
            generate_candidate_id(modified)
        )

        rows.sort(
            key=lambda row: row["candidate_id"]
        )

        self.rewrite_partition(rows)

        # Le CSV est cohérent en apparence,
        # mais ne correspond plus aux prédictions sources.
        with self.assertRaises(ValueError):
            self.load_run()

    def test_reproduced_statistics_mismatch(self):
        """Détecter des statistiques artificiellement modifiées."""

        report = self.read_report()

        report["statistics"]["boxes_seen"] += 1

        report["statistics"][
            "boxes_below_threshold"
        ] += 1

        self.write_report(report)

        with self.assertRaises(ValueError):
            self.load_run()

    def test_trusted_report_hash(self):
        """Accepter une empreinte externe correcte."""

        digest = compute_bytes_sha256(
            self.report_path.read_bytes()
        )

        result = self.load_run(
            expected_report_sha256=digest
        )

        self.assertEqual(
            result.mining_report_sha256,
            digest,
        )

    def test_trusted_report_hash_mismatch(self):
        """Refuser un rapport différent de la référence."""

        with self.assertRaises(ValueError):
            self.load_run(
                expected_report_sha256="a" * 64
            )

    # =====================================================
    # 10. Tests d'intégration du loader complet
    # =====================================================

    def test_complete_mining_run(self):
        """Charger un export valide de bout en bout."""

        result = self.load_run()

        self.assertIsInstance(
            result,
            LoadedMiningRun,
        )

        self.assertEqual(
            result.total_candidates,
            3,
        )

        self.assertEqual(
            len(result.train_candidates),
            2,
        )

        self.assertEqual(
            len(result.val_candidates),
            1,
        )

        self.assertEqual(
            result.model_version,
            self.model_version,
        )

        self.assertEqual(
            result.min_confidence,
            0.50,
        )

    def test_loaded_candidate_provenance(self):
        """Conserver les empreintes et la provenance du run."""

        result = self.load_run()

        for loaded in (
            result.train_candidates
            + result.val_candidates
        ):

            self.assertEqual(
                loaded.prediction_source,
                result.prediction_source,
            )

            self.assertEqual(
                loaded.manifest_sha256,
                result.manifest_sha256,
            )

            self.assertEqual(
                loaded.predictions_sha256,
                result.predictions_sha256,
            )

            self.assertEqual(
                loaded.mining_report_sha256,
                result.mining_report_sha256,
            )

    def test_synthetic_provenance_preserved(self):
        """Ne jamais convertir synthetic en M2."""

        result = self.load_run()

        self.assertEqual(
            result.prediction_source,
            "synthetic",
        )

        for loaded in (
            result.train_candidates
            + result.val_candidates
        ):
            self.assertFalse(
                loaded.is_real_prediction
            )

    def test_declared_m2_provenance_preserved(self):
        """Tester la provenance M2 déclarée avec des fixtures."""

        run_dir = self.root / "declared_m2_run"

        self.create_run(
            run_dir,
            prediction_source="m2",
        )

        result = self.load_run(run_dir=run_dir)

        self.assertEqual(
            result.prediction_source,
            "m2",
        )

        # Cette propriété représente une déclaration,
        # et non une authentification du modèle réel.
        self.assertTrue(
            result.train_candidates[0].is_real_prediction
        )

    def test_empty_candidate_partitions(self):
        """Accepter un run valide sans détection retenue."""

        run_dir = self.root / "empty_run"

        self.create_run(
            run_dir,
            min_confidence=1.0,
        )

        result = self.load_run(run_dir=run_dir)

        self.assertEqual(
            result.total_candidates,
            0,
        )

        self.assertEqual(result.train_candidates, ())
        self.assertEqual(result.val_candidates, ())

    def test_train_only_run(self):
        """Accepter une partition VAL vide."""

        self.predictions = self.predictions[:1]

        self.write_predictions()

        run_dir = self.root / "train_only_run"

        self.create_run(run_dir)

        result = self.load_run(run_dir=run_dir)

        self.assertEqual(
            len(result.train_candidates),
            2,
        )

        self.assertEqual(
            len(result.val_candidates),
            0,
        )

    def test_loaded_run_immutable(self):
        """Interdire la modification directe du run."""

        result = self.load_run()

        with self.assertRaises(FrozenInstanceError):
            result.model_version = "modified"

    def test_loaded_candidate_immutable(self):
        """Interdire la modification directe de la provenance."""

        result = self.load_run()

        loaded = result.train_candidates[0]

        with self.assertRaises(FrozenInstanceError):
            loaded.prediction_source = "m2"

    def test_loading_does_not_modify_files(self):
        """Vérifier que le loader reste en lecture seule."""

        paths = [
            self.manifest_path,
            self.predictions_path,
            self.report_path,
            self.train_path,
            self.val_path,
        ]

        before = {
            path: compute_bytes_sha256(
                path.read_bytes()
            )
            for path in paths
        }

        self.load_run()

        after = {
            path: compute_bytes_sha256(
                path.read_bytes()
            )
            for path in paths
        }

        self.assertEqual(before, after)

    def test_repeated_loading_reproducible(self):
        """Obtenir le même résultat pour les mêmes sources."""

        first = self.load_run()
        second = self.load_run()

        self.assertEqual(first, second)


# Permettre l'exécution directe des tests.
if __name__ == "__main__":
    unittest.main(verbosity=2)
