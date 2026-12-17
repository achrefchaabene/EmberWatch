
"""
Tests unitaires et fonctionnels du connecteur M2 reel.

Les images et predictions utilisees ici sont synthetiques.
Elles servent uniquement a verifier le comportement logiciel.

Aucune inference YOLO et aucun entrainement ne sont effectues.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from PIL import Image

from src.false_alarms.contract import DatasetSplit

from src.false_alarms.coordinate_transform import (
    CoordinateFrame,
    ImageDimensions,
)

from src.false_alarms.m2_real_connector import (
    CONNECTOR_VERSION,
    CONNECTOR_EXPORT_FILES,
    M2DeliveryProvenance,
    ConnectorConfig,
    ConnectorReport,
    validate_sha256,
    validate_figlib_filename,
    validate_input_file,
    read_connector_predictions,
    load_source_dimensions,
    resolve_source_dimensions,
    verify_original_image,
    validate_prediction_frame,
    validate_prediction_boxes,
    normalize_m2_predictions,
    run_m2_real_connector,
    verify_normalized_exports,
)

from src.false_alarms.hard_negative_mining import (
    mine_from_files,
)

from src.false_alarms.candidate_export import (
    compute_file_sha256,
)


# =========================================================
# 1. Fixtures communes
# =========================================================

class TestM2RealConnector(unittest.TestCase):
    """Tester le connecteur dans un environnement isole."""

    def setUp(self):
        """Creer des fichiers temporaires pour chaque test."""

        # Utiliser le volume du projet plutot que C:.
        self.temporary = tempfile.TemporaryDirectory(
            prefix=".test_m2_connector_",
            dir=Path.cwd(),
        )

        self.addCleanup(self.temporary.cleanup)

        self.root = Path(
            self.temporary.name
        )

        self.image_root = self.root / "images"
        self.image_root.mkdir()

        # Identifiants representatifs du protocole temporel.
        self.train_sequence = (
            "20210113_Borderfire_pi-s-mobo-c"
        )

        self.val_sequence = (
            "20220905-FairviewFire-bh-n-mobo-c"
        )

        self.test_sequence = (
            "20240905_ValleyFire_lp-n-mobo-c"
        )

        self.train_file = (
            "1610553600_-00120.jpg"
        )

        self.val_file = (
            "1662418149_+00360.jpg"
        )

        self.test_file = (
            "1725552000_+00000.jpg"
        )

        # Dimensions reduites pour accelerer les tests.
        self.train_dimensions = ImageDimensions(
            320, 240
        )

        self.val_dimensions = ImageDimensions(
            320, 240
        )

        # Creer deux images JPEG valides.
        self.train_image = self.create_image(
            self.train_sequence,
            self.train_file,
            self.train_dimensions,
        )

        self.val_image = self.create_image(
            self.val_sequence,
            self.val_file,
            self.val_dimensions,
        )

        # Construire le manifest M1 de test.
        self.manifest = pd.DataFrame([

            self.create_manifest_row(
                self.train_sequence,
                self.train_file,
                -120,
                "train",
                self.train_dimensions,
            ),

            self.create_manifest_row(
                self.val_sequence,
                self.val_file,
                360,
                "val",
                self.val_dimensions,
            ),
        ])

        self.manifest_path = (
            self.root / "manifest.csv"
        )

        self.manifest.to_csv(
            self.manifest_path,
            index=False,
        )

        # Le document et les hashes sont des fixtures.
        self.evidence_path = (
            self.root / "evidence.md"
        )

        self.evidence_path.write_text(
            "Synthetic connector test evidence.",
            encoding="utf-8",
        )

        self.evidence_hash = compute_file_sha256(
            self.evidence_path
        )

        self.model_hash = "a" * 64

        self.val_provenance = M2DeliveryProvenance(
            model_version="yolo-smoke@connector-test",
            model_sha256=self.model_hash,
            split=DatasetSplit.VAL,
            source_frame=CoordinateFrame.ORIGINAL,
            evidence_sha256=self.evidence_hash,
        )

        self.val_config = ConnectorConfig(
            provenance=self.val_provenance,
            image_root=self.image_root,
            declared_source_dimensions=(
                self.val_dimensions
            ),
        )

        self.train_provenance = M2DeliveryProvenance(
            model_version="yolo-smoke@connector-test",
            model_sha256=self.model_hash,
            split=DatasetSplit.TRAIN,
            source_frame=CoordinateFrame.RESIZED,
            evidence_sha256=self.evidence_hash,
            direct_resize_verified=True,
        )

        self.train_config = ConnectorConfig(
            provenance=self.train_provenance,
            image_root=self.image_root,
        )

        self.predictions_path = (
            self.root / "predictions.jsonl"
        )

        self.output_dir = (
            self.root / "normalized"
        )

    def create_image(
        self,
        sequence,
        filename,
        dimensions,
    ):
        """Creer une image JPEG synthetique valide."""

        directory = (
            self.image_root / sequence
        )

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        path = directory / filename

        with Image.new(
            "RGB",
            dimensions.as_tuple(),
            color=(80, 120, 160),
        ) as image:

            image.save(
                path,
                format="JPEG",
                quality=95,
            )

        return path

    def create_manifest_row(
        self,
        sequence,
        filename,
        offset,
        split,
        dimensions,
    ):
        """Construire une ligne compatible avec M1."""

        return {
            "sequence_id": sequence,
            "filename": filename,
            "image_path": (
                f"{sequence}/{filename}"
            ),
            "relative_seconds": offset,
            "width": dimensions.width,
            "height": dimensions.height,
            "split": split,
        }

    def create_val_prediction(
        self,
        boxes=None,
    ):
        """Construire une prediction VAL originale."""

        if boxes is None:

            boxes = [
                [20, 30, 120, 150, 0.85]
            ]

        return {
            "sequence": self.val_sequence,
            "file": self.val_file,
            "offset": 360,
            "smoke": True,
            "boxes": boxes,
        }

    def create_train_prediction(
        self,
        boxes=None,
    ):
        """Construire une prediction TRAIN redimensionnee."""

        if boxes is None:

            boxes = [
                [10, 15, 60, 75, 0.85]
            ]

        return {
            "sequence": self.train_sequence,
            "file": self.train_file,
            "offset": -120,
            "smoke": False,
            "boxes": boxes,
        }

    def write_predictions(
        self,
        records,
    ):
        """Ecrire les fixtures au format JSONL."""

        with self.predictions_path.open(
            "w",
            encoding="utf-8",
        ) as stream:

            for record in records:

                stream.write(
                    json.dumps(record) + "\n"
                )

    def write_dimension_metadata(
        self,
        rows,
    ):
        """Ecrire les dimensions sources documentees."""

        path = self.root / "dimensions.csv"

        pd.DataFrame(
            rows,
            columns=[
                "sequence",
                "file",
                "source_width",
                "source_height",
            ],
        ).to_csv(
            path,
            index=False,
        )

        return path

    def normalize_val(
        self,
        records=None,
        config=None,
        manifest=None,
    ):
        """Executer la normalisation VAL de test."""

        return normalize_m2_predictions(

            manifest=(
                self.manifest
                if manifest is None
                else manifest
            ),

            predictions=(
                [self.create_val_prediction()]
                if records is None
                else records
            ),

            config=(
                self.val_config
                if config is None
                else config
            ),
        )

    def normalize_train(
        self,
        dimensions=None,
        records=None,
    ):
        """Executer la normalisation TRAIN de test."""

        return normalize_m2_predictions(

            manifest=self.manifest,

            predictions=(
                [self.create_train_prediction()]
                if records is None
                else records
            ),

            config=self.train_config,

            source_dimensions_index=(
                {
                    (
                        self.train_sequence,
                        self.train_file,
                    ): ImageDimensions(160, 120)
                }

                if dimensions is None
                else dimensions
            ),
        )

    def run_val_connector(self):
        """Executer le pipeline complet sur une fixture."""

        self.write_predictions([
            self.create_val_prediction()
        ])

        return run_m2_real_connector(
            manifest_path=self.manifest_path,
            predictions_path=self.predictions_path,
            evidence_path=self.evidence_path,
            output_dir=self.output_dir,
            config=self.val_config,
        )

    # =====================================================
    # 2. Contrats et configuration
    # =====================================================

    def test_valid_sha256(self):
        """Accepter une empreinte SHA256 valide."""

        self.assertEqual(
            validate_sha256("a" * 64, "model"),
            "a" * 64,
        )

    def test_invalid_sha256_rejected(self):
        """Refuser les empreintes incorrectes."""

        for value in [
            "",
            "abc",
            "z" * 64,
            None,
        ]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):
                    validate_sha256(value, "model")

    def test_test_provenance_rejected(self):
        """Interdire une provenance TEST."""

        with self.assertRaises(ValueError):

            replace(
                self.val_provenance,
                split=DatasetSplit.TEST,
            )

    def test_unverified_resize_rejected(self):
        """Interdire un resize sans provenance."""

        with self.assertRaises(ValueError):

            replace(
                self.train_provenance,
                direct_resize_verified=False,
            )

    def test_invalid_model_version_rejected(self):
        """Exiger une version de modele non vide."""

        with self.assertRaises(ValueError):

            replace(
                self.val_provenance,
                model_version="",
            )

    def test_unknown_coordinate_frame_rejected(self):
        """Refuser un repere de coordonnees inconnu."""

        with self.assertRaises(TypeError):

            replace(
                self.val_provenance,
                source_frame="unknown",
            )

    def test_resized_global_dimensions_rejected(self):
        """Exiger des dimensions TRAIN par image."""

        with self.assertRaises(ValueError):

            replace(
                self.train_config,
                declared_source_dimensions=(
                    ImageDimensions(160, 120)
                ),
            )

    def test_invalid_missing_image_policy_rejected(self):
        """Refuser un statut d'exclusion ambigu."""

        with self.assertRaises(TypeError):

            replace(
                self.val_config,
                allow_missing_images="True",
            )

    def test_provenance_metadata(self):
        """Verifier la serialisation de la provenance."""

        metadata = (
            self.train_provenance.to_metadata()
        )

        self.assertEqual(
            metadata["split"],
            "train",
        )

        self.assertEqual(
            metadata["source_frame"],
            "resized_image_pixels",
        )

        self.assertTrue(
            metadata["direct_resize_verified"]
        )

    # =====================================================
    # 3. Validation des fichiers et JSONL
    # =====================================================

    def test_missing_input_file_rejected(self):
        """Refuser un fichier absent."""

        with self.assertRaises(FileNotFoundError):

            validate_input_file(
                self.root / "missing.jsonl",
                1024,
            )

    def test_empty_input_file_rejected(self):
        """Refuser une source vide."""

        self.predictions_path.touch()

        with self.assertRaises(ValueError):

            validate_input_file(
                self.predictions_path,
                1024,
            )

    def test_oversized_input_rejected(self):
        """Respecter la limite de taille."""

        self.predictions_path.write_bytes(
            b"123456789"
        )

        with self.assertRaises(ValueError):

            validate_input_file(
                self.predictions_path,
                4,
            )

    def test_read_valid_jsonl(self):
        """Lire une prediction JSONL valide."""

        record = self.create_val_prediction()

        self.write_predictions([record])

        records = list(
            read_connector_predictions(
                self.predictions_path
            )
        )

        self.assertEqual(records, [record])

    def test_blank_jsonl_lines_ignored(self):
        """Ignorer uniquement les lignes vides."""

        record = self.create_val_prediction()

        self.predictions_path.write_text(
            "\n" + json.dumps(record) + "\n\n",
            encoding="utf-8",
        )

        records = list(
            read_connector_predictions(
                self.predictions_path
            )
        )

        self.assertEqual(records, [record])

    def test_invalid_json_rejected(self):
        """Refuser une syntaxe JSON invalide."""

        self.predictions_path.write_text(
            '{"sequence":',
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):

            list(
                read_connector_predictions(
                    self.predictions_path
                )
            )

    def test_duplicate_json_keys_rejected(self):
        """Refuser les cles JSON dupliquees."""

        self.predictions_path.write_text(
            '{"offset": 1, "offset": 2}',
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):

            list(
                read_connector_predictions(
                    self.predictions_path
                )
            )

    def test_nonfinite_json_constants_rejected(self):
        """Refuser NaN et Infinity."""

        for constant in [
            "NaN",
            "Infinity",
            "-Infinity",
        ]:

            with self.subTest(constant=constant):

                self.predictions_path.write_text(
                    '{"score": ' + constant + '}',
                    encoding="utf-8",
                )

                with self.assertRaises(ValueError):

                    list(
                        read_connector_predictions(
                            self.predictions_path
                        )
                    )

    def test_nonobject_json_rejected(self):
        """Refuser les lignes JSON non objets."""

        self.predictions_path.write_text(
            "[1, 2, 3]",
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):

            list(
                read_connector_predictions(
                    self.predictions_path
                )
            )

    def test_oversized_jsonl_line_rejected(self):
        """Verifier la limite individuelle des lignes."""

        self.write_predictions([
            self.create_val_prediction()
        ])

        with patch(
            "src.false_alarms.m2_real_connector."
            "MAX_JSONL_LINE_BYTES",
            10,
        ):

            with self.assertRaises(ValueError):

                list(
                    read_connector_predictions(
                        self.predictions_path
                    )
                )

    # =====================================================
    # 4. Dimensions sources
    # =====================================================

    def test_load_valid_dimension_metadata(self):
        """Charger les dimensions sources par image."""

        path = self.write_dimension_metadata([

            [
                self.train_sequence,
                self.train_file,
                160,
                120,
            ],
        ])

        index = load_source_dimensions(path)

        self.assertEqual(

            index[
                (
                    self.train_sequence,
                    self.train_file,
                )
            ],

            ImageDimensions(160, 120),
        )

    def test_duplicate_dimension_metadata_rejected(self):
        """Refuser deux dimensions pour la meme image."""

        row = [
            self.train_sequence,
            self.train_file,
            160,
            120,
        ]

        path = self.write_dimension_metadata([
            row,
            row,
        ])

        with self.assertRaises(ValueError):
            load_source_dimensions(path)

    def test_invalid_source_dimensions_rejected(self):
        """Refuser une resolution incorrecte."""

        for width in [0, -1, "160.5"]:

            with self.subTest(width=width):

                path = self.write_dimension_metadata([

                    [
                        self.train_sequence,
                        self.train_file,
                        width,
                        120,
                    ],
                ])

                with self.assertRaises(ValueError):
                    load_source_dimensions(path)

    def test_test_dimension_metadata_rejected(self):
        """Interdire les dimensions du TEST."""

        path = self.write_dimension_metadata([

            [
                self.test_sequence,
                self.test_file,
                160,
                120,
            ],
        ])

        with self.assertRaises(ValueError):
            load_source_dimensions(path)

    def test_resolve_declared_dimensions(self):
        """Utiliser les dimensions VAL declarees."""

        dimensions = resolve_source_dimensions(
            (
                self.val_sequence,
                self.val_file,
            ),
            self.val_config,
            {},
        )

        self.assertEqual(
            dimensions,
            self.val_dimensions,
        )

    def test_conflicting_dimensions_rejected(self):
        """Refuser deux declarations incompatibles."""

        key = (
            self.val_sequence,
            self.val_file,
        )

        with self.assertRaises(ValueError):

            resolve_source_dimensions(
                key,
                self.val_config,
                {
                    key: ImageDimensions(100, 100)
                },
            )

    def test_missing_resized_dimensions_rejected(self):
        """Ne jamais deviner les dimensions TRAIN."""

        with self.assertRaises(ValueError):
            self.normalize_train(dimensions={})

    # =====================================================
    # 5. Validation physique des images
    # =====================================================

    def test_verify_original_image(self):
        """Verifier les dimensions et le hash JPEG."""

        verified = verify_original_image(
            self.val_image,
            self.val_dimensions,
        )

        self.assertEqual(
            verified.dimensions,
            self.val_dimensions,
        )

        self.assertEqual(
            verified.sha256,
            compute_file_sha256(
                self.val_image
            ),
        )

        self.assertGreater(
            verified.size_bytes,
            0,
        )

    def test_physical_dimension_mismatch_rejected(self):
        """Refuser une resolution M1 incorrecte."""

        with self.assertRaises(ValueError):

            verify_original_image(
                self.val_image,
                ImageDimensions(100, 100),
            )

    def test_corrupted_jpeg_rejected(self):
        """Refuser une image JPEG corrompue."""

        self.val_image.write_bytes(
            b"invalid JPEG content"
        )

        with self.assertRaises(ValueError):

            verify_original_image(
                self.val_image,
                self.val_dimensions,
            )

    def test_missing_original_image_rejected(self):
        """Refuser une image physique absente."""

        self.val_image.unlink()

        with self.assertRaises(FileNotFoundError):

            verify_original_image(
                self.val_image,
                self.val_dimensions,
            )

    def test_exif_orientation_rejected(self):
        """Refuser une orientation EXIF ambigue."""

        with Image.new(
            "RGB",
            self.val_dimensions.as_tuple(),
        ) as image:

            exif = image.getexif()

            exif[274] = 6

            image.save(
                self.val_image,
                format="JPEG",
                exif=exif,
            )

        with self.assertRaises(ValueError):

            verify_original_image(
                self.val_image,
                self.val_dimensions,
            )

    # =====================================================
    # 6. Identite et validation des predictions
    # =====================================================

    def test_filename_offset_validation(self):
        """Verifier l'offset encode dans le fichier."""

        self.assertEqual(

            validate_figlib_filename(
                self.val_file,
                360,
            ),

            self.val_file,
        )

    def test_filename_offset_mismatch_rejected(self):
        """Refuser les offsets incoherents."""

        with self.assertRaises(ValueError):

            validate_figlib_filename(
                self.val_file,
                120,
            )

    def test_path_traversal_rejected(self):
        """Refuser un identifiant contenant un chemin."""

        record = self.create_val_prediction()

        record["file"] = "../image.jpg"

        with self.assertRaises(ValueError):

            validate_prediction_frame(
                record,
                self.val_config,
            )

    def test_missing_prediction_fields_rejected(self):
        """Refuser les enregistrements incomplets."""

        record = self.create_val_prediction()

        del record["smoke"]

        with self.assertRaises(ValueError):
            self.normalize_val([record])

    def test_invalid_smoke_proxy_rejected(self):
        """Refuser un proxy temporel non booleen."""

        record = self.create_val_prediction()

        record["smoke"] = "True"

        with self.assertRaises(ValueError):
            self.normalize_val([record])

    def test_inconsistent_smoke_proxy_rejected(self):
        """Verifier la coherence temporelle du proxy."""

        record = self.create_val_prediction()

        record["smoke"] = False

        with self.assertRaises(ValueError):
            self.normalize_val([record])

    def test_wrong_partition_rejected(self):
        """Refuser une prediction TRAIN dans VAL."""

        with self.assertRaises(ValueError):

            self.normalize_val([
                self.create_train_prediction()
            ])

    def test_test_prediction_without_boxes_rejected(self):
        """Refuser le TEST meme sans detection."""

        record = {
            "sequence": self.test_sequence,
            "file": self.test_file,
            "offset": 0,
            "smoke": True,
            "boxes": [],
        }

        with self.assertRaises(ValueError):
            self.normalize_val([record])

    def test_invalid_box_format_rejected(self):
        """Exiger cinq valeurs par bounding box."""

        with self.assertRaises(ValueError):

            validate_prediction_boxes(
                [[10, 20, 30, 40]],
                self.val_dimensions,
            )

    def test_duplicate_boxes_rejected(self):
        """Refuser les detections strictement identiques."""

        box = [20, 30, 120, 150, 0.85]

        with self.assertRaises(ValueError):

            validate_prediction_boxes(
                [box, box],
                self.val_dimensions,
            )

    def test_nonfinite_box_rejected(self):
        """Refuser les coordonnees non finies."""

        with self.assertRaises(ValueError):

            validate_prediction_boxes(
                [[10, 20, math.inf, 40, 0.8]],
                self.val_dimensions,
            )

    def test_outside_source_box_rejected(self):
        """Refuser une box hors du repere source."""

        with self.assertRaises(ValueError):

            validate_prediction_boxes(
                [[0, 0, 321, 240, 0.8]],
                self.val_dimensions,
            )

    # =====================================================
    # 7. Normalisation VAL et TRAIN
    # =====================================================

    def test_val_identity_normalization(self):
        """Preserver exactement les boxes originales."""

        result = self.normalize_val()

        self.assertEqual(
            result.normalized_predictions[0],
            self.create_val_prediction(),
        )

        self.assertEqual(
            result.report.identity_frames,
            1,
        )

        self.assertEqual(
            result.report.boxes_transformed,
            0,
        )

    def test_train_factor_two_normalization(self):
        """Appliquer les facteurs reels sur les deux axes."""

        result = self.normalize_train()

        self.assertEqual(

            result.normalized_predictions[0]["boxes"],

            [[20, 30, 120, 150, 0.85]],
        )

        self.assertEqual(
            result.report.resized_frames,
            1,
        )

        self.assertEqual(
            result.report.boxes_transformed,
            1,
        )

    def test_train_factor_four_thirds(self):
        """Verifier une conversion differente de x2."""

        key = (
            self.train_sequence,
            self.train_file,
        )

        result = self.normalize_train(

            dimensions={
                key: ImageDimensions(240, 180)
            },

            records=[

                self.create_train_prediction(
                    boxes=[
                        [30, 60, 90, 120, 0.85]
                    ]
                ),
            ],
        )

        box = (
            result.normalized_predictions[0]["boxes"][0]
        )

        expected = [
            40, 80, 120, 160, 0.85
        ]

        for actual, target in zip(
            box,
            expected,
        ):

            self.assertAlmostEqual(
                actual,
                target,
            )

    def test_confidence_preserved(self):
        """Preserver exactement la confiance source."""

        confidence = 0.7549112439155579

        result = self.normalize_train(

            records=[

                self.create_train_prediction(
                    boxes=[
                        [10, 15, 60, 75, confidence]
                    ]
                ),
            ],
        )

        actual = (
            result.normalized_predictions[0]
            ["boxes"][0][4]
        )

        self.assertEqual(actual, confidence)

    def test_no_confidence_filter_applied(self):
        """Ne pas filtrer les scores dans le connecteur."""

        result = self.normalize_val([

            self.create_val_prediction(
                boxes=[
                    [10, 20, 50, 60, 0.05]
                ]
            ),
        ])

        self.assertEqual(
            result.report.boxes_selected,
            1,
        )

        self.assertFalse(
            result.report.to_dict()[
                "confidence_threshold_applied"
            ]
        )

    def test_empty_boxes_preserved(self):
        """Conserver les images sans detection."""

        result = self.normalize_val([

            self.create_val_prediction(
                boxes=[]
            ),
        ])

        self.assertEqual(
            result.report.frames_without_boxes,
            1,
        )

        self.assertEqual(
            result.report.frames_selected,
            1,
        )

        self.assertEqual(
            result.report.boxes_selected,
            0,
        )

    def test_duplicate_frames_rejected(self):
        """Refuser deux predictions pour la meme image."""

        record = self.create_val_prediction()

        with self.assertRaises(ValueError):

            self.normalize_val([
                record,
                record,
            ])

    def test_manifest_offset_mismatch_rejected(self):
        """Verifier la correspondance exacte M1/M2."""

        manifest = self.manifest.copy()

        manifest.loc[
            manifest["split"] == "val",
            "relative_seconds",
        ] = 300

        with self.assertRaises(ValueError):

            self.normalize_val(
                manifest=manifest
            )

    def test_empty_prediction_delivery_rejected(self):
        """Refuser une livraison sans enregistrement."""

        with self.assertRaises(ValueError):

            self.normalize_val(
                records=[]
            )

    # =====================================================
    # 8. Exclusions et conservation
    # =====================================================

    def test_missing_manifest_image_strict_mode(self):
        """Refuser une image non indexee en mode strict."""

        manifest = self.manifest.loc[
            self.manifest["split"] == "train"
        ]

        with self.assertRaises(ValueError):

            self.normalize_val(
                manifest=manifest
            )

    def test_missing_manifest_image_documented(self):
        """Comptabiliser explicitement une image absente."""

        manifest = self.manifest.loc[
            self.manifest["split"] == "train"
        ]

        config = replace(
            self.val_config,
            allow_missing_images=True,
        )

        result = self.normalize_val(
            config=config,
            manifest=manifest,
        )

        self.assertEqual(
            result.report.frames_excluded,
            1,
        )

        self.assertEqual(
            result.report.frames_missing_from_manifest,
            1,
        )

        self.assertEqual(
            result.report.boxes_excluded,
            1,
        )

        self.assertEqual(

            result.frame_provenance[0]["reason"],

            "missing_from_manifest",
        )

    def test_missing_physical_image_documented(self):
        """Tracer une image indexee mais indisponible."""

        self.val_image.unlink()

        config = replace(
            self.val_config,
            allow_missing_images=True,
        )

        result = self.normalize_val(
            config=config,
        )

        self.assertEqual(
            result.report.frames_missing_physical_image,
            1,
        )

        self.assertEqual(

            result.frame_provenance[0]["reason"],

            "missing_physical_image",
        )

        self.assertIsNone(
            result.frame_provenance[0]["image_sha256"]
        )

    def test_invalid_excluded_box_still_rejected(self):
        """Valider toutes les boxes avant exclusion."""

        manifest = self.manifest.loc[
            self.manifest["split"] == "train"
        ]

        config = replace(
            self.val_config,
            allow_missing_images=True,
        )

        with self.assertRaises(ValueError):

            self.normalize_val(

                records=[

                    self.create_val_prediction(
                        boxes=[
                            [0, 0, 999, 999, 0.01]
                        ]
                    ),
                ],

                config=config,

                manifest=manifest,
            )

    def test_corrupted_image_not_silently_excluded(self):
        """Ne pas confondre absence et corruption."""

        self.val_image.write_bytes(
            b"corrupted image"
        )

        config = replace(
            self.val_config,
            allow_missing_images=True,
        )

        with self.assertRaises(ValueError):

            self.normalize_val(
                config=config
            )

    def test_report_conservation(self):
        """Verifier les invariants des compteurs."""

        result = self.normalize_val()

        self.assertIsNone(
            result.report.validate_conservation()
        )

        self.assertEqual(
            result.report.frames_seen,
            result.report.frames_selected
            + result.report.frames_excluded,
        )

        self.assertEqual(
            result.report.boxes_seen,
            result.report.boxes_selected
            + result.report.boxes_excluded,
        )

    def test_invalid_report_conservation_rejected(self):
        """Detecter une perte silencieuse de donnees."""

        report = ConnectorReport(
            frames_seen=10,
            frames_selected=5,
        )

        with self.assertRaises(RuntimeError):
            report.validate_conservation()

    # =====================================================
    # 9. Exports et integrite des fichiers
    # =====================================================

    def test_connector_export_files(self):
        """Verifier la publication des quatre fichiers."""

        report = self.run_val_connector()

        expected = set(CONNECTOR_EXPORT_FILES)

        expected.add(
            "conversion_report.json"
        )

        actual = {
            path.name
            for path in self.output_dir.iterdir()
        }

        self.assertEqual(
            actual,
            expected,
        )

        self.assertEqual(
            report["status"],
            "completed",
        )

        self.assertEqual(
            report["connector_version"],
            CONNECTOR_VERSION,
        )

    def test_export_fingerprints_valid(self):
        """Verifier les empreintes des exports."""

        report = self.run_val_connector()

        verified_report = (
            verify_normalized_exports(
                self.output_dir
            )
        )

        self.assertEqual(
            report,
            verified_report,
        )

        for name in CONNECTOR_EXPORT_FILES:

            self.assertEqual(

                report["export_files"][name]["sha256"],

                compute_file_sha256(
                    self.output_dir / name
                ),
            )

    def test_modified_export_rejected(self):
        """Detecter une modification apres publication."""

        self.run_val_connector()

        path = (
            self.output_dir
            / "normalized_predictions.jsonl"
        )

        with path.open(
            "a",
            encoding="utf-8",
        ) as stream:

            stream.write("\n")

        with self.assertRaises(RuntimeError):

            verify_normalized_exports(
                self.output_dir
            )

    def test_external_report_hash_validation(self):
        """Verifier une empreinte externe du rapport."""

        self.run_val_connector()

        report_hash = compute_file_sha256(

            self.output_dir
            / "conversion_report.json"
        )

        report = verify_normalized_exports(

            self.output_dir,

            expected_report_sha256=report_hash,
        )

        self.assertEqual(
            report["status"],
            "completed",
        )

    def test_wrong_external_report_hash_rejected(self):
        """Refuser un rapport dont le hash est incorrect."""

        self.run_val_connector()

        with self.assertRaises(RuntimeError):

            verify_normalized_exports(

                self.output_dir,

                expected_report_sha256="b" * 64,
            )

    def test_existing_output_rejected(self):
        """Ne jamais ecraser un export existant."""

        self.run_val_connector()

        with self.assertRaises(FileExistsError):
            self.run_val_connector()

    def test_evidence_hash_mismatch_rejected(self):
        """Verifier le document physique de provenance."""

        self.evidence_path.write_text(
            "Modified evidence.",
            encoding="utf-8",
        )

        self.write_predictions([
            self.create_val_prediction()
        ])

        with self.assertRaises(RuntimeError):

            run_m2_real_connector(

                manifest_path=self.manifest_path,

                predictions_path=self.predictions_path,

                evidence_path=self.evidence_path,

                output_dir=self.output_dir,

                config=self.val_config,
            )

        self.assertFalse(
            self.output_dir.exists()
        )

    def test_source_files_preserved(self):
        """Verifier que les sources restent inchangees."""

        self.write_predictions([
            self.create_val_prediction()
        ])

        paths = [
            self.manifest_path,
            self.predictions_path,
            self.evidence_path,
            self.val_image,
        ]

        initial_hashes = {

            path: compute_file_sha256(path)

            for path in paths
        }

        run_m2_real_connector(

            manifest_path=self.manifest_path,

            predictions_path=self.predictions_path,

            evidence_path=self.evidence_path,

            output_dir=self.output_dir,

            config=self.val_config,
        )

        for path in paths:

            self.assertEqual(

                compute_file_sha256(path),

                initial_hashes[path],
            )

    def test_failed_run_not_published(self):
        """Ne pas publier un traitement invalide."""

        self.write_predictions([

            self.create_val_prediction(
                boxes=[
                    [0, 0, 999, 999, 0.8]
                ]
            ),
        ])

        with self.assertRaises(ValueError):

            run_m2_real_connector(

                manifest_path=self.manifest_path,

                predictions_path=self.predictions_path,

                evidence_path=self.evidence_path,

                output_dir=self.output_dir,

                config=self.val_config,
            )

        self.assertFalse(
            self.output_dir.exists()
        )

    def test_empty_selection_export(self):
        """Documenter une selection vide sans mining."""

        self.val_image.unlink()

        self.write_predictions([
            self.create_val_prediction()
        ])

        config = replace(
            self.val_config,
            allow_missing_images=True,
        )

        report = run_m2_real_connector(

            manifest_path=self.manifest_path,

            predictions_path=self.predictions_path,

            evidence_path=self.evidence_path,

            output_dir=self.output_dir,

            config=config,
        )

        self.assertEqual(
            report["status"],
            "empty_selection",
        )

        self.assertEqual(
            report["statistics"]["frames_selected"],
            0,
        )

        self.assertEqual(

            (
                self.output_dir
                / "normalized_predictions.jsonl"
            ).stat().st_size,

            0,
        )

        self.assertEqual(

            verify_normalized_exports(
                self.output_dir
            )["status"],

            "empty_selection",
        )

    # =====================================================
    # 10. Compatibilite avec le mining existant
    # =====================================================

    def test_normalized_val_mining_compatibility(self):
        """Verifier la compatibilite VAL avec M4."""

        self.run_val_connector()

        # Verifier les fichiers avant leur exploitation.
        verify_normalized_exports(
            self.output_dir
        )

        result = mine_from_files(

            manifest_path=(
                self.output_dir
                / "selected_manifest.csv"
            ),

            predictions_path=(
                self.output_dir
                / "normalized_predictions.jsonl"
            ),

            model_version="yolo-smoke@connector-test",

            min_confidence=0.10,
        )

        self.assertEqual(
            len(result.candidates),
            1,
        )

        candidate = result.candidates[0]

        self.assertEqual(
            candidate.split,
            DatasetSplit.VAL,
        )

        self.assertEqual(
            candidate.box,
            (20, 30, 120, 150),
        )

        self.assertEqual(
            candidate.confidence,
            0.85,
        )

        self.assertEqual(
            candidate.category.value,
            "unknown",
        )

        self.assertEqual(
            candidate.review_status.value,
            "pending",
        )

        self.assertFalse(
            candidate.eligible_for_training
        )

    def test_normalized_train_mining_compatibility(self):
        """Verifier la compatibilite TRAIN avec M4."""

        self.write_predictions([
            self.create_train_prediction()
        ])

        dimensions_path = (
            self.write_dimension_metadata([

                [
                    self.train_sequence,
                    self.train_file,
                    160,
                    120,
                ],
            ])
        )

        report = run_m2_real_connector(

            manifest_path=self.manifest_path,

            predictions_path=self.predictions_path,

            evidence_path=self.evidence_path,

            output_dir=self.output_dir,

            config=self.train_config,

            source_dimensions_path=dimensions_path,
        )

        self.assertEqual(
            report["statistics"]["boxes_transformed"],
            1,
        )

        verify_normalized_exports(
            self.output_dir
        )

        result = mine_from_files(

            manifest_path=(
                self.output_dir
                / "selected_manifest.csv"
            ),

            predictions_path=(
                self.output_dir
                / "normalized_predictions.jsonl"
            ),

            model_version="yolo-smoke@connector-test",

            min_confidence=0.10,
        )

        self.assertEqual(
            result.report.train_candidates,
            1,
        )

        candidate = result.candidates[0]

        self.assertEqual(
            candidate.box,
            (20, 30, 120, 150),
        )

        self.assertEqual(
            candidate.category.value,
            "unknown",
        )

        self.assertFalse(
            candidate.eligible_for_training
        )

        self.assertFalse(
            candidate.is_hard_negative
        )

    def test_mining_threshold_applied_after_normalization(self):
        """Appliquer le seuil uniquement pendant le mining."""

        self.write_predictions([

            self.create_val_prediction(
                boxes=[
                    [10, 20, 50, 60, 0.05],
                    [30, 40, 80, 90, 0.85],
                ]
            ),
        ])

        report = run_m2_real_connector(

            manifest_path=self.manifest_path,

            predictions_path=self.predictions_path,

            evidence_path=self.evidence_path,

            output_dir=self.output_dir,

            config=self.val_config,
        )

        self.assertEqual(
            report["statistics"]["boxes_selected"],
            2,
        )

        result = mine_from_files(

            manifest_path=(
                self.output_dir
                / "selected_manifest.csv"
            ),

            predictions_path=(
                self.output_dir
                / "normalized_predictions.jsonl"
            ),

            model_version="yolo-smoke@connector-test",

            min_confidence=0.10,
        )

        self.assertEqual(
            result.report.boxes_seen,
            2,
        )

        self.assertEqual(
            result.report.boxes_below_threshold,
            1,
        )

        self.assertEqual(
            result.report.candidates_created,
            1,
        )


# Permettre une execution directe du fichier.
if __name__ == "__main__":
    unittest.main(verbosity=2)
