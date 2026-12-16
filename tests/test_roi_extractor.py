
"""Tests unitaires et fonctionnels du ROI Extractor M4."""

import hashlib
import io
import math
import os
import stat
import tempfile
import unittest

from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, ImageFile

from src.false_alarms.contract import (
    DatasetSplit,
    HardNegativeCandidate,
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.candidate_loader import (
    LoadedCandidate,
)

from src.false_alarms.candidate_export import (
    generate_candidate_id,
)

from src.false_alarms.roi_extractor import (
    ROI_VERSION,
    ROI_COLOR,
    MAX_OVERVIEW_SIZE,
    VerifiedImage,
    ExtractedROI,
    validate_loaded_candidate,
    reject_link_or_reparse_point,
    validate_image_root,
    resolve_candidate_image,
    compute_image_sha256,
    file_identity,
    read_candidate_image_bytes,
    validate_jpeg_properties,
    decode_verified_jpeg,
    load_verified_image,
    decode_verified_image,
    validate_context_ratio,
    validate_crop_box,
    compute_crop_box,
    compute_context_box,
    encode_image_png,
    crop_image_region,
    draw_region_box,
    create_overview_image,
    validate_verified_image_binding,
    extract_verified_roi,
    extract_candidate_roi,
)


class TestROIExtractor(unittest.TestCase):
    """Tester les contrôles et l'extraction des régions M4."""

    # =====================================================
    # 1. Configuration des fixtures
    # =====================================================

    def setUp(self):
        """Créer un environnement temporaire indépendant."""

        self.temp_dir = tempfile.TemporaryDirectory()

        self.addCleanup(
            self.temp_dir.cleanup
        )

        self.root = Path(
            self.temp_dir.name
        ) / "figlib"

        self.root.mkdir()

        self.sequence_id = (
            "20160604_FIRE_rm-n-mobo-c"
        )

        self.filename = (
            "1465063200_-02400.jpg"
        )

        self.sequence_dir = (
            self.root / self.sequence_id
        )

        self.sequence_dir.mkdir()

        self.image_path = (
            self.sequence_dir / self.filename
        )

        self.width = 320
        self.height = 240

        # Créer une image de test avec plusieurs couleurs.
        self.jpeg_content = self.create_jpeg()

        self.image_path.write_bytes(
            self.jpeg_content
        )

        # Construire un candidat TRAIN non annoté.
        self.candidate = HardNegativeCandidate(
            sequence_id=self.sequence_id,
            image_path=(
                f"{self.sequence_id}/{self.filename}"
            ),
            relative_seconds=-2400,
            split=DatasetSplit.TRAIN,
            box=(40.2, 30.4, 140.7, 110.8),
            confidence=0.85,
            model_version="yolo-smoke@roi-test",
            category=NegativeCategory.UNKNOWN,
            review_status=ReviewStatus.PENDING,
        )

        # Simuler la sortie du Candidate Loader.
        self.loaded = LoadedCandidate(
            candidate_id=generate_candidate_id(
                self.candidate
            ),
            candidate=self.candidate,
            prediction_source="synthetic",
            mining_report_sha256="a" * 64,
            manifest_sha256="b" * 64,
            predictions_sha256="c" * 64,
            image_width=self.width,
            image_height=self.height,
        )

    def create_jpeg(
        self,
        width=320,
        height=240,
        orientation=None,
    ):
        """Générer un JPEG déterministe en mémoire."""

        with Image.new(
            "RGB",
            (width, height),
            (30, 100, 180),
        ) as image:

            # Ajouter une région contrastée.
            image.paste(
                (210, 220, 230),
                (
                    0,
                    0,
                    width // 2,
                    height // 2,
                ),
            )

            with io.BytesIO() as buffer:

                options = {
                    "format": "JPEG",
                    "quality": 95,
                }

                if orientation is not None:

                    exif = image.getexif()
                    exif[274] = orientation

                    options["exif"] = exif

                image.save(
                    buffer,
                    **options,
                )

                return buffer.getvalue()

    def replace_candidate(self, **changes):
        """Modifier un candidat et recalculer son ID."""

        candidate = replace(
            self.candidate,
            **changes,
        )

        return replace(
            self.loaded,
            candidate=candidate,
            candidate_id=generate_candidate_id(
                candidate
            ),
        )

    def load_image(self, **changes):
        """Charger l'image avec les paramètres de test."""

        options = {
            "loaded": self.loaded,
            "image_root": self.root,
        }

        options.update(changes)

        return load_verified_image(
            **options
        )

    def extract(self, **changes):
        """Exécuter le pipeline ROI complet."""

        options = {
            "loaded": self.loaded,
            "image_root": self.root,
        }

        options.update(changes)

        return extract_candidate_roi(
            **options
        )

    def decode_png(self, content):
        """Décoder un résultat PNG pour les assertions."""

        with io.BytesIO(content) as buffer:

            with Image.open(buffer) as image:

                self.assertEqual(
                    image.format,
                    "PNG",
                )

                image.load()

                return image.copy()

    # =====================================================
    # 2. Validation des candidats
    # =====================================================

    def test_valid_loaded_candidate(self):
        """Accepter un candidat TRAIN conforme."""

        validate_loaded_candidate(
            self.loaded
        )

    def test_invalid_loaded_candidate_type(self):
        """Refuser un objet qui n'est pas LoadedCandidate."""

        with self.assertRaises(ValueError):

            validate_loaded_candidate(
                {}
            )

    def test_candidate_id_mismatch(self):
        """Refuser un identifiant différent du contenu."""

        invalid = replace(
            self.loaded,
            candidate_id="m4_" + "0" * 64,
        )

        with self.assertRaises(ValueError):

            validate_loaded_candidate(
                invalid
            )

    def test_invalid_provenance_hashes(self):
        """Refuser les empreintes mal formées."""

        for field in (
            "mining_report_sha256",
            "manifest_sha256",
            "predictions_sha256",
        ):

            with self.subTest(field=field):

                invalid = replace(
                    self.loaded,
                    **{field: "invalid"},
                )

                with self.assertRaises(ValueError):

                    validate_loaded_candidate(
                        invalid
                    )

    def test_invalid_prediction_source(self):
        """Refuser une provenance inconnue."""

        invalid = replace(
            self.loaded,
            prediction_source="unknown",
        )

        with self.assertRaises(ValueError):

            validate_loaded_candidate(
                invalid
            )

    def test_invalid_declared_dimensions(self):
        """Refuser les dimensions non entières ou nulles."""

        for value in (
            0,
            -1,
            True,
            320.0,
            "320",
        ):

            with self.subTest(value=value):

                invalid = replace(
                    self.loaded,
                    image_width=value,
                )

                with self.assertRaises(ValueError):

                    validate_loaded_candidate(
                        invalid
                    )

    def test_declared_pixel_limit(self):
        """Refuser une image déclarée trop grande."""

        invalid = replace(
            self.loaded,
            image_width=100_000,
            image_height=100_000,
        )

        with self.assertRaises(ValueError):

            validate_loaded_candidate(
                invalid
            )

    def test_candidate_outside_image(self):
        """Refuser une détection hors image."""

        invalid = self.replace_candidate(
            box=(10, 10, 500, 200)
        )

        with self.assertRaises(ValueError):

            validate_loaded_candidate(
                invalid
            )

    def test_test_partition_rejected(self):
        """Interdire explicitement les candidats TEST."""

        sequence = "20250101_FIRE_rm-n-mobo-c"

        invalid = self.replace_candidate(
            sequence_id=sequence,
            image_path=(
                f"{sequence}/1735689600_+00060.jpg"
            ),
            relative_seconds=60,
            split=DatasetSplit.TEST,
        )

        with self.assertRaises(ValueError):

            validate_loaded_candidate(
                invalid
            )

    def test_val_partition_allowed(self):
        """Accepter les candidats VAL conformes."""

        sequence = "20230101_FIRE_rm-n-mobo-c"

        loaded = self.replace_candidate(
            sequence_id=sequence,
            image_path=(
                f"{sequence}/1672531200_+00060.jpg"
            ),
            relative_seconds=60,
            split=DatasetSplit.VAL,
        )

        validate_loaded_candidate(
            loaded
        )

    def test_verified_candidate_rejected(self):
        """Refuser un candidat déjà annoté."""

        invalid = self.replace_candidate(
            category=NegativeCategory.CLOUD,
            review_status=ReviewStatus.VERIFIED,
            annotation_source="human:test",
        )

        with self.assertRaises(ValueError):

            validate_loaded_candidate(
                invalid
            )

    # =====================================================
    # 3. Sécurité des chemins
    # =====================================================

    def test_valid_image_root(self):
        """Résoudre la racine autorisée."""

        self.assertEqual(
            validate_image_root(self.root),
            self.root.resolve(),
        )

    def test_missing_image_root(self):
        """Refuser une racine inexistante."""

        with self.assertRaises(FileNotFoundError):

            validate_image_root(
                self.root / "missing"
            )

    def test_root_is_file(self):
        """Refuser un fichier utilisé comme racine."""

        with self.assertRaises(ValueError):

            validate_image_root(
                self.image_path
            )

    def test_resolve_valid_image(self):
        """Résoudre exactement le chemin du manifeste."""

        resolved = resolve_candidate_image(
            self.loaded,
            self.root,
        )

        self.assertEqual(
            resolved,
            self.image_path.resolve(),
        )

    def test_missing_image(self):
        """Refuser une image absente."""

        self.image_path.unlink()

        with self.assertRaises(FileNotFoundError):

            resolve_candidate_image(
                self.loaded,
                self.root,
            )

    def test_missing_sequence(self):
        """Refuser une séquence absente."""

        self.image_path.unlink()
        self.sequence_dir.rmdir()

        with self.assertRaises(FileNotFoundError):

            resolve_candidate_image(
                self.loaded,
                self.root,
            )

    def test_sequence_is_file(self):
        """Refuser un fichier à la place du dossier."""

        self.image_path.unlink()
        self.sequence_dir.rmdir()

        self.sequence_dir.write_bytes(
            b"invalid"
        )

        with self.assertRaises(ValueError):

            resolve_candidate_image(
                self.loaded,
                self.root,
            )

    def test_image_is_directory(self):
        """Refuser un répertoire à la place du JPEG."""

        self.image_path.unlink()
        self.image_path.mkdir()

        with self.assertRaises(ValueError):

            resolve_candidate_image(
                self.loaded,
                self.root,
            )

    def test_path_traversal(self):
        """Refuser les chemins sortant de la racine."""

        invalid = self.replace_candidate(
            image_path="../outside.jpg"
        )

        with self.assertRaises(ValueError):

            resolve_candidate_image(
                invalid,
                self.root,
            )

    def test_absolute_image_path(self):
        """Refuser un chemin absolu."""

        invalid = self.replace_candidate(
            image_path="D:/outside/image.jpg"
        )

        with self.assertRaises(ValueError):

            resolve_candidate_image(
                invalid,
                self.root,
            )

    def test_windows_path_separator(self):
        """Refuser les séparateurs non conformes."""

        invalid = self.replace_candidate(
            image_path=(
                f"{self.sequence_id}\\{self.filename}"
            )
        )

        with self.assertRaises(ValueError):

            resolve_candidate_image(
                invalid,
                self.root,
            )

    def test_unsupported_extension(self):
        """Refuser les formats autres que JPEG."""

        invalid = self.replace_candidate(
            image_path=(
                f"{self.sequence_id}/image.png"
            )
        )

        with self.assertRaises(ValueError):

            resolve_candidate_image(
                invalid,
                self.root,
            )

    def test_symbolic_link_metadata(self):
        """Simuler les métadonnées d'un lien symbolique."""

        metadata = SimpleNamespace(
            st_mode=stat.S_IFLNK,
            st_file_attributes=0,
        )

        with patch.object(
            Path,
            "lstat",
            return_value=metadata,
        ):

            with self.assertRaises(ValueError):

                reject_link_or_reparse_point(
                    self.image_path
                )

    def test_windows_reparse_point_metadata(self):
        """Simuler les attributs d'une jonction Windows."""

        metadata = SimpleNamespace(
            st_mode=stat.S_IFDIR,
            st_file_attributes=0x0400,
        )

        with patch.object(
            Path,
            "lstat",
            return_value=metadata,
        ):

            with self.assertRaises(ValueError):

                reject_link_or_reparse_point(
                    self.sequence_dir
                )

    def test_regular_file_metadata(self):
        """Accepter les métadonnées d'un fichier normal."""

        metadata = reject_link_or_reparse_point(
            self.image_path
        )

        self.assertTrue(
            stat.S_ISREG(metadata.st_mode)
        )

    # =====================================================
    # 4. Lecture et intégrité des fichiers
    # =====================================================

    def test_compute_image_sha256(self):
        """Calculer l'empreinte exacte des octets."""

        expected = hashlib.sha256(
            self.jpeg_content
        ).hexdigest()

        self.assertEqual(
            compute_image_sha256(
                self.jpeg_content
            ),
            expected,
        )

    def test_hash_empty_content(self):
        """Refuser une empreinte de contenu vide."""

        with self.assertRaises(ValueError):

            compute_image_sha256(b"")

    def test_hash_invalid_content_type(self):
        """Refuser un contenu qui n'est pas bytes."""

        with self.assertRaises(ValueError):

            compute_image_sha256("image")

    def test_file_identity(self):
        """Vérifier la stabilité de l'identité physique."""

        first = file_identity(
            self.image_path.stat()
        )

        second = file_identity(
            self.image_path.stat()
        )

        self.assertEqual(first, second)

    def test_read_exact_image_bytes(self):
        """Lire les octets originaux sans transformation."""

        content = read_candidate_image_bytes(
            self.loaded,
            self.root,
        )

        self.assertEqual(
            content,
            self.jpeg_content,
        )

    def test_empty_image_file(self):
        """Refuser un fichier vide."""

        self.image_path.write_bytes(b"")

        with self.assertRaises(ValueError):

            read_candidate_image_bytes(
                self.loaded,
                self.root,
            )

    def test_image_size_limit(self):
        """Tester la limite sans créer un fichier volumineux."""

        with patch(
            "src.false_alarms.roi_extractor.MAX_IMAGE_BYTES",
            10,
        ):

            with self.assertRaises(ValueError):

                read_candidate_image_bytes(
                    self.loaded,
                    self.root,
                )

    def test_changed_file_identity(self):
        """Simuler une modification avant la lecture."""

        original = file_identity(
            self.image_path.stat()
        )

        changed = (
            original[0],
            original[1],
            original[2] + 1,
            original[3],
            original[4],
        )

        with patch(
            "src.false_alarms.roi_extractor.file_identity",
            side_effect=[original, changed],
        ):

            with self.assertRaises(ValueError):

                read_candidate_image_bytes(
                    self.loaded,
                    self.root,
                )

    # =====================================================
    # 5. Validation et décodage JPEG
    # =====================================================

    def test_valid_jpeg_decoding(self):
        """Décoder un JPEG valide en RGB."""

        with decode_verified_jpeg(
            self.jpeg_content,
            self.width,
            self.height,
        ) as image:

            self.assertEqual(
                image.mode,
                "RGB",
            )

            self.assertEqual(
                image.size,
                (self.width, self.height),
            )

    def test_invalid_jpeg_content_type(self):
        """Refuser un contenu non binaire."""

        with self.assertRaises(ValueError):

            decode_verified_jpeg(
                "invalid",
                self.width,
                self.height,
            )

    def test_empty_jpeg_content(self):
        """Refuser un JPEG vide."""

        with self.assertRaises(ValueError):

            decode_verified_jpeg(
                b"",
                self.width,
                self.height,
            )

    def test_invalid_jpeg_dimensions(self):
        """Refuser les dimensions attendues invalides."""

        for width in (
            0,
            -1,
            True,
            320.0,
        ):

            with self.subTest(width=width):

                with self.assertRaises(ValueError):

                    decode_verified_jpeg(
                        self.jpeg_content,
                        width,
                        self.height,
                    )

    def test_jpeg_dimension_mismatch(self):
        """Refuser une divergence avec M1."""

        with self.assertRaises(ValueError):

            decode_verified_jpeg(
                self.jpeg_content,
                self.width + 1,
                self.height,
            )

    def test_jpeg_missing_start_marker(self):
        """Refuser un JPEG sans marqueur SOI."""

        content = self.jpeg_content[2:]

        with self.assertRaises(ValueError):

            decode_verified_jpeg(
                content,
                self.width,
                self.height,
            )

    def test_jpeg_missing_end_marker(self):
        """Refuser un JPEG sans marqueur EOI."""

        content = self.jpeg_content[:-2]

        with self.assertRaises(ValueError):

            decode_verified_jpeg(
                content,
                self.width,
                self.height,
            )

    def test_jpeg_trailing_bytes(self):
        """Appliquer la politique stricte de fin JPEG."""

        content = (
            self.jpeg_content + b"extra"
        )

        with self.assertRaises(ValueError):

            decode_verified_jpeg(
                content,
                self.width,
                self.height,
            )

    def test_corrupted_jpeg(self):
        """Refuser un contenu JPEG artificiellement corrompu."""

        content = (
            b"\xff\xd8"
            + b"invalid-jpeg-content"
            + b"\xff\xd9"
        )

        with self.assertRaises(ValueError):

            decode_verified_jpeg(
                content,
                self.width,
                self.height,
            )

    def test_png_disguised_as_jpeg(self):
        """Refuser un PNG portant une extension JPEG."""

        with Image.new(
            "RGB",
            (self.width, self.height),
        ) as image:

            with io.BytesIO() as buffer:

                image.save(
                    buffer,
                    format="PNG",
                )

                content = buffer.getvalue()

        self.image_path.write_bytes(
            content
        )

        with self.assertRaises(ValueError):

            self.load_image()

    def test_invalid_exif_orientation(self):
        """Refuser une orientation incompatible."""

        content = self.create_jpeg(
            orientation=6
        )

        with self.assertRaises(ValueError):

            decode_verified_jpeg(
                content,
                self.width,
                self.height,
            )

    def test_valid_exif_orientation(self):
        """Accepter l'orientation originale."""

        content = self.create_jpeg(
            orientation=1
        )

        with decode_verified_jpeg(
            content,
            self.width,
            self.height,
        ) as image:

            self.assertEqual(
                image.size,
                (self.width, self.height),
            )

    def test_truncated_loading_enabled(self):
        """Refuser le mode de décodage permissif."""

        with patch.object(
            ImageFile,
            "LOAD_TRUNCATED_IMAGES",
            True,
        ):

            with self.assertRaises(RuntimeError):

                decode_verified_jpeg(
                    self.jpeg_content,
                    self.width,
                    self.height,
                )

    def test_expected_pixel_limit(self):
        """Refuser des dimensions attendues excessives."""

        with self.assertRaises(ValueError):

            decode_verified_jpeg(
                self.jpeg_content,
                100_000,
                100_000,
            )

    def test_decoded_pixel_limit(self):
        """Vérifier la limite des pixels physiques."""

        with Image.open(
            io.BytesIO(self.jpeg_content)
        ) as image:

            with patch(
                "src.false_alarms.roi_extractor.MAX_IMAGE_PIXELS",
                100,
            ):

                with self.assertRaises(ValueError):

                    validate_jpeg_properties(
                        image,
                        self.width,
                        self.height,
                    )

    # =====================================================
    # 6. Chargement de VerifiedImage
    # =====================================================

    def test_load_verified_image(self):
        """Construire une image vérifiée complète."""

        verified = self.load_image()

        self.assertIsInstance(
            verified,
            VerifiedImage,
        )

        self.assertEqual(
            verified.image_path,
            self.candidate.image_path,
        )

        self.assertEqual(
            verified.content,
            self.jpeg_content,
        )

        self.assertEqual(
            verified.image_sha256,
            hashlib.sha256(
                self.jpeg_content
            ).hexdigest(),
        )

        self.assertEqual(
            (verified.width, verified.height),
            (self.width, self.height),
        )

    def test_expected_image_hash(self):
        """Accepter une empreinte de référence correcte."""

        expected = hashlib.sha256(
            self.jpeg_content
        ).hexdigest()

        verified = self.load_image(
            expected_image_sha256=expected
        )

        self.assertEqual(
            verified.image_sha256,
            expected,
        )

    def test_expected_image_hash_mismatch(self):
        """Refuser une empreinte différente."""

        with self.assertRaises(ValueError):

            self.load_image(
                expected_image_sha256="0" * 64
            )

    def test_invalid_expected_image_hash(self):
        """Refuser une référence SHA-256 mal formée."""

        with self.assertRaises(ValueError):

            self.load_image(
                expected_image_sha256="invalid"
            )

    def test_verified_image_immutable(self):
        """Interdire la modification directe des champs."""

        verified = self.load_image()

        with self.assertRaises(FrozenInstanceError):

            verified.width = 100

    def test_decode_verified_image(self):
        """Décoder les octets conservés en mémoire."""

        verified = self.load_image()

        with decode_verified_image(
            verified
        ) as image:

            self.assertEqual(
                image.size,
                (self.width, self.height),
            )

    def test_verified_image_modified_content(self):
        """Détecter une modification des octets conservés."""

        verified = self.load_image()

        invalid = replace(
            verified,
            content=b"modified",
        )

        with self.assertRaises(ValueError):

            decode_verified_image(
                invalid
            )

    def test_verified_image_modified_hash(self):
        """Détecter une empreinte incohérente."""

        verified = self.load_image()

        invalid = replace(
            verified,
            image_sha256="0" * 64,
        )

        with self.assertRaises(ValueError):

            decode_verified_image(
                invalid
            )

    # =====================================================
    # 7. Géométrie des régions
    # =====================================================

    def test_valid_crop_box(self):
        """Accepter une région entière valide."""

        validate_crop_box(
            (10, 20, 100, 150),
            self.width,
            self.height,
        )

    def test_invalid_crop_boxes(self):
        """Refuser les coordonnées entières invalides."""

        boxes = (
            (-1, 0, 10, 10),
            (0, -1, 10, 10),
            (10, 10, 10, 20),
            (10, 10, 20, 10),
            (20, 20, 10, 10),
            (0, 0, 321, 240),
            (0, 0, 320, 241),
            (0.5, 0, 10, 10),
            (False, 0, 10, 10),
            (0, 0, 10),
            [0, 0, 10, 10],
        )

        for box in boxes:

            with self.subTest(box=box):

                with self.assertRaises(ValueError):

                    validate_crop_box(
                        box,
                        self.width,
                        self.height,
                    )

    def test_invalid_crop_dimensions(self):
        """Refuser une géométrie sans dimensions valides."""

        with self.assertRaises(ValueError):

            validate_crop_box(
                (0, 0, 10, 10),
                0,
                self.height,
            )

    def test_fractional_box_rounding(self):
        """Arrondir les coordonnées vers l'extérieur."""

        result = compute_crop_box(
            self.candidate.box,
            self.width,
            self.height,
        )

        self.assertEqual(
            result,
            (40, 30, 141, 111),
        )

    def test_integer_box_preserved(self):
        """Conserver les coordonnées déjà entières."""

        result = compute_crop_box(
            (10, 20, 100, 150),
            self.width,
            self.height,
        )

        self.assertEqual(
            result,
            (10, 20, 100, 150),
        )

    def test_full_image_box(self):
        """Accepter une ROI couvrant toute l'image."""

        result = compute_crop_box(
            (0, 0, self.width, self.height),
            self.width,
            self.height,
        )

        self.assertEqual(
            result,
            (0, 0, self.width, self.height),
        )

    def test_subpixel_box(self):
        """Conserver une région positive inférieure à un pixel."""

        result = compute_crop_box(
            (10.1, 20.1, 10.2, 20.2),
            self.width,
            self.height,
        )

        self.assertEqual(
            result,
            (10, 20, 11, 21),
        )

    def test_invalid_float_boxes(self):
        """Refuser les valeurs non finies et hors limites."""

        boxes = (
            (math.nan, 0, 10, 10),
            (0, 0, math.inf, 10),
            (-0.1, 0, 10, 10),
            (0, 0, 320.1, 240),
            (0, 0, 10, 240.1),
            (10, 10, 10, 20),
            (False, 0, 10, 10),
            ("0", 0, 10, 10),
            (0, 0, 10),
        )

        for box in boxes:

            with self.subTest(box=box):

                with self.assertRaises(ValueError):

                    compute_crop_box(
                        box,
                        self.width,
                        self.height,
                    )

    # =====================================================
    # 8. Calcul du contexte
    # =====================================================

    def test_valid_context_ratios(self):
        """Accepter les ratios dans l'intervalle autorisé."""

        for ratio in (0, 0.25, 1, 2):

            with self.subTest(ratio=ratio):

                self.assertEqual(
                    validate_context_ratio(ratio),
                    float(ratio),
                )

    def test_invalid_context_ratios(self):
        """Refuser les ratios non numériques ou hors limites."""

        for ratio in (
            -0.1,
            2.1,
            True,
            False,
            None,
            "0.25",
            math.nan,
            math.inf,
            -math.inf,
        ):

            with self.subTest(ratio=ratio):

                with self.assertRaises(ValueError):

                    validate_context_ratio(
                        ratio
                    )

    def test_default_context_box(self):
        """Calculer une marge de 25 % par côté."""

        result = compute_context_box(
            (40, 30, 141, 111),
            self.width,
            self.height,
        )

        self.assertEqual(
            result,
            (14, 9, 167, 132),
        )

    def test_zero_context_ratio(self):
        """Conserver la ROI si la marge est nulle."""

        box = (40, 30, 141, 111)

        result = compute_context_box(
            box,
            self.width,
            self.height,
            context_ratio=0,
        )

        self.assertEqual(
            result,
            box,
        )

    def test_context_clipping_top_left(self):
        """Limiter le contexte aux bords supérieur et gauche."""

        result = compute_context_box(
            (0, 0, 100, 80),
            self.width,
            self.height,
            context_ratio=0.25,
        )

        self.assertEqual(
            result,
            (0, 0, 125, 100),
        )

    def test_context_clipping_bottom_right(self):
        """Limiter le contexte aux bords inférieur et droit."""

        result = compute_context_box(
            (220, 160, 320, 240),
            self.width,
            self.height,
            context_ratio=0.25,
        )

        self.assertEqual(
            result,
            (195, 140, 320, 240),
        )

    def test_context_full_image(self):
        """Ne jamais dépasser une image entière."""

        box = (
            0,
            0,
            self.width,
            self.height,
        )

        result = compute_context_box(
            box,
            self.width,
            self.height,
            context_ratio=2,
        )

        self.assertEqual(
            result,
            box,
        )

    # =====================================================
    # 9. Encodage PNG et extraction des pixels
    # =====================================================

    def test_png_encoding(self):
        """Produire un PNG RGB sans perte."""

        with Image.new(
            "RGB",
            (30, 20),
            (100, 150, 200),
        ) as original:

            content = encode_image_png(
                original
            )

            with self.decode_png(
                content
            ) as decoded:

                self.assertEqual(
                    decoded.size,
                    original.size,
                )

                self.assertEqual(
                    decoded.tobytes(),
                    original.tobytes(),
                )

    def test_png_invalid_mode(self):
        """Refuser une image non RGB."""

        with Image.new(
            "L",
            (30, 20),
        ) as image:

            with self.assertRaises(ValueError):

                encode_image_png(
                    image
                )

    def test_png_invalid_type(self):
        """Refuser un objet qui n'est pas une image."""

        with self.assertRaises(ValueError):

            encode_image_png(
                b"invalid"
            )

    def test_png_size_limit(self):
        """Appliquer la limite des résultats encodés."""

        with Image.new(
            "RGB",
            (30, 20),
        ) as image:

            with patch(
                "src.false_alarms.roi_extractor.MAX_PNG_BYTES",
                10,
            ):

                with self.assertRaises(ValueError):

                    encode_image_png(
                        image
                    )

    def test_crop_region_dimensions(self):
        """Vérifier les dimensions de la région extraite."""

        with Image.new(
            "RGB",
            (320, 240),
        ) as image:

            with crop_image_region(
                image,
                (40, 30, 141, 111),
            ) as region:

                self.assertEqual(
                    region.size,
                    (101, 81),
                )

    def test_crop_region_pixels(self):
        """Conserver exactement les pixels sélectionnés."""

        with decode_verified_jpeg(
            self.jpeg_content,
            self.width,
            self.height,
        ) as image:

            box = (40, 30, 141, 111)

            with image.crop(box) as expected:

                with crop_image_region(
                    image,
                    box,
                ) as actual:

                    self.assertEqual(
                        actual.tobytes(),
                        expected.tobytes(),
                    )

    def test_crop_region_independent(self):
        """Ne pas modifier les pixels de l'image source."""

        with Image.new(
            "RGB",
            (100, 100),
            (10, 20, 30),
        ) as image:

            before = image.tobytes()

            with crop_image_region(
                image,
                (10, 10, 50, 50),
            ) as region:

                region.putpixel(
                    (0, 0),
                    (255, 255, 255),
                )

            self.assertEqual(
                image.tobytes(),
                before,
            )

    def test_crop_region_invalid_box(self):
        """Refuser une région hors image."""

        with Image.new(
            "RGB",
            (100, 100),
        ) as image:

            with self.assertRaises(ValueError):

                crop_image_region(
                    image,
                    (0, 0, 101, 100),
                )

    # =====================================================
    # 10. Image globale annotée
    # =====================================================

    def test_draw_region_box(self):
        """Dessiner un rectangle aux coordonnées attendues."""

        with Image.new(
            "RGB",
            (100, 100),
            (0, 0, 0),
        ) as image:

            draw_region_box(
                image,
                (10, 10, 50, 50),
                ROI_COLOR,
                2,
            )

            self.assertEqual(
                image.getpixel((10, 10)),
                ROI_COLOR,
            )

            self.assertEqual(
                image.getpixel((49, 49)),
                ROI_COLOR,
            )

            self.assertEqual(
                image.getpixel((50, 50)),
                (0, 0, 0),
            )

    def test_invalid_rectangle_line_width(self):
        """Refuser une épaisseur de trait invalide."""

        with Image.new(
            "RGB",
            (100, 100),
        ) as image:

            with self.assertRaises(ValueError):

                draw_region_box(
                    image,
                    (10, 10, 50, 50),
                    ROI_COLOR,
                    0,
                )

    def test_overview_preserves_source(self):
        """Dessiner uniquement sur une copie."""

        with Image.new(
            "RGB",
            (320, 240),
            (0, 0, 0),
        ) as image:

            before = image.tobytes()

            with create_overview_image(
                image,
                (40, 30, 141, 111),
                (14, 9, 167, 132),
            ) as overview:

                self.assertNotEqual(
                    overview.tobytes(),
                    before,
                )

            self.assertEqual(
                image.tobytes(),
                before,
            )

    def test_overview_maximum_dimensions(self):
        """Limiter la taille de l'image globale."""

        with Image.new(
            "RGB",
            (2000, 1500),
        ) as image:

            with create_overview_image(
                image,
                (100, 100, 300, 300),
                (50, 50, 350, 350),
            ) as overview:

                self.assertEqual(
                    overview.size,
                    MAX_OVERVIEW_SIZE,
                )

    def test_overview_no_upscaling(self):
        """Ne pas agrandir une petite image."""

        with Image.new(
            "RGB",
            (320, 240),
        ) as image:

            with create_overview_image(
                image,
                (40, 30, 141, 111),
                (14, 9, 167, 132),
            ) as overview:

                self.assertEqual(
                    overview.size,
                    (320, 240),
                )

    def test_overview_invalid_context(self):
        """Refuser un contexte qui ne contient pas la ROI."""

        with Image.new(
            "RGB",
            (320, 240),
        ) as image:

            with self.assertRaises(ValueError):

                create_overview_image(
                    image,
                    (40, 30, 141, 111),
                    (50, 40, 100, 100),
                )

    def test_overview_equal_context(self):
        """Accepter un contexte identique à la ROI."""

        box = (40, 30, 141, 111)

        with Image.new(
            "RGB",
            (320, 240),
        ) as image:

            with create_overview_image(
                image,
                box,
                box,
            ) as overview:

                self.assertEqual(
                    overview.getpixel((40, 30)),
                    ROI_COLOR,
                )

    # =====================================================
    # 11. Association candidat et image vérifiée
    # =====================================================

    def test_valid_verified_image_binding(self):
        """Accepter une association cohérente."""

        verified = self.load_image()

        validate_verified_image_binding(
            self.loaded,
            verified,
        )

    def test_verified_image_path_mismatch(self):
        """Refuser une image provenant d'un autre chemin."""

        verified = replace(
            self.load_image(),
            image_path="other/image.jpg",
        )

        with self.assertRaises(ValueError):

            validate_verified_image_binding(
                self.loaded,
                verified,
            )

    def test_verified_image_dimension_mismatch(self):
        """Refuser des dimensions incohérentes."""

        verified = replace(
            self.load_image(),
            width=self.width + 1,
        )

        with self.assertRaises(ValueError):

            validate_verified_image_binding(
                self.loaded,
                verified,
            )

    def test_verified_image_binding_hash_mismatch(self):
        """Refuser un contenu modifié après vérification."""

        verified = replace(
            self.load_image(),
            content=b"modified",
        )

        with self.assertRaises(ValueError):

            validate_verified_image_binding(
                self.loaded,
                verified,
            )

    # =====================================================
    # 12. Tests fonctionnels du pipeline complet
    # =====================================================

    def test_complete_roi_extraction(self):
        """Extraire les trois représentations visuelles."""

        result = self.extract()

        self.assertIsInstance(
            result,
            ExtractedROI,
        )

        self.assertEqual(
            result.roi_version,
            ROI_VERSION,
        )

        self.assertEqual(
            result.original_box,
            self.candidate.box,
        )

        self.assertEqual(
            result.crop_box,
            (40, 30, 141, 111),
        )

        self.assertEqual(
            result.context_box,
            (14, 9, 167, 132),
        )

        for content in (
            result.roi_png,
            result.context_png,
            result.overview_png,
        ):

            self.assertTrue(
                content.startswith(
                    b"\x89PNG\r\n\x1a\n"
                )
            )

    def test_extracted_roi_dimensions(self):
        """Vérifier les dimensions des trois PNG."""

        result = self.extract()

        for content, expected in (
            (result.roi_png, (101, 81)),
            (result.context_png, (153, 123)),
            (result.overview_png, (320, 240)),
        ):

            with self.decode_png(
                content
            ) as image:

                self.assertEqual(
                    image.size,
                    expected,
                )

    def test_extracted_roi_pixel_preservation(self):
        """Comparer la ROI aux pixels du JPEG décodé."""

        result = self.extract()

        with decode_verified_jpeg(
            self.jpeg_content,
            self.width,
            self.height,
        ) as original:

            with original.crop(
                result.crop_box
            ) as expected:

                with self.decode_png(
                    result.roi_png
                ) as actual:

                    self.assertEqual(
                        actual.tobytes(),
                        expected.tobytes(),
                    )

    def test_context_pixel_preservation(self):
        """Comparer le contexte aux pixels originaux."""

        result = self.extract()

        with decode_verified_jpeg(
            self.jpeg_content,
            self.width,
            self.height,
        ) as original:

            with original.crop(
                result.context_box
            ) as expected:

                with self.decode_png(
                    result.context_png
                ) as actual:

                    self.assertEqual(
                        actual.tobytes(),
                        expected.tobytes(),
                    )

    def test_extracted_roi_provenance(self):
        """Conserver les identifiants et toutes les empreintes."""

        result = self.extract()

        self.assertEqual(
            result.candidate_id,
            self.loaded.candidate_id,
        )

        self.assertEqual(
            result.image_path,
            self.candidate.image_path,
        )

        self.assertEqual(
            result.image_sha256,
            hashlib.sha256(
                self.jpeg_content
            ).hexdigest(),
        )

        for field in (
            "mining_report_sha256",
            "manifest_sha256",
            "predictions_sha256",
            "prediction_source",
        ):

            self.assertEqual(
                getattr(result, field),
                getattr(self.loaded, field),
            )

        self.assertEqual(
            result.split,
            DatasetSplit.TRAIN,
        )

    def test_synthetic_provenance_preserved(self):
        """Ne pas transformer une prédiction synthétique en M2."""

        result = self.extract()

        self.assertEqual(
            result.prediction_source,
            "synthetic",
        )

    def test_declared_m2_provenance_preserved(self):
        """Conserver la provenance M2 déclarée dans la fixture."""

        loaded = replace(
            self.loaded,
            prediction_source="m2",
        )

        result = self.extract(
            loaded=loaded
        )

        self.assertEqual(
            result.prediction_source,
            "m2",
        )

    def test_extracted_roi_immutable(self):
        """Interdire la modification directe du résultat."""

        result = self.extract()

        with self.assertRaises(FrozenInstanceError):

            result.image_sha256 = "0" * 64

    def test_extraction_reproducibility(self):
        """Obtenir les mêmes résultats avec les mêmes entrées."""

        first = self.extract()
        second = self.extract()

        self.assertEqual(
            first,
            second,
        )

    def test_extraction_preserves_original_file(self):
        """Ne modifier ni les octets ni la date du fichier."""

        before_content = self.image_path.read_bytes()

        before_metadata = self.image_path.stat()

        self.extract()

        after_content = self.image_path.read_bytes()

        after_metadata = self.image_path.stat()

        self.assertEqual(
            before_content,
            after_content,
        )

        self.assertEqual(
            before_metadata.st_mtime_ns,
            after_metadata.st_mtime_ns,
        )

    def test_extraction_creates_no_files(self):
        """Ne produire aucun fichier intermédiaire."""

        before = sorted(
            path.relative_to(self.root).as_posix()
            for path in self.root.rglob("*")
        )

        self.extract()

        after = sorted(
            path.relative_to(self.root).as_posix()
            for path in self.root.rglob("*")
        )

        self.assertEqual(
            before,
            after,
        )

    def test_extraction_from_verified_bytes(self):
        """Extraire une ROI sans relire le fichier physique."""

        verified = self.load_image()

        # Supprimer uniquement le fichier temporaire de test.
        self.image_path.unlink()

        result = extract_verified_roi(
            self.loaded,
            verified,
        )

        self.assertEqual(
            result.image_sha256,
            verified.image_sha256,
        )

    def test_extraction_with_zero_context(self):
        """Produire un contexte identique à la ROI."""

        result = self.extract(
            context_ratio=0
        )

        self.assertEqual(
            result.crop_box,
            result.context_box,
        )

        self.assertEqual(
            result.roi_png,
            result.context_png,
        )

    def test_extraction_with_expected_hash(self):
        """Utiliser une empreinte de référence correcte."""

        expected = hashlib.sha256(
            self.jpeg_content
        ).hexdigest()

        result = self.extract(
            expected_image_sha256=expected
        )

        self.assertEqual(
            result.image_sha256,
            expected,
        )

    def test_extraction_rejects_wrong_hash(self):
        """Bloquer l'extraction si l'empreinte est incorrecte."""

        with self.assertRaises(ValueError):

            self.extract(
                expected_image_sha256="0" * 64
            )

    def test_extraction_invalid_ratio_before_io(self):
        """Valider la configuration avant la lecture disque."""

        with patch(
            "src.false_alarms.roi_extractor.load_verified_image"
        ) as loader:

            with self.assertRaises(ValueError):

                self.extract(
                    context_ratio=-1
                )

            loader.assert_not_called()

    def test_complete_validation_extraction(self):
        """Tester une extraction complète dans VAL."""

        sequence = "20230101_FIRE_rm-n-mobo-c"

        filename = "1672531200_+00060.jpg"

        directory = self.root / sequence

        directory.mkdir()

        (directory / filename).write_bytes(
            self.jpeg_content
        )

        loaded = self.replace_candidate(
            sequence_id=sequence,
            image_path=f"{sequence}/{filename}",
            relative_seconds=60,
            split=DatasetSplit.VAL,
        )

        result = self.extract(
            loaded=loaded
        )

        self.assertEqual(
            result.split,
            DatasetSplit.VAL,
        )


# =========================================================
# 13. Exécution directe des tests
# =========================================================

if __name__ == "__main__":

    unittest.main(
        verbosity=2
    )
