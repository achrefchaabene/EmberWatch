
"""
Tests unitaires du module coordinate_transform.

Objectifs :
- vérifier la transformation identité ;
- vérifier les conversions de coordonnées TRAIN ;
- préserver la confiance M2 ;
- rejeter les dimensions et coordonnées invalides ;
- garantir la traçabilité des transformations ;
- empêcher les conversions sans provenance vérifiée.
"""

import math
import unittest

from src.false_alarms.coordinate_transform import (
    COORDINATE_TRANSFORM_VERSION,
    CoordinateFrame,
    ImageDimensions,
    BoundingBox,
    CoordinateTransform,
    validate_box_bounds,
    transform_box_to_original,
    transform_boxes_to_original,
    validate_finite_number,
)


class TestImageDimensions(unittest.TestCase):
    """Tester le contrat des dimensions d'image."""

    def test_valid_dimensions(self):
        """Accepter des dimensions entières positives."""

        dimensions = ImageDimensions(3072, 2048)

        self.assertEqual(dimensions.width, 3072)
        self.assertEqual(dimensions.height, 2048)

    def test_dimensions_area(self):
        """Vérifier le calcul de la surface."""

        dimensions = ImageDimensions(3072, 2048)

        self.assertEqual(
            dimensions.area,
            6291456,
        )

    def test_dimensions_as_tuple(self):
        """Vérifier la représentation sous forme de tuple."""

        dimensions = ImageDimensions(2048, 1536)

        self.assertEqual(
            dimensions.as_tuple(),
            (2048, 1536),
        )

    def test_zero_dimensions_rejected(self):
        """Refuser les dimensions nulles."""

        for width, height in [(0, 100), (100, 0)]:

            with self.subTest(width=width, height=height):

                with self.assertRaises(ValueError):
                    ImageDimensions(width, height)

    def test_negative_dimensions_rejected(self):
        """Refuser les dimensions négatives."""

        with self.assertRaises(ValueError):
            ImageDimensions(-100, 200)

    def test_float_dimensions_rejected(self):
        """Refuser les dimensions décimales."""

        with self.assertRaises(TypeError):
            ImageDimensions(1536.0, 1024)

    def test_boolean_dimensions_rejected(self):
        """Refuser les booléens comme dimensions."""

        with self.assertRaises(TypeError):
            ImageDimensions(True, 1024)

    def test_string_dimensions_rejected(self):
        """Refuser les dimensions sous forme de texte."""

        with self.assertRaises(TypeError):
            ImageDimensions("1536", 1024)


class TestFiniteNumber(unittest.TestCase):
    """Tester la validation des valeurs numériques."""

    def test_integer_number(self):
        """Accepter un entier valide."""

        self.assertEqual(
            validate_finite_number(100, "x"),
            100.0,
        )

    def test_float_number(self):
        """Accepter une valeur décimale valide."""

        self.assertEqual(
            validate_finite_number(100.5, "x"),
            100.5,
        )

    def test_nonfinite_numbers_rejected(self):
        """Refuser NaN et les valeurs infinies."""

        for value in [
            math.nan,
            math.inf,
            -math.inf,
        ]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):
                    validate_finite_number(value, "x")

    def test_invalid_number_types_rejected(self):
        """Refuser les types non numériques."""

        for value in [True, False, "100", None]:

            with self.subTest(value=value):

                with self.assertRaises(TypeError):
                    validate_finite_number(value, "x")

    def test_integer_overflow_rejected(self):
        """Refuser un entier non convertible en float fini."""

        with self.assertRaises(ValueError):
            validate_finite_number(10**1000, "x")


class TestBoundingBox(unittest.TestCase):
    """Tester la structure et la géométrie des boxes."""

    def test_valid_box(self):
        """Accepter une box valide."""

        box = BoundingBox(
            100,
            200,
            300,
            400,
            0.85,
        )

        self.assertEqual(
            box.as_tuple(),
            (100.0, 200.0, 300.0, 400.0, 0.85),
        )

    def test_box_geometry(self):
        """Vérifier les features géométriques."""

        box = BoundingBox(
            100, 200, 500, 400, 0.85
        )

        self.assertEqual(box.width, 400)
        self.assertEqual(box.height, 200)
        self.assertEqual(box.area, 80000)
        self.assertEqual(box.aspect_ratio, 2.0)

    def test_box_from_list(self):
        """Construire une box depuis le JSONL M2."""

        values = [
            100, 200, 300, 400, 0.85
        ]

        box = BoundingBox.from_sequence(values)

        self.assertEqual(
            box.as_tuple(),
            tuple(values),
        )

    def test_box_from_tuple(self):
        """Accepter également un tuple valide."""

        values = (
            100, 200, 300, 400, 0.85
        )

        box = BoundingBox.from_sequence(values)

        self.assertEqual(
            box.as_tuple(),
            values,
        )

    def test_wrong_box_length_rejected(self):
        """Refuser les boxes incomplètes ou trop longues."""

        for values in [
            [],
            [100, 200, 300, 400],
            [100, 200, 300, 400, 0.85, 1],
        ]:

            with self.subTest(values=values):

                with self.assertRaises(ValueError):
                    BoundingBox.from_sequence(values)

    def test_wrong_box_container_rejected(self):
        """Refuser une structure autre qu'une liste ou un tuple."""

        with self.assertRaises(TypeError):
            BoundingBox.from_sequence("invalid")

    def test_negative_coordinates_rejected(self):
        """Refuser les coordonnées négatives."""

        for values in [
            (-1, 20, 100, 200, 0.8),
            (10, -1, 100, 200, 0.8),
        ]:

            with self.subTest(values=values):

                with self.assertRaises(ValueError):
                    BoundingBox(*values)

    def test_degenerate_boxes_rejected(self):
        """Refuser les boxes de surface nulle ou inversées."""

        for values in [
            (100, 200, 100, 400, 0.8),
            (100, 200, 300, 200, 0.8),
            (300, 200, 100, 400, 0.8),
            (100, 400, 300, 200, 0.8),
        ]:

            with self.subTest(values=values):

                with self.assertRaises(ValueError):
                    BoundingBox(*values)

    def test_invalid_confidence_rejected(self):
        """Refuser les scores hors de [0, 1]."""

        for confidence in [-0.01, 1.01]:

            with self.subTest(confidence=confidence):

                with self.assertRaises(ValueError):
                    BoundingBox(
                        100, 200, 300, 400,
                        confidence,
                    )

    def test_confidence_boundaries(self):
        """Accepter les scores limites 0 et 1."""

        for confidence in [0, 1]:

            with self.subTest(confidence=confidence):

                box = BoundingBox(
                    100, 200, 300, 400,
                    confidence,
                )

                self.assertEqual(
                    box.confidence,
                    confidence,
                )

    def test_nonfinite_coordinates_rejected(self):
        """Refuser les coordonnées non finies."""

        for value in [math.nan, math.inf, -math.inf]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):
                    BoundingBox(
                        value, 20, 100, 200, 0.8
                    )

    def test_nonfinite_confidence_rejected(self):
        """Refuser une confiance NaN ou infinie."""

        for value in [math.nan, math.inf, -math.inf]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):
                    BoundingBox(
                        10, 20, 100, 200, value
                    )


class TestBoxBounds(unittest.TestCase):
    """Tester les limites physiques déclarées."""

    def setUp(self):

        self.dimensions = ImageDimensions(
            3072, 2048
        )

    def test_valid_box_bounds(self):
        """Accepter une box contenue dans l'image."""

        box = BoundingBox(
            100, 200, 300, 400, 0.85
        )

        self.assertIsNone(
            validate_box_bounds(
                box,
                self.dimensions,
            )
        )

    def test_full_image_box(self):
        """Accepter une box couvrant toute l'image."""

        box = BoundingBox(
            0, 0, 3072, 2048, 0.85
        )

        self.assertIsNone(
            validate_box_bounds(
                box,
                self.dimensions,
            )
        )

    def test_horizontal_overflow_rejected(self):
        """Refuser un dépassement horizontal."""

        box = BoundingBox(
            0, 0, 3072.1, 2048, 0.85
        )

        with self.assertRaises(ValueError):
            validate_box_bounds(
                box,
                self.dimensions,
            )

    def test_vertical_overflow_rejected(self):
        """Refuser un dépassement vertical."""

        box = BoundingBox(
            0, 0, 3072, 2048.1, 0.85
        )

        with self.assertRaises(ValueError):
            validate_box_bounds(
                box,
                self.dimensions,
            )

    def test_invalid_box_type_rejected(self):
        """Refuser un objet qui n'est pas une BoundingBox."""

        with self.assertRaises(TypeError):
            validate_box_bounds(
                [0, 0, 100, 200, 0.85],
                self.dimensions,
            )

    def test_invalid_dimensions_type_rejected(self):
        """Refuser des dimensions non validées."""

        box = BoundingBox(
            0, 0, 100, 200, 0.85
        )

        with self.assertRaises(TypeError):
            validate_box_bounds(
                box,
                (3072, 2048),
            )


class TestCoordinateTransform(unittest.TestCase):
    """Tester le contrat de transformation."""

    def test_original_frame_identity(self):
        """Vérifier le repère original VAL."""

        dimensions = ImageDimensions(3072, 2048)

        transform = CoordinateTransform(
            source_frame=CoordinateFrame.ORIGINAL,
            source_dimensions=dimensions,
            original_dimensions=dimensions,
        )

        self.assertTrue(transform.is_identity)
        self.assertEqual(transform.scale_x, 1.0)
        self.assertEqual(transform.scale_y, 1.0)

    def test_original_dimension_mismatch_rejected(self):
        """Refuser une identité avec dimensions différentes."""

        with self.assertRaises(ValueError):

            CoordinateTransform(
                source_frame=CoordinateFrame.ORIGINAL,
                source_dimensions=ImageDimensions(
                    1536, 1024
                ),
                original_dimensions=ImageDimensions(
                    3072, 2048
                ),
            )

    def test_unknown_frame_rejected(self):
        """Refuser un repère non reconnu."""

        with self.assertRaises(TypeError):

            CoordinateTransform(
                source_frame="unknown_frame",
                source_dimensions=ImageDimensions(
                    1536, 1024
                ),
                original_dimensions=ImageDimensions(
                    3072, 2048
                ),
                direct_resize_verified=True,
            )

    def test_unverified_resize_rejected(self):
        """Refuser un redimensionnement non documenté."""

        with self.assertRaises(ValueError):

            CoordinateTransform(
                source_frame=CoordinateFrame.RESIZED,
                source_dimensions=ImageDimensions(
                    1536, 1024
                ),
                original_dimensions=ImageDimensions(
                    3072, 2048
                ),
            )

    def test_invalid_provenance_type_rejected(self):
        """Refuser un statut de provenance non booléen."""

        with self.assertRaises(TypeError):

            CoordinateTransform(
                source_frame=CoordinateFrame.RESIZED,
                source_dimensions=ImageDimensions(
                    1536, 1024
                ),
                original_dimensions=ImageDimensions(
                    3072, 2048
                ),
                direct_resize_verified="True",
            )

    def test_missing_source_dimensions_rejected(self):
        """Refuser les dimensions sources inconnues."""

        with self.assertRaises(TypeError):

            CoordinateTransform(
                source_frame=CoordinateFrame.RESIZED,
                source_dimensions=None,
                original_dimensions=ImageDimensions(
                    3072, 2048
                ),
                direct_resize_verified=True,
            )

    def test_missing_original_dimensions_rejected(self):
        """Refuser les dimensions originales inconnues."""

        with self.assertRaises(TypeError):

            CoordinateTransform(
                source_frame=CoordinateFrame.RESIZED,
                source_dimensions=ImageDimensions(
                    1536, 1024
                ),
                original_dimensions=None,
                direct_resize_verified=True,
            )

    def test_scale_factor_two(self):
        """Vérifier le facteur x2 pour une image 3072x2048."""

        transform = CoordinateTransform(
            source_frame=CoordinateFrame.RESIZED,
            source_dimensions=ImageDimensions(
                1536, 1024
            ),
            original_dimensions=ImageDimensions(
                3072, 2048
            ),
            direct_resize_verified=True,
        )

        self.assertEqual(transform.scale_x, 2.0)
        self.assertEqual(transform.scale_y, 2.0)
        self.assertFalse(transform.is_identity)

    def test_scale_factor_four_thirds(self):
        """Vérifier le facteur 4/3 pour une image 2048x1536."""

        transform = CoordinateTransform(
            source_frame=CoordinateFrame.RESIZED,
            source_dimensions=ImageDimensions(
                1536, 1152
            ),
            original_dimensions=ImageDimensions(
                2048, 1536
            ),
            direct_resize_verified=True,
        )

        self.assertAlmostEqual(
            transform.scale_x,
            4 / 3,
        )

        self.assertAlmostEqual(
            transform.scale_y,
            4 / 3,
        )

    def test_transform_metadata(self):
        """Vérifier les métadonnées de traçabilité."""

        transform = CoordinateTransform(
            source_frame=CoordinateFrame.RESIZED,
            source_dimensions=ImageDimensions(
                1536, 1024
            ),
            original_dimensions=ImageDimensions(
                3072, 2048
            ),
            direct_resize_verified=True,
        )

        metadata = transform.to_metadata()

        self.assertEqual(
            metadata["transform_version"],
            COORDINATE_TRANSFORM_VERSION,
        )

        self.assertEqual(
            metadata["source_frame"],
            "resized_image_pixels",
        )

        self.assertEqual(
            metadata["target_frame"],
            "original_image_pixels",
        )

        self.assertEqual(metadata["source_width"], 1536)
        self.assertEqual(metadata["source_height"], 1024)
        self.assertEqual(metadata["original_width"], 3072)
        self.assertEqual(metadata["original_height"], 2048)
        self.assertEqual(metadata["scale_x"], 2.0)
        self.assertEqual(metadata["scale_y"], 2.0)

        self.assertTrue(
            metadata["direct_resize_verified"]
        )

        self.assertFalse(
            metadata["identity_transform"]
        )


class TestBoxTransformation(unittest.TestCase):
    """Tester la conversion effective des coordonnées."""

    def test_identity_preserves_box(self):
        """Préserver exactement une box VAL originale."""

        box = BoundingBox(
            1466.0, 924.3, 1589.7, 1012.2,
            0.3895,
        )

        dimensions = ImageDimensions(3072, 2048)

        transform = CoordinateTransform(
            source_frame=CoordinateFrame.ORIGINAL,
            source_dimensions=dimensions,
            original_dimensions=dimensions,
        )

        result = transform_box_to_original(
            box,
            transform,
        )

        self.assertEqual(result, box)
        self.assertIs(result, box)

    def test_transform_factor_two(self):
        """Convertir une box avec un facteur x2."""

        box = BoundingBox(
            100, 200, 300, 400, 0.85
        )

        transform = CoordinateTransform(
            source_frame=CoordinateFrame.RESIZED,
            source_dimensions=ImageDimensions(
                1536, 1024
            ),
            original_dimensions=ImageDimensions(
                3072, 2048
            ),
            direct_resize_verified=True,
        )

        result = transform_box_to_original(
            box,
            transform,
        )

        self.assertEqual(
            result.as_tuple(),
            (200, 400, 600, 800, 0.85),
        )

    def test_transform_factor_four_thirds(self):
        """Convertir sans utiliser un facteur x2 incorrect."""

        box = BoundingBox(
            150, 300, 450, 600, 0.85
        )

        transform = CoordinateTransform(
            source_frame=CoordinateFrame.RESIZED,
            source_dimensions=ImageDimensions(
                1536, 1152
            ),
            original_dimensions=ImageDimensions(
                2048, 1536
            ),
            direct_resize_verified=True,
        )

        result = transform_box_to_original(
            box,
            transform,
        )

        expected = (
            200, 400, 600, 800, 0.85
        )

        for actual, target in zip(
            result.as_tuple(),
            expected,
        ):
            self.assertAlmostEqual(actual, target)

    def test_asymmetric_scale_factors(self):
        """Tester indépendamment les facteurs X et Y."""

        box = BoundingBox(
            100, 100, 200, 200, 0.85
        )

        transform = CoordinateTransform(
            source_frame=CoordinateFrame.RESIZED,
            source_dimensions=ImageDimensions(
                1000, 500
            ),
            original_dimensions=ImageDimensions(
                2000, 1500
            ),
            direct_resize_verified=True,
        )

        result = transform_box_to_original(
            box,
            transform,
        )

        self.assertEqual(
            result.as_tuple(),
            (200, 300, 400, 600, 0.85),
        )

    def test_confidence_preserved_exactly(self):
        """Ne jamais modifier le score M2."""

        confidence = 0.7549112439155579

        box = BoundingBox(
            100, 200, 300, 400,
            confidence,
        )

        transform = CoordinateTransform(
            source_frame=CoordinateFrame.RESIZED,
            source_dimensions=ImageDimensions(
                1536, 1024
            ),
            original_dimensions=ImageDimensions(
                3072, 2048
            ),
            direct_resize_verified=True,
        )

        result = transform_box_to_original(
            box,
            transform,
        )

        self.assertEqual(
            result.confidence,
            confidence,
        )

    def test_full_frame_boundary_preserved(self):
        """Préserver exactement les bords de l'image."""

        box = BoundingBox(
            0, 0, 1536, 1152, 0.85
        )

        transform = CoordinateTransform(
            source_frame=CoordinateFrame.RESIZED,
            source_dimensions=ImageDimensions(
                1536, 1152
            ),
            original_dimensions=ImageDimensions(
                2048, 1536
            ),
            direct_resize_verified=True,
        )

        result = transform_box_to_original(
            box,
            transform,
        )

        self.assertEqual(
            result.as_tuple(),
            (0, 0, 2048, 1536, 0.85),
        )

    def test_outside_source_box_rejected(self):
        """Refuser une box hors du repère source."""

        box = BoundingBox(
            0, 0, 1537, 1024, 0.85
        )

        transform = CoordinateTransform(
            source_frame=CoordinateFrame.RESIZED,
            source_dimensions=ImageDimensions(
                1536, 1024
            ),
            original_dimensions=ImageDimensions(
                3072, 2048
            ),
            direct_resize_verified=True,
        )

        with self.assertRaises(ValueError):

            transform_box_to_original(
                box,
                transform,
            )

    def test_invalid_transform_type_rejected(self):
        """Refuser un contrat de transformation invalide."""

        box = BoundingBox(
            100, 200, 300, 400, 0.85
        )

        with self.assertRaises(TypeError):

            transform_box_to_original(
                box,
                None,
            )

    def test_batch_transformation(self):
        """Préserver l'ordre et le nombre des boxes."""

        boxes = [
            BoundingBox(
                100, 200, 300, 400, 0.85
            ),
            BoundingBox(
                50, 60, 70, 80, 0.42
            ),
        ]

        transform = CoordinateTransform(
            source_frame=CoordinateFrame.RESIZED,
            source_dimensions=ImageDimensions(
                1536, 1024
            ),
            original_dimensions=ImageDimensions(
                3072, 2048
            ),
            direct_resize_verified=True,
        )

        results = transform_boxes_to_original(
            boxes,
            transform,
        )

        self.assertIsInstance(results, tuple)
        self.assertEqual(len(results), 2)

        self.assertEqual(
            results[0].as_tuple(),
            (200, 400, 600, 800, 0.85),
        )

        self.assertEqual(
            results[1].as_tuple(),
            (100, 120, 140, 160, 0.42),
        )

    def test_empty_batch(self):
        """Accepter une image sans détection."""

        dimensions = ImageDimensions(3072, 2048)

        transform = CoordinateTransform(
            source_frame=CoordinateFrame.ORIGINAL,
            source_dimensions=dimensions,
            original_dimensions=dimensions,
        )

        self.assertEqual(
            transform_boxes_to_original(
                [],
                transform,
            ),
            (),
        )

    def test_batch_rejects_invalid_box(self):
        """Ne pas supprimer silencieusement une box invalide."""

        boxes = [
            BoundingBox(
                100, 200, 300, 400, 0.85
            ),
            BoundingBox(
                0, 0, 2000, 1024, 0.42
            ),
        ]

        transform = CoordinateTransform(
            source_frame=CoordinateFrame.RESIZED,
            source_dimensions=ImageDimensions(
                1536, 1024
            ),
            original_dimensions=ImageDimensions(
                3072, 2048
            ),
            direct_resize_verified=True,
        )

        with self.assertRaises(ValueError):

            transform_boxes_to_original(
                boxes,
                transform,
            )


# Permettre une exécution directe du fichier.
if __name__ == "__main__":
    unittest.main(verbosity=2)
