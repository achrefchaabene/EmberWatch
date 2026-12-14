"""Tests unitaires du chargeur d'annotations FIgLib."""

import unittest
from io import StringIO

from src.data.figlib.annotations import parse_annotation_csv


SEQUENCE = "20160604_FIRE_rm-n-mobo-c"

HEADER = "MinX,MinY,MaxX,MaxY,Filename\n"

FILENAME = "1465065600_+00000.jpg"

IMAGE_PATH = f"../HPWREN-FIgLib/{SEQUENCE}/{FILENAME}"

VALID_ROW = f"2007,863,2036,885,{IMAGE_PATH}\n"


class TestAnnotations(unittest.TestCase):

    def parse(self, content, sequence_id=SEQUENCE):
        """Construire une source CSV en memoire."""
        return parse_annotation_csv(
            StringIO(content),
            sequence_id,
        )

    def test_valid_annotation(self):
        """Verifier la lecture d'une annotation valide."""
        df = self.parse(HEADER + VALID_ROW)

        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["filename"], FILENAME)
        self.assertEqual(df.iloc[0]["sequence_id"], SEQUENCE)
        self.assertEqual(df.iloc[0]["xmin"], 2007)
        self.assertEqual(df.iloc[0]["ymin"], 863)
        self.assertEqual(df.iloc[0]["xmax"], 2036)
        self.assertEqual(df.iloc[0]["ymax"], 885)
        self.assertEqual(df.iloc[0]["relative_seconds"], 0)

        self.assertEqual(
            df.iloc[0]["annotation_source"],
            "HPWREN_OFFICIAL_CSV",
        )

    def test_temporal_sorting(self):
        """Verifier le tri chronologique."""
        second = VALID_ROW.replace(
            "1465065600_+00000.jpg",
            "1465065660_+00060.jpg",
        )

        df = self.parse(HEADER + second + VALID_ROW)

        self.assertEqual(
            df["relative_seconds"].tolist(),
            [0, 60],
        )

    def test_invalid_columns(self):
        """Refuser les colonnes incorrectes."""
        content = "x,y,w,h,path\n" + VALID_ROW

        with self.assertRaises(ValueError):
            self.parse(content)

    def test_empty_annotations(self):
        """Refuser un fichier sans annotation."""
        with self.assertRaises(ValueError):
            self.parse(HEADER)

    def test_missing_coordinates(self):
        """Refuser les valeurs manquantes."""
        row = f",863,2036,885,{IMAGE_PATH}\n"

        with self.assertRaises(ValueError):
            self.parse(HEADER + row)

    def test_negative_coordinates(self):
        """Refuser les coordonnees negatives."""
        row = f"-1,863,2036,885,{IMAGE_PATH}\n"

        with self.assertRaises(ValueError):
            self.parse(HEADER + row)

    def test_fractional_coordinates(self):
        """Refuser les coordonnees non entieres."""
        row = f"2007.5,863,2036,885,{IMAGE_PATH}\n"

        with self.assertRaises(ValueError):
            self.parse(HEADER + row)

    def test_invalid_geometry(self):
        """Refuser une boite de geometrie incorrecte."""
        row = f"2036,863,2007,885,{IMAGE_PATH}\n"

        with self.assertRaises(ValueError):
            self.parse(HEADER + row)

    def test_invalid_sequence_identifier(self):
        """Refuser un identifiant de sequence invalide."""
        with self.assertRaises(ValueError):
            self.parse(HEADER + VALID_ROW, "../invalid")

    def test_sequence_mismatch(self):
        """Refuser une annotation d'une autre sequence."""
        row = VALID_ROW.replace(
            SEQUENCE,
            "20160619_FIRE_lp-e-iqeye",
        )

        with self.assertRaises(ValueError):
            self.parse(HEADER + row)

    def test_invalid_filename(self):
        """Refuser un nom d'image non conforme."""
        row = VALID_ROW.replace(FILENAME, "invalid.jpg")

        with self.assertRaises(ValueError):
            self.parse(HEADER + row)

    def test_duplicate_annotations(self):
        """Refuser les bounding boxes identiques."""
        with self.assertRaises(ValueError):
            self.parse(HEADER + VALID_ROW + VALID_ROW)


if __name__ == "__main__":
    unittest.main()
