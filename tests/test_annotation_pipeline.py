"""Tests du pipeline automatique des annotations FIgLib."""

import unittest
import tempfile

from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from src.data.figlib.annotation_pipeline import (
    BASE_URL,
    discover_annotation_urls,
    fetch_official_annotations,
    merge_annotations_with_manifest,
    save_csv_atomic,
    run_annotation_pipeline,
)


SEQUENCE = "20160604_FIRE_rm-n-mobo-c"

IMAGE_1 = "1465065600_+00000.jpg"
IMAGE_2 = "1465065660_+00060.jpg"

CSV_URL = BASE_URL + f"CSV/{SEQUENCE}.csv"

CSV_CONTENT = (
    "MinX,MinY,MaxX,MaxY,Filename\n"
    f"10,20,100,120,../HPWREN-FIgLib/{SEQUENCE}/{IMAGE_1}\n"
)


class TestAnnotationPipeline(unittest.TestCase):

    def setUp(self):
        """Preparer un manifest et une annotation de reference."""

        self.manifest = pd.DataFrame({
            "sequence_id": [SEQUENCE, SEQUENCE],
            "filename": [IMAGE_1, IMAGE_2],
            "width": [2048, 2048],
            "height": [1536, 1536],
        })

        self.annotations = pd.DataFrame({
            "sequence_id": [SEQUENCE],
            "filename": [IMAGE_1],
            "xmin": [10],
            "ymin": [20],
            "xmax": [100],
            "ymax": [120],
        })

    def make_response(self, content):
        """Simuler une reponse HTTP valide."""

        response = Mock()
        response.text = content

        return response

    def test_discover_valid_urls(self):
        """Verifier la decouverte des liens officiels."""

        session = Mock()

        session.get.return_value = self.make_response(
            f'<a href="{SEQUENCE}.csv">CSV</a>'
        )

        result = discover_annotation_urls(session)

        self.assertEqual(
            result,
            {SEQUENCE: CSV_URL},
        )

    def test_discover_external_url(self):
        """Refuser une source externe non autorisee."""

        session = Mock()

        session.get.return_value = self.make_response(
            '<a href="https://example.com/data.csv">CSV</a>'
        )

        with self.assertRaises(ValueError):
            discover_annotation_urls(session)

    def test_discover_empty_index(self):
        """Refuser un index sans fichier CSV."""

        session = Mock()

        session.get.return_value = self.make_response(
            "<html>No annotations</html>"
        )

        with self.assertRaises(ValueError):
            discover_annotation_urls(session)

    def test_fetch_annotations(self):
        """Verifier la recuperation et la provenance."""

        session = Mock()

        session.get.side_effect = [
            self.make_response(
                f'<a href="{SEQUENCE}.csv">CSV</a>'
            ),
            self.make_response(CSV_CONTENT),
        ]

        result = fetch_official_annotations(session)

        self.assertEqual(len(result), 1)

        self.assertEqual(
            result.iloc[0]["csv_source_url"],
            CSV_URL,
        )

        self.assertIn(
            "%2B00000.jpg.xml",
            result.iloc[0]["xml_source_url"],
        )

    def test_merge_preserves_images(self):
        """Conserver toutes les images originales."""

        result = merge_annotations_with_manifest(
            self.manifest,
            self.annotations,
        )

        self.assertEqual(len(result), 2)

        pd.testing.assert_frame_equal(
            result[self.manifest.columns],
            self.manifest,
        )

    def test_annotation_status(self):
        """Distinguer les images annotees et non annotees."""

        result = merge_annotations_with_manifest(
            self.manifest,
            self.annotations,
        )

        self.assertEqual(
            result["annotation_status"].tolist(),
            ["official_bbox", "unannotated"],
        )

        self.assertEqual(
            result["bbox_count"].tolist(),
            [1, 0],
        )

    def test_multiple_bounding_boxes(self):
        """Conserver une ligne par image avec plusieurs boites."""

        second = self.annotations.copy()

        second["xmin"] = 30
        second["xmax"] = 150

        annotations = pd.concat(
            [self.annotations, second],
            ignore_index=True,
        )

        result = merge_annotations_with_manifest(
            self.manifest,
            annotations,
        )

        self.assertEqual(len(result), 2)

        self.assertEqual(
            result["bbox_count"].tolist(),
            [2, 0],
        )

    def test_unknown_smoke_labels(self):
        """Ne pas transformer les annotations en labels de fumee."""

        result = merge_annotations_with_manifest(
            self.manifest,
            self.annotations,
        )

        self.assertTrue(
            result["smoke_present"].isna().all()
        )

    def test_duplicate_manifest(self):
        """Refuser les images dupliquees."""

        manifest = pd.concat(
            [self.manifest, self.manifest],
            ignore_index=True,
        )

        with self.assertRaises(ValueError):
            merge_annotations_with_manifest(
                manifest,
                self.annotations,
            )

    def test_duplicate_boxes(self):
        """Refuser les bounding boxes identiques."""

        annotations = pd.concat(
            [self.annotations, self.annotations],
            ignore_index=True,
        )

        with self.assertRaises(ValueError):
            merge_annotations_with_manifest(
                self.manifest,
                annotations,
            )

    def test_invalid_dimensions(self):
        """Refuser les bounding boxes hors image."""

        annotations = self.annotations.copy()

        annotations["xmax"] = 3000

        with self.assertRaises(ValueError):
            merge_annotations_with_manifest(
                self.manifest,
                annotations,
            )

    def test_existing_annotation_fields(self):
        """Proteger les champs deja presents dans le manifest."""

        manifest = self.manifest.copy()

        manifest["smoke_present"] = 1

        with self.assertRaises(ValueError):
            merge_annotations_with_manifest(
                manifest,
                self.annotations,
            )

    def test_atomic_csv_export(self):
        """Verifier la sauvegarde et la relecture du CSV."""

        with tempfile.TemporaryDirectory(
            dir=Path.cwd()
        ) as directory:

            path = Path(directory) / "annotations.csv"

            save_csv_atomic(
                self.annotations,
                path,
            )

            saved = pd.read_csv(path)

            pd.testing.assert_frame_equal(
                saved,
                self.annotations,
            )

            self.assertEqual(
                list(Path(directory).glob("*.tmp")),
                [],
            )

    def test_atomic_no_overwrite(self):
        """Verifier la protection des fichiers existants."""

        with tempfile.TemporaryDirectory(
            dir=Path.cwd()
        ) as directory:

            path = Path(directory) / "annotations.csv"

            path.write_text(
                "original",
                encoding="utf-8",
            )

            with self.assertRaises(FileExistsError):
                save_csv_atomic(
                    self.annotations,
                    path,
                )

            self.assertEqual(
                path.read_text(encoding="utf-8"),
                "original",
            )

    def test_pipeline_integration(self):
        """Tester le pipeline complet sans connexion reseau."""

        with tempfile.TemporaryDirectory(
            dir=Path.cwd()
        ) as directory:

            root = Path(directory)

            manifest_path = root / "manifest.csv"

            self.manifest.to_csv(
                manifest_path,
                index=False,
            )

            with patch(
                "src.data.figlib.annotation_pipeline.fetch_official_annotations",
                return_value=self.annotations.copy(),
            ):

                summary = run_annotation_pipeline(
                    manifest_path,
                    root,
                )

            self.assertEqual(
                summary["bounding_boxes"], 1
            )

            self.assertEqual(
                summary["local_images"], 2
            )

            self.assertEqual(
                summary["annotated_local_images"], 1
            )

            self.assertEqual(
                summary["unannotated_local_images"], 1
            )

            self.assertEqual(
                summary["unknown_smoke_labels"], 2
            )

            self.assertTrue(
                (root / "official_annotations_auto.csv").is_file()
            )

            self.assertTrue(
                (root / "dataset_manifest_annotated_auto.csv").is_file()
            )


if __name__ == "__main__":
    unittest.main()
