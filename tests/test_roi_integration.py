
"""Intégration M1-M4 avec les véritables images FIgLib."""

import hashlib
import io
import json
import tempfile
import unittest

from pathlib import Path

import pandas as pd

from PIL import Image

from src.false_alarms.contract import (
    DatasetSplit,
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.mining_pipeline import (
    run_mining_pipeline,
)

from src.false_alarms.candidate_loader import (
    load_mining_run,
)

from src.false_alarms.roi_extractor import (
    MAX_OVERVIEW_SIZE,
    ExtractedROI,
    extract_candidate_roi,
    decode_verified_jpeg,
    resolve_candidate_image,
)


# =========================================================
# 1. Configuration du dataset réel
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "figlib"
)

MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "figlib"
    / "temporal_split_v2"
    / "dataset_manifest_temporal.csv"
)

MODEL_VERSION = "yolo-smoke@roi-integration-synthetic"

MIN_CONFIDENCE = 0.50

SYNTHETIC_CONFIDENCE = 0.85


# =========================================================
# 2. Classe de tests d'intégration
# =========================================================

class TestRealROIIntegration(unittest.TestCase):
    """Valider le pipeline ROI sur les images réelles M1."""

    def decode_png(self, content):
        """Décoder un résultat PNG et contrôler son format."""

        self.assertIsInstance(content, bytes)

        self.assertTrue(
            content.startswith(b"\x89PNG\r\n\x1a\n")
        )

        with io.BytesIO(content) as buffer:

            with Image.open(buffer) as image:

                self.assertEqual(
                    image.format,
                    "PNG",
                )

                self.assertEqual(
                    image.mode,
                    "RGB",
                )

                image.load()

                return image.copy()

    def create_synthetic_predictions(
        self,
        manifest,
        predictions_path,
    ):
        """Créer des prédictions artificielles contrôlées."""

        count = 0

        with predictions_path.open(
            "w",
            encoding="utf-8",
            newline="\n",
        ) as stream:

            for row in manifest.itertuples(index=False):

                # Ne jamais générer de candidats TEST.
                if row.split not in ("train", "val"):
                    continue

                width = int(row.width)
                height = int(row.height)

                # Construire une région centrale proportionnelle
                # aux dimensions réelles déclarées dans M1.
                x1 = width // 4
                y1 = height // 4

                x2 = max(
                    x1 + 1,
                    width // 2,
                )

                y2 = max(
                    y1 + 1,
                    height // 2,
                )

                offset = int(row.relative_seconds)

                # Respecter le format JSONL de M2.
                # Le champ smoke est uniquement un proxy temporel.
                # Il ne constitue pas une annotation humaine.
                prediction = {
                    "sequence": str(row.sequence_id),
                    "file": str(row.filename),
                    "offset": offset,
                    "smoke": offset >= 0,
                    "boxes": [
                        [
                            x1,
                            y1,
                            x2,
                            y2,
                            SYNTHETIC_CONFIDENCE,
                        ]
                    ],
                }

                stream.write(
                    json.dumps(
                        prediction,
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )

                count += 1

        return count

    def verify_roi_pixels(
        self,
        result,
        original_content,
    ):
        """Comparer les PNG aux pixels du JPEG original."""

        with decode_verified_jpeg(
            content=original_content,
            expected_width=result.image_width,
            expected_height=result.image_height,
        ) as original:

            # Vérifier la région exacte de la détection.
            with original.crop(
                result.crop_box
            ) as expected_roi:

                with self.decode_png(
                    result.roi_png
                ) as actual_roi:

                    self.assertEqual(
                        actual_roi.size,
                        expected_roi.size,
                    )

                    self.assertEqual(
                        actual_roi.tobytes(),
                        expected_roi.tobytes(),
                    )

            # Vérifier la région élargie de contexte.
            with original.crop(
                result.context_box
            ) as expected_context:

                with self.decode_png(
                    result.context_png
                ) as actual_context:

                    self.assertEqual(
                        actual_context.size,
                        expected_context.size,
                    )

                    self.assertEqual(
                        actual_context.tobytes(),
                        expected_context.tobytes(),
                    )

            # Vérifier les dimensions de l'overview.
            with self.decode_png(
                result.overview_png
            ) as overview:

                self.assertLessEqual(
                    overview.width,
                    MAX_OVERVIEW_SIZE[0],
                )

                self.assertLessEqual(
                    overview.height,
                    MAX_OVERVIEW_SIZE[1],
                )

                # L'overview ne doit jamais être agrandie.
                self.assertLessEqual(
                    overview.width,
                    original.width,
                )

                self.assertLessEqual(
                    overview.height,
                    original.height,
                )

    # =====================================================
    # 3. Test complet du pipeline M1-M4
    # =====================================================

    def test_real_figlib_roi_pipeline(self):
        """Valider les images réelles et les régions extraites."""

        # Permettre l'exécution des tests sur un environnement
        # où les données FIgLib ne sont pas téléchargées.
        if not MANIFEST_PATH.is_file():

            self.skipTest(
                "Real FIgLib manifest unavailable"
            )

        # Si le manifeste existe, les images doivent être présentes.
        self.assertTrue(
            IMAGE_ROOT.is_dir(),
            "Real FIgLib image directory unavailable",
        )

        # Charger les métadonnées originales M1.
        manifest = pd.read_csv(
            MANIFEST_PATH
        )

        required_columns = {
            "sequence_id",
            "filename",
            "image_path",
            "relative_seconds",
            "width",
            "height",
            "split",
        }

        self.assertTrue(
            required_columns.issubset(
                manifest.columns
            )
        )

        self.assertFalse(
            manifest.empty
        )

        self.assertFalse(
            manifest.duplicated(
                subset=[
                    "sequence_id",
                    "filename",
                ]
            ).any()
        )

        # Sélectionner uniquement les partitions autorisées.
        eligible = manifest[
            manifest["split"].isin(
                ["train", "val"]
            )
        ].copy()

        self.assertFalse(
            eligible.empty,
            "No TRAIN or VAL images available",
        )

        expected_count = len(eligible)

        expected_train = int(
            (eligible["split"] == "train").sum()
        )

        expected_val = int(
            (eligible["split"] == "val").sum()
        )

        # Conserver une empreinte du manifeste original.
        manifest_hash_before = hashlib.sha256(
            MANIFEST_PATH.read_bytes()
        ).hexdigest()

        # Tous les fichiers intermédiaires sont temporaires
        # et restent dans le projet sous D:.
        with tempfile.TemporaryDirectory(
            prefix="roi_integration_",
            dir=PROJECT_ROOT,
        ) as temp_directory:

            temp_root = Path(temp_directory)

            predictions_path = (
                temp_root
                / "synthetic_predictions.jsonl"
            )

            output_dir = (
                temp_root
                / "mining_run"
            )

            # ---------------------------------------------
            # A. Génération des prédictions synthétiques
            # ---------------------------------------------

            generated_count = (
                self.create_synthetic_predictions(
                    manifest=manifest,
                    predictions_path=predictions_path,
                )
            )

            self.assertEqual(
                generated_count,
                expected_count,
            )

            # ---------------------------------------------
            # B. Exécution du Mining Pipeline
            # ---------------------------------------------

            run_mining_pipeline(
                manifest_path=MANIFEST_PATH,
                predictions_path=predictions_path,
                output_dir=output_dir,
                model_version=MODEL_VERSION,
                min_confidence=MIN_CONFIDENCE,
                prediction_source="synthetic",
            )

            # ---------------------------------------------
            # C. Chargement sécurisé des candidats
            # ---------------------------------------------

            loaded_run = load_mining_run(
                run_dir=output_dir,
                manifest_path=MANIFEST_PATH,
                predictions_path=predictions_path,
            )

            self.assertEqual(
                loaded_run.total_candidates,
                expected_count,
            )

            self.assertEqual(
                len(loaded_run.train_candidates),
                expected_train,
            )

            self.assertEqual(
                len(loaded_run.val_candidates),
                expected_val,
            )

            self.assertEqual(
                loaded_run.prediction_source,
                "synthetic",
            )

            candidates = (
                loaded_run.train_candidates
                + loaded_run.val_candidates
            )

            processed_count = 0

            processed_paths = set()

            unique_image_hashes = set()

            total_png_bytes = 0

            # ---------------------------------------------
            # D. Extraction des ROI réelles
            # ---------------------------------------------

            for loaded in candidates:

                candidate = loaded.candidate

                with self.subTest(
                    image=candidate.image_path
                ):

                    # Vérifier le statut brut du candidat.
                    self.assertIn(
                        candidate.split,
                        (
                            DatasetSplit.TRAIN,
                            DatasetSplit.VAL,
                        ),
                    )

                    self.assertEqual(
                        candidate.category,
                        NegativeCategory.UNKNOWN,
                    )

                    self.assertEqual(
                        candidate.review_status,
                        ReviewStatus.PENDING,
                    )

                    self.assertFalse(
                        candidate.is_hard_negative
                    )

                    self.assertFalse(
                        candidate.eligible_for_training
                    )

                    # Résoudre le chemin réel de l'image.
                    image_path = resolve_candidate_image(
                        loaded=loaded,
                        image_root=IMAGE_ROOT,
                    )

                    # Capturer les octets et métadonnées
                    # avant l'extraction.
                    before_content = (
                        image_path.read_bytes()
                    )

                    before_metadata = (
                        image_path.stat()
                    )

                    expected_hash = hashlib.sha256(
                        before_content
                    ).hexdigest()

                    # Exécuter le pipeline ROI complet.
                    result = extract_candidate_roi(
                        loaded=loaded,
                        image_root=IMAGE_ROOT,
                        context_ratio=0.25,
                        expected_image_sha256=expected_hash,
                    )

                    self.assertIsInstance(
                        result,
                        ExtractedROI,
                    )

                    # -------------------------------------
                    # E. Vérification de la provenance
                    # -------------------------------------

                    self.assertEqual(
                        result.candidate_id,
                        loaded.candidate_id,
                    )

                    self.assertEqual(
                        result.image_path,
                        candidate.image_path,
                    )

                    self.assertEqual(
                        result.image_sha256,
                        expected_hash,
                    )

                    self.assertEqual(
                        result.mining_report_sha256,
                        loaded_run.mining_report_sha256,
                    )

                    self.assertEqual(
                        result.manifest_sha256,
                        manifest_hash_before,
                    )

                    self.assertEqual(
                        result.predictions_sha256,
                        loaded_run.predictions_sha256,
                    )

                    self.assertEqual(
                        result.prediction_source,
                        "synthetic",
                    )

                    self.assertEqual(
                        result.split,
                        candidate.split,
                    )

                    self.assertEqual(
                        result.original_box,
                        candidate.box,
                    )

                    self.assertEqual(
                        result.image_width,
                        loaded.image_width,
                    )

                    self.assertEqual(
                        result.image_height,
                        loaded.image_height,
                    )

                    # -------------------------------------
                    # F. Vérification des pixels extraits
                    # -------------------------------------

                    self.verify_roi_pixels(
                        result=result,
                        original_content=before_content,
                    )

                    # -------------------------------------
                    # G. Préservation du fichier original
                    # -------------------------------------

                    after_content = (
                        image_path.read_bytes()
                    )

                    after_metadata = (
                        image_path.stat()
                    )

                    self.assertEqual(
                        after_content,
                        before_content,
                    )

                    self.assertEqual(
                        after_metadata.st_mtime_ns,
                        before_metadata.st_mtime_ns,
                    )

                    # Une seule prédiction artificielle
                    # est générée pour chaque image.
                    self.assertNotIn(
                        result.image_path,
                        processed_paths,
                    )

                    processed_paths.add(
                        result.image_path
                    )

                    unique_image_hashes.add(
                        result.image_sha256
                    )

                    total_png_bytes += (
                        len(result.roi_png)
                        + len(result.context_png)
                        + len(result.overview_png)
                    )

                    processed_count += 1

                    # Afficher une progression régulière.
                    if (
                        processed_count % 20 == 0
                        or processed_count == expected_count
                    ):

                        print(
                            f"\nROI progress: "
                            f"{processed_count}/"
                            f"{expected_count}",
                            flush=True,
                        )

                    # Libérer les résultats de cette image.
                    # Ne pas conserver les PNG des 162 images.
                    del result
                    del before_content
                    del after_content

            # ---------------------------------------------
            # H. Contrôles globaux
            # ---------------------------------------------

            self.assertEqual(
                processed_count,
                expected_count,
            )

            self.assertEqual(
                processed_paths,
                set(eligible["image_path"]),
            )

            self.assertEqual(
                hashlib.sha256(
                    MANIFEST_PATH.read_bytes()
                ).hexdigest(),
                manifest_hash_before,
            )

            # ---------------------------------------------
            # I. Rapport final
            # ---------------------------------------------

            print(
                "\n=== REAL FIGLIB ROI INTEGRATION ==="
            )

            print(
                f"Real images validated: "
                f"{processed_count}"
            )

            print(
                f"TRAIN candidates: "
                f"{expected_train}"
            )

            print(
                f"VAL candidates: "
                f"{expected_val}"
            )

            print("TEST candidates: 0")

            print(
                f"Unique image SHA-256: "
                f"{len(unique_image_hashes)}"
            )

            print(
                f"ROI extracted: "
                f"{processed_count}"
            )

            print(
                f"Contexts extracted: "
                f"{processed_count}"
            )

            print(
                f"Overviews extracted: "
                f"{processed_count}"
            )

            print(
                f"Total PNG representations: "
                f"{processed_count * 3}"
            )

            print(
                f"Cumulative PNG volume: "
                f"{total_png_bytes / (1024 ** 2):.2f} MiB"
            )

            print("Prediction source: synthetic")

            print("Verified hard negatives: 0")

            print("Eligible training candidates: 0")

            print("Original images preserved: YES")

            print("Original manifest preserved: YES")

            print("REAL FIGLIB ROI INTEGRATION: PASSED")


# =========================================================
# 4. Exécution directe
# =========================================================

if __name__ == "__main__":

    unittest.main(
        verbosity=2
    )
