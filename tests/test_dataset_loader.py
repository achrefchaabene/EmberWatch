
"""Tests fonctionnels du Dataset Loader M4."""

import csv
import hashlib
import json
import unittest

from dataclasses import replace

import numpy as np
import pandas as pd

from PIL import Image

import test_verified_dataset as fixtures

from src.false_alarms.contract import (
    DatasetSplit,
    NegativeCategory,
)

from src.false_alarms.verified_dataset import (
    VERIFIED_MANIFEST_COLUMNS,
)

from src.false_alarms.data_science.dataset_loader import (
    LoadedVerifiedDataset,
    DatasetQualityRequirements,
    INTEGER_COLUMNS,
    FLOAT_COLUMNS,
    STRING_COLUMNS,
    load_verified_dataset,
    load_verified_manifest,
    load_candidate_images,
    load_verified_png,
    audit_dataset_images,
    assess_dataset_quality,
    require_training_readiness,
    validate_model_feature_columns,
)


# =====================================================
# 1. Configuration des fixtures
# =====================================================

class TestDatasetLoader(unittest.TestCase):
    """Tester le chargement du dataset exporte."""

    def setUp(self):
        """Preparer un dataset temporaire TRAIN et VAL."""

        # Reutiliser les fixtures deja validees.
        fixtures.TestVerifiedDataset.setUp(self)

        # Ajouter une seconde sequence VAL afin de tester
        # la presence des deux classes et la diversite.
        additional_candidate = self.create_candidate(
            sequence_id="20230202_FIRE_test-mobo-c",
            filename="1675296000_+00000.jpg",
            relative_seconds=0,
            split=DatasetSplit.VAL,
            color=(40, 180, 70),
        )

        additional_candidate = replace(
            additional_candidate,
            prediction_source="m2",
        )

        # Etendre uniquement le run artificiel de test.
        self.m2_run = replace(
            self.m2_run,
            val_candidates=(
                *self.m2_run.val_candidates,
                additional_candidate,
            ),
        )

        # Reconstruire la provenance apres ajout
        # de la nouvelle sequence VAL.
        self.bound_run = self.build_test_bound_run()

    def build_test_bound_run(self):
        # Reutiliser le constructeur de provenance
        # exclusivement reserve aux fixtures de test.
        return fixtures.TestVerifiedDataset.build_test_bound_run(
            self
        )

    def get_test_binding(self, mining_run):
        # Reutiliser la validation des runs artificiels.
        return fixtures.TestVerifiedDataset.get_test_binding(
            self,
            mining_run,
        )

    # =================================================
    # 2. Reutilisation des fonctions utilitaires
    # =================================================

    def create_candidate(self, *args, **kwargs):
        """Creer un candidat et son image temporaire."""

        return fixtures.TestVerifiedDataset.create_candidate(
            self,
            *args,
            **kwargs,
        )

    def create_declared_m2_run(self):
        """Simuler la provenance M2 pour les tests."""

        return fixtures.TestVerifiedDataset.create_declared_m2_run(
            self
        )

    def create_persistent_session(self, *args, **kwargs):
        """Creer une session SQLite temporaire."""

        return fixtures.TestVerifiedDataset.create_persistent_session(
            self,
            *args,
            **kwargs,
        )

    def submit_category(self, session, category):
        """Soumettre une annotation artificielle."""

        return fixtures.TestVerifiedDataset.submit_category(
            self,
            session,
            category,
        )

    def run_export(self, *args, **kwargs):
        """Executer le pipeline existant d'export."""

        return fixtures.TestVerifiedDataset.run_export(
            self,
            *args,
            **kwargs,
        )

    # =================================================
    # 3. Preparation d'un dataset equilibre
    # =================================================

    def create_balanced_dataset(self):
        """Exporter deux classes et deux sequences par split."""

        train_session = self.create_persistent_session(
            split=DatasetSplit.TRAIN
        )

        val_session = self.create_persistent_session(
            split=DatasetSplit.VAL
        )

        # Identifier deux candidats TRAIN appartenant
        # a des sequences differentes.
        train_candidates = {}

        for loaded in self.m2_run.train_candidates:

            train_candidates.setdefault(
                loaded.candidate.sequence_id,
                loaded.candidate_id,
            )

        selected_ids = list(
            train_candidates.values()
        )

        self.assertGreaterEqual(
            len(selected_ids),
            2,
        )

        # Annoter un candidat TRAIN comme negatif.
        train_session.go_to_candidate(
            selected_ids[0]
        )

        self.submit_category(
            train_session,
            NegativeCategory.CLOUD,
        )

        # Annoter une autre sequence TRAIN comme fumee.
        train_session.go_to_candidate(
            selected_ids[1]
        )

        self.submit_category(
            train_session,
            NegativeCategory.SMOKE,
        )

        # Annoter les deux sequences VAL.
        val_session.go_to(0)

        self.submit_category(
            val_session,
            NegativeCategory.FOG,
        )

        val_session.go_to(1)

        self.submit_category(
            val_session,
            NegativeCategory.SMOKE,
        )

        # Exporter les quatre observations verifiees.
        self.run_export(
            [train_session, val_session]
        )

        return load_verified_dataset(
            self.output_dir
        )

    def read_report(self):
        """Lire le rapport JSON temporaire."""

        report_path = (
            self.output_dir / "dataset_report.json"
        )

        return json.loads(
            report_path.read_text(
                encoding="utf-8"
            )
        )

    def write_report(self, report):
        """Modifier le rapport uniquement pour les tests."""

        report_path = (
            self.output_dir / "dataset_report.json"
        )

        report_path.write_text(
            json.dumps(
                report,
                indent=4,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def rewrite_manifest(self, split, changes):
        """Modifier une ligne CSV pour tester sa validation."""

        manifest_name = (
            f"{split.value}_manifest.csv"
        )

        manifest_path = (
            self.output_dir / manifest_name
        )

        with manifest_path.open(
            "r",
            encoding="utf-8",
            newline="",
        ) as file:

            rows = list(
                csv.DictReader(file)
            )

        self.assertTrue(rows)

        # Modifier uniquement la premiere observation.
        rows[0].update(changes)

        with manifest_path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=VERIFIED_MANIFEST_COLUMNS,
                lineterminator="\n",
            )

            writer.writeheader()

            writer.writerows(rows)

        # Actualiser volontairement le hash afin de tester
        # les controles semantiques au-dela du SHA-256.
        report = self.read_report()

        report["manifest_hashes"][manifest_name] = (
            hashlib.sha256(
                manifest_path.read_bytes()
            ).hexdigest()
        )

        self.write_report(report)

    # =================================================
    # 4. Tests de chargement et types Pandas
    # =================================================

    def test_complete_dataset_loading(self):
        """Charger un dataset TRAIN et VAL complet."""

        dataset = self.create_balanced_dataset()

        self.assertIsInstance(
            dataset,
            LoadedVerifiedDataset,
        )

        self.assertEqual(
            dataset.total_examples,
            4,
        )

        self.assertEqual(dataset.train_count, 2)

        self.assertEqual(dataset.val_count, 2)

        self.assertFalse(dataset.is_empty)

        self.assertTrue(dataset.has_both_classes)

        self.assertEqual(
            set(dataset.train["split"]),
            {"train"},
        )

        self.assertEqual(
            set(dataset.val["split"]),
            {"val"},
        )

        for dataframe in (
            dataset.train,
            dataset.val,
        ):

            self.assertIsInstance(
                dataframe,
                pd.DataFrame,
            )

            self.assertEqual(
                tuple(dataframe.columns),
                VERIFIED_MANIFEST_COLUMNS,
            )

            self.assertEqual(
                set(dataframe["binary_label"]),
                {0, 1},
            )

            # Verifier les types entiers.
            for column in INTEGER_COLUMNS:

                self.assertEqual(
                    str(dataframe[column].dtype),
                    "int64",
                )

            # Verifier les types continus.
            for column in FLOAT_COLUMNS:

                self.assertEqual(
                    str(dataframe[column].dtype),
                    "float64",
                )

            # Verifier les variables textuelles.
            for column in STRING_COLUMNS:

                self.assertEqual(
                    str(dataframe[column].dtype),
                    "string",
                )

    def test_partition_copy_preserves_loaded_dataset(self):
        """Modifier une copie sans alterer le dataset."""

        dataset = self.create_balanced_dataset()

        partition = dataset.get_partition(
            DatasetSplit.TRAIN
        )

        original_labels = (
            dataset.train["binary_label"].tolist()
        )

        # Modifier uniquement la copie retournee.
        partition.loc[:, "binary_label"] = 99

        self.assertEqual(
            dataset.train["binary_label"].tolist(),
            original_labels,
        )

    def test_test_partition_is_rejected(self):
        """Interdire l'acces a la partition TEST."""

        dataset = self.create_balanced_dataset()

        with self.assertRaises(ValueError):

            dataset.get_partition(
                DatasetSplit.TEST
            )

        with self.assertRaises(ValueError):

            load_verified_manifest(
                dataset_root=self.output_dir,
                split=DatasetSplit.TEST,
            )

    # =================================================
    # 5. Tests d'integrite et de provenance
    # =================================================

    def test_modified_manifest_hash_is_rejected(self):
        """Detecter une modification du manifeste CSV."""

        self.create_balanced_dataset()

        manifest_path = (
            self.output_dir / "train_manifest.csv"
        )

        # Modifier le fichier sans actualiser son hash.
        with manifest_path.open("ab") as file:

            file.write(b"\n")

        with self.assertRaisesRegex(
            ValueError,
            "Manifest SHA-256 mismatch",
        ):

            load_verified_dataset(
                self.output_dir
            )

    def test_inconsistent_binary_label_is_rejected(self):
        """Refuser un label incompatible avec la categorie."""

        self.create_balanced_dataset()

        # La categorie smoke exige le label binaire 1.
        self.rewrite_manifest(
            DatasetSplit.TRAIN,
            {
                "category": "smoke",
                "binary_label": "0",
            },
        )

        with self.assertRaisesRegex(
            ValueError,
            "Category and binary label mismatch",
        ):

            load_verified_dataset(
                self.output_dir
            )

    def test_non_finite_confidence_is_rejected(self):
        """Refuser une valeur NaN dans les features."""

        self.create_balanced_dataset()

        self.rewrite_manifest(
            DatasetSplit.TRAIN,
            {
                "confidence": "NaN",
            },
        )

        with self.assertRaisesRegex(
            ValueError,
            "Non-finite value",
        ):

            load_verified_dataset(
                self.output_dir
            )

    def test_synthetic_manifest_row_is_rejected(self):
        """Refuser un candidat synthetique dans le dataset."""

        self.create_balanced_dataset()

        self.rewrite_manifest(
            DatasetSplit.TRAIN,
            {
                "prediction_source": "synthetic",
            },
        )

        with self.assertRaisesRegex(
            ValueError,
            "Synthetic predictions are not allowed",
        ):

            load_verified_dataset(
                self.output_dir
            )

    def test_model_provenance_mismatch_is_rejected(self):
        """Refuser le melange de plusieurs versions M2."""

        self.create_balanced_dataset()

        self.rewrite_manifest(
            DatasetSplit.TRAIN,
            {
                "model_version": "unexpected-model",
            },
        )

        with self.assertRaisesRegex(
            ValueError,
            "Dataset provenance mismatch",
        ):

            load_verified_dataset(
                self.output_dir
            )

    def test_inconsistent_report_statistics_are_rejected(self):
        """Recalculer les statistiques du rapport JSON."""

        self.create_balanced_dataset()

        report = self.read_report()

        # Introduire un compteur TRAIN incoherent.
        report["train"]["total_examples"] += 1

        self.write_report(report)

        with self.assertRaisesRegex(
            ValueError,
            "TRAIN statistics mismatch",
        ):

            load_verified_dataset(
                self.output_dir
            )

    # =================================================
    # 6. Tests du chargement des images NumPy
    # =================================================

    def test_candidate_images_loading(self):
        """Verifier le chargement RGB de la ROI et du contexte."""

        dataset = self.create_balanced_dataset()

        row = dataset.train.iloc[0]

        images = load_candidate_images(
            dataset=dataset,
            candidate_id=row["candidate_id"],
            split=DatasetSplit.TRAIN,
        )

        # Verifier l'identifiant du candidat.
        self.assertEqual(
            images.candidate_id,
            row["candidate_id"],
        )

        # Verifier le type des tableaux.
        self.assertIsInstance(
            images.roi,
            np.ndarray,
        )

        self.assertIsInstance(
            images.context,
            np.ndarray,
        )

        self.assertEqual(
            images.roi.dtype,
            np.uint8,
        )

        self.assertEqual(
            images.context.dtype,
            np.uint8,
        )

        # Verifier les dimensions RGB.
        self.assertEqual(
            images.roi.ndim,
            3,
        )

        self.assertEqual(
            images.context.ndim,
            3,
        )

        self.assertEqual(
            images.roi.shape[2],
            3,
        )

        self.assertEqual(
            images.context.shape[2],
            3,
        )

        # Verifier les dimensions de la ROI.
        self.assertEqual(
            images.roi_shape,
            (81, 101, 3),
        )

        # Le contexte doit contenir au moins la ROI.
        self.assertGreaterEqual(
            images.context_shape[0],
            images.roi_shape[0],
        )

        self.assertGreaterEqual(
            images.context_shape[1],
            images.roi_shape[1],
        )

        # Les tableaux doivent etre en lecture seule.
        self.assertFalse(
            images.roi.flags.writeable
        )

        self.assertFalse(
            images.context.flags.writeable
        )

    def test_numpy_pixels_match_exported_png(self):
        """Verifier la preservation exacte des pixels."""

        dataset = self.create_balanced_dataset()

        row = dataset.train.iloc[0]

        images = load_candidate_images(
            dataset=dataset,
            candidate_id=row["candidate_id"],
            split=DatasetSplit.TRAIN,
        )

        # Comparer les pixels avec le fichier ROI original.
        roi_path = (
            self.output_dir / row["roi_path"]
        )

        with Image.open(roi_path) as image:

            expected_roi = np.array(
                image,
                dtype=np.uint8,
            )

        np.testing.assert_array_equal(
            images.roi,
            expected_roi,
        )

        # Comparer egalement les pixels du contexte.
        context_path = (
            self.output_dir / row["context_path"]
        )

        with Image.open(context_path) as image:

            expected_context = np.array(
                image,
                dtype=np.uint8,
            )

        np.testing.assert_array_equal(
            images.context,
            expected_context,
        )

    def test_candidate_from_wrong_partition_is_rejected(self):
        """Refuser un candidat TRAIN demande dans VAL."""

        dataset = self.create_balanced_dataset()

        candidate_id = (
            dataset.train.iloc[0]["candidate_id"]
        )

        with self.assertRaisesRegex(
            ValueError,
            "Expected exactly one matching candidate",
        ):

            load_candidate_images(
                dataset=dataset,
                candidate_id=candidate_id,
                split=DatasetSplit.VAL,
            )

    # =================================================
    # 7. Tests d'integrite physique des images
    # =================================================

    def test_corrupted_png_hash_is_rejected(self):
        """Detecter une modification du fichier PNG."""

        dataset = self.create_balanced_dataset()

        row = dataset.train.iloc[0]

        roi_path = (
            self.output_dir / row["roi_path"]
        )

        # Corrompre uniquement le fichier temporaire.
        roi_path.write_bytes(
            b"Corrupted PNG content"
        )

        with self.assertRaisesRegex(
            ValueError,
            "PNG SHA-256 mismatch",
        ):

            load_candidate_images(
                dataset=dataset,
                candidate_id=row["candidate_id"],
                split=DatasetSplit.TRAIN,
            )

    def test_invalid_png_content_is_rejected(self):
        """Refuser un faux PNG meme avec un hash valide."""

        self.create_balanced_dataset()

        relative_path = "invalid_test.png"

        image_path = (
            self.output_dir / relative_path
        )

        content = b"Not a real PNG image"

        image_path.write_bytes(content)

        expected_sha256 = hashlib.sha256(
            content
        ).hexdigest()

        # Le hash est correct, mais pas le format.
        with self.assertRaisesRegex(
            ValueError,
            "Invalid PNG signature",
        ):

            load_verified_png(
                dataset_root=self.output_dir,
                relative_path=relative_path,
                expected_sha256=expected_sha256,
            )

    def test_non_rgb_png_is_rejected(self):
        """Refuser une image qui ne respecte pas le format RGB."""

        self.create_balanced_dataset()

        relative_path = "grayscale_test.png"

        image_path = (
            self.output_dir / relative_path
        )

        # Creer volontairement une image en niveaux de gris.
        with Image.new(
            "L",
            (100, 80),
            120,
        ) as image:

            image.save(
                image_path,
                format="PNG",
            )

        expected_sha256 = hashlib.sha256(
            image_path.read_bytes()
        ).hexdigest()

        with self.assertRaisesRegex(
            ValueError,
            "Expected an RGB PNG image",
        ):

            load_verified_png(
                dataset_root=self.output_dir,
                relative_path=relative_path,
                expected_sha256=expected_sha256,
            )

    def test_missing_candidate_image_is_rejected(self):
        """Refuser une observation dont le PNG est absent."""

        dataset = self.create_balanced_dataset()

        row = dataset.train.iloc[0]

        roi_path = (
            self.output_dir / row["roi_path"]
        )

        # Supprimer uniquement une fixture temporaire.
        roi_path.unlink()

        with self.assertRaises(FileNotFoundError):

            load_candidate_images(
                dataset=dataset,
                candidate_id=row["candidate_id"],
                split=DatasetSplit.TRAIN,
            )

    def test_incorrect_roi_geometry_is_rejected(self):
        """Detecter une ROI dont les dimensions sont invalides."""

        dataset = self.create_balanced_dataset()

        row = dataset.train.iloc[0]

        roi_path = (
            self.output_dir / row["roi_path"]
        )

        # Remplacer la ROI par une image trop petite.
        with Image.new(
            "RGB",
            (10, 10),
            (100, 120, 140),
        ) as image:

            image.save(
                roi_path,
                format="PNG",
            )

        # Actualiser le hash en memoire afin de tester
        # la geometrie independamment de l'integrite.
        new_hash = hashlib.sha256(
            roi_path.read_bytes()
        ).hexdigest()

        index = dataset.train.index[0]

        dataset.train.at[
            index,
            "roi_sha256",
        ] = new_hash

        with self.assertRaisesRegex(
            ValueError,
            "ROI dimensions do not match",
        ):

            load_candidate_images(
                dataset=dataset,
                candidate_id=row["candidate_id"],
                split=DatasetSplit.TRAIN,
            )

    def test_path_traversal_is_rejected(self):
        """Refuser un chemin sortant du dataset."""

        self.create_balanced_dataset()

        with self.assertRaisesRegex(
            ValueError,
            "Invalid relative dataset path",
        ):

            load_verified_png(
                dataset_root=self.output_dir,
                relative_path="../outside.png",
                expected_sha256="a" * 64,
            )

    # =================================================
    # 8. Tests de l'audit physique global
    # =================================================

    def test_complete_image_audit(self):
        """Auditer toutes les images TRAIN et VAL."""

        dataset = self.create_balanced_dataset()

        summary = audit_dataset_images(
            dataset
        )

        self.assertEqual(
            summary["status"],
            "PASS",
        )

        self.assertEqual(
            summary["train_examples_validated"],
            2,
        )

        self.assertEqual(
            summary["val_examples_validated"],
            2,
        )

        self.assertEqual(
            summary["roi_images_validated"],
            4,
        )

        self.assertEqual(
            summary["context_images_validated"],
            4,
        )

        self.assertGreater(
            summary["total_rgb_bytes_processed"],
            0,
        )

    def test_unexpected_png_is_rejected_by_audit(self):
        """Refuser un PNG absent des manifestes."""

        dataset = self.create_balanced_dataset()

        extra_path = (
            self.output_dir / "unexpected.png"
        )

        with Image.new(
            "RGB",
            (20, 20),
            (50, 60, 70),
        ) as image:

            image.save(
                extra_path,
                format="PNG",
            )

        with self.assertRaisesRegex(
            ValueError,
            "Unexpected or missing exported PNG files",
        ):

            audit_dataset_images(
                dataset
            )

    # =================================================
    # 9. Tests de qualite du dataset
    # =================================================

    def test_balanced_dataset_quality(self):
        """Verifier la qualite technique du dataset equilibre."""

        dataset = self.create_balanced_dataset()

        quality = assess_dataset_quality(
            dataset
        )

        self.assertEqual(
            quality["status"],
            "MINIMUM_REQUIREMENTS_MET",
        )

        self.assertTrue(
            quality["minimum_requirements_met"]
        )

        self.assertEqual(
            quality["blockers"],
            [],
        )

        self.assertEqual(
            quality["total_examples"],
            4,
        )

        # Verifier l'equilibre des deux partitions.
        for split in ("train", "val"):

            self.assertEqual(
                quality[split]["minority_class_fraction"],
                0.5,
            )

            self.assertEqual(
                quality[split]["class_imbalance_ratio"],
                1.0,
            )

        # Ne pas confondre qualite technique
        # et validation scientifique.
        self.assertEqual(
            quality["scientific_readiness"],
            "not_assessed",
        )

    def test_empty_dataset_blocks_training(self):
        """Bloquer un entrainement sans observations."""

        session = self.create_persistent_session()

        # Exporter une session sans annotation.
        self.run_export([session])

        dataset = load_verified_dataset(
            self.output_dir
        )

        self.assertTrue(
            dataset.is_empty
        )

        quality = assess_dataset_quality(
            dataset
        )

        self.assertEqual(
            quality["status"],
            "BLOCKED",
        )

        self.assertFalse(
            quality["minimum_requirements_met"]
        )

        self.assertIn(
            "The verified dataset is empty.",
            quality["blockers"],
        )

        # Un dataset vide peut etre audite.
        audit = audit_dataset_images(
            dataset
        )

        self.assertEqual(
            audit["status"],
            "EMPTY",
        )

        # Mais il ne peut pas etre entraine.
        with self.assertRaisesRegex(
            ValueError,
            "Dataset is not ready for training",
        ):

            require_training_readiness(
                dataset
            )

    def test_missing_binary_class_blocks_training(self):
        """Refuser un dataset sans les deux classes."""

        train_session = self.create_persistent_session(
            split=DatasetSplit.TRAIN
        )

        val_session = self.create_persistent_session(
            split=DatasetSplit.VAL
        )

        # Annoter tous les candidats comme negatifs.
        for session in (
            train_session,
            val_session,
        ):

            for index in range(session.total_candidates):

                session.go_to(index)

                self.submit_category(
                    session,
                    NegativeCategory.CLOUD,
                )

        self.run_export(
            [train_session, val_session]
        )

        dataset = load_verified_dataset(
            self.output_dir
        )

        self.assertFalse(
            dataset.has_both_classes
        )

        quality = assess_dataset_quality(
            dataset
        )

        self.assertEqual(
            quality["status"],
            "BLOCKED",
        )

        self.assertIn(
            "train: insufficient smoke examples.",
            quality["blockers"],
        )

        self.assertIn(
            "val: insufficient smoke examples.",
            quality["blockers"],
        )

        # Verifier le signalement du desequilibre.
        self.assertIn(
            "train: severe class imbalance.",
            quality["warnings"],
        )

        with self.assertRaisesRegex(
            ValueError,
            "Dataset is not ready for training",
        ):

            require_training_readiness(
                dataset
            )

    def test_insufficient_sequence_diversity_blocks_training(self):
        """Bloquer un dataset avec trop peu de sequences."""

        dataset = self.create_balanced_dataset()

        # Imposer des exigences superieures
        # au nombre de sequences disponibles.
        requirements = DatasetQualityRequirements(
            min_train_sequences=3,
            min_val_sequences=3,
        )

        quality = assess_dataset_quality(
            dataset=dataset,
            requirements=requirements,
        )

        self.assertEqual(
            quality["status"],
            "BLOCKED",
        )

        self.assertIn(
            "train: insufficient unique sequences (2/3).",
            quality["blockers"],
        )

        self.assertIn(
            "val: insufficient unique sequences (2/3).",
            quality["blockers"],
        )

    def test_custom_minimum_sample_requirements(self):
        """Appliquer des exigences de taille configurables."""

        dataset = self.create_balanced_dataset()

        requirements = DatasetQualityRequirements(
            min_train_examples=100,
            min_val_examples=20,
            min_examples_per_class=10,
        )

        quality = assess_dataset_quality(
            dataset=dataset,
            requirements=requirements,
        )

        self.assertFalse(
            quality["minimum_requirements_met"]
        )

        self.assertIn(
            "train: insufficient examples (2/100).",
            quality["blockers"],
        )

        self.assertIn(
            "val: insufficient examples (2/20).",
            quality["blockers"],
        )

    def test_synthetic_dataset_blocks_training(self):
        """Interdire l'entrainement sur une source synthetique."""

        session = self.create_persistent_session(
            mining_run=self.mining_run
        )

        self.submit_category(
            session,
            NegativeCategory.CLOUD,
        )

        self.run_export(
            [session],
            mining_run=self.mining_run,
        )

        dataset = load_verified_dataset(
            self.output_dir
        )

        quality = assess_dataset_quality(
            dataset
        )

        self.assertEqual(
            quality["status"],
            "BLOCKED",
        )

        self.assertIn(
            "Actual M2 prediction provenance is required.",
            quality["blockers"],
        )

        with self.assertRaisesRegex(
            ValueError,
            "Dataset is not ready for training",
        ):

            require_training_readiness(
                dataset
            )

    # =================================================
    # 10. Tests de Training Readiness
    # =================================================

    def test_complete_training_readiness(self):
        """Valider les controles techniques avant entrainement."""

        dataset = self.create_balanced_dataset()

        readiness = require_training_readiness(
            dataset
        )

        self.assertEqual(
            readiness["status"],
            "TECHNICAL_CHECKS_PASSED",
        )

        self.assertTrue(
            readiness["quality"]["minimum_requirements_met"]
        )

        self.assertEqual(
            readiness["image_audit"]["status"],
            "PASS",
        )

        self.assertEqual(
            readiness["image_audit"]["roi_images_validated"],
            4,
        )

        self.assertEqual(
            readiness["image_audit"]["context_images_validated"],
            4,
        )

        # La fixture ne constitue pas une validation
        # scientifique suffisante pour un vrai modele.
        self.assertEqual(
            readiness["scientific_readiness"],
            "not_assessed",
        )

    def test_modified_dataframe_blocks_training(self):
        """Detecter une modification des donnees en memoire."""

        dataset = self.create_balanced_dataset()

        # Modifier une feature du DataFrame charge.
        dataset.train.at[
            dataset.train.index[0],
            "confidence",
        ] = 0.10

        with self.assertRaisesRegex(
            ValueError,
            "Dataset metadata changed after loading",
        ):

            require_training_readiness(
                dataset
            )

    def test_corrupted_image_blocks_training(self):
        """Bloquer l'entrainement si une image est corrompue."""

        dataset = self.create_balanced_dataset()

        row = dataset.train.iloc[0]

        roi_path = (
            self.output_dir / row["roi_path"]
        )

        # Corrompre uniquement une fixture temporaire.
        roi_path.write_bytes(
            b"Corrupted temporary ROI"
        )

        with self.assertRaisesRegex(
            ValueError,
            "Exported image hash mismatch",
        ):

            require_training_readiness(
                dataset
            )

    # =================================================
    # 11. Tests de prevention du feature leakage
    # =================================================

    def test_allowed_detector_features(self):
        """Accepter uniquement les features autorisees."""

        columns = [
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
        ]

        validated = validate_model_feature_columns(
            columns
        )

        self.assertEqual(
            validated,
            tuple(columns),
        )

    def test_ground_truth_features_are_rejected(self):
        """Refuser les variables revelant le label humain."""

        for column in (
            "binary_label",
            "category",
            "review_status",
        ):

            with self.subTest(column=column):

                with self.assertRaisesRegex(
                    ValueError,
                    "Forbidden model features",
                ):

                    validate_model_feature_columns(
                        ["confidence", column]
                    )

    def test_ignition_offset_feature_is_rejected(self):
        """Interdire l'information future sur l'ignition."""

        with self.assertRaisesRegex(
            ValueError,
            "Forbidden model features",
        ):

            validate_model_feature_columns(
                [
                    "confidence",
                    "relative_seconds",
                ]
            )

    def test_identity_features_are_rejected(self):
        """Refuser les variables identifiant les observations."""

        for column in (
            "candidate_id",
            "sequence_id",
            "annotator_id",
            "source_image_path",
            "split",
        ):

            with self.subTest(column=column):

                with self.assertRaisesRegex(
                    ValueError,
                    "Forbidden model features",
                ):

                    validate_model_feature_columns(
                        [column]
                    )

    def test_unregistered_feature_is_rejected(self):
        """Interdire les features non encore enregistrees."""

        with self.assertRaisesRegex(
            ValueError,
            "Unregistered model features",
        ):

            validate_model_feature_columns(
                [
                    "confidence",
                    "unknown_feature",
                ]
            )

    def test_duplicate_feature_is_rejected(self):
        """Refuser la duplication d'une variable explicative."""

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate model feature columns",
        ):

            validate_model_feature_columns(
                [
                    "confidence",
                    "confidence",
                ]
            )

    def test_empty_feature_selection_is_rejected(self):
        """Refuser un modele sans variable explicative."""

        with self.assertRaisesRegex(
            ValueError,
            "At least one feature is required",
        ):

            validate_model_feature_columns([])


# =====================================================
# 12. Execution directe des tests
# =====================================================

if __name__ == "__main__":
    unittest.main()
