"""Tests d'intégration de bout en bout du pipeline M4 Multirun."""

from __future__ import annotations

import json
import unittest

from pathlib import Path

from PIL import Image

import test_m2_real_connector as fixtures

from src.false_alarms.contract import (
    DatasetSplit,
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.candidate_export import (
    compute_file_sha256,
)

from src.false_alarms.m2_real_connector import (
    run_m2_real_connector,
)

from src.false_alarms.mining_pipeline import (
    run_mining_pipeline,
)

from src.false_alarms.provenance_binding import (
    load_bound_mining_run,
)

from src.false_alarms.annotation_session import (
    AnnotationSession,
)

from src.false_alarms.multirun_dataset import (
    MultirunSource,
    export_multirun_dataset,
)

from src.false_alarms.data_science.dataset_loader import (
    load_verified_dataset,
    load_candidate_images,
    audit_dataset_images,
)


class TestMultirunE2E(unittest.TestCase):
    """Tester les composants M4 sans mocks ni données de production."""

    def setUp(self):
        """Préparer un environnement temporaire isolé."""

        # Réutiliser les fixtures existantes sans hériter
        # de tous les tests du connecteur M2.
        self.fixture = fixtures.TestM2RealConnector()

        self.addCleanup(self.fixture.doCleanups)

        self.fixture.setUp()

        self.f = self.fixture

        # Différencier les pixels TRAIN et VAL pour éviter
        # une fuite artificielle liée aux images des fixtures.
        with Image.new(
            "RGB",
            self.f.val_dimensions.as_tuple(),
            color=(160, 90, 45),
        ) as image:

            image.save(
                self.f.val_image,
                format="JPEG",
                quality=95,
            )

        self.output_dir = (
            self.f.root / "multirun_e2e_dataset"
        )

        self.database_path = (
            self.f.root / "multirun_e2e.sqlite3"
        )

    def write_predictions(self, path, records):
        """Écrire les prédictions de test dans un JSONL dédié."""

        with path.open(
            "w",
            encoding="utf-8",
        ) as stream:

            for record in records:

                stream.write(
                    json.dumps(record) + "\n"
                )

        return path

    def prepare_run(self, split):
        """Exécuter la conversion et le mining d'une partition."""

        # Chaque partition possède ses propres fichiers
        # de prédictions et rapports de provenance.
        conversion_dir = (
            self.f.root / f"conversion_{split.value}"
        )

        mining_dir = (
            self.f.root / f"mining_{split.value}"
        )

        predictions_path = (
            self.f.root / f"predictions_{split.value}.jsonl"
        )

        dimensions_path = None

        if split == DatasetSplit.TRAIN:

            config = self.f.train_config

            records = [
                self.f.create_train_prediction()
            ]

            # Les prédictions TRAIN utilisent ici des
            # coordonnées redimensionnées de 160 x 120.
            dimensions_path = (
                self.f.write_dimension_metadata([
                    [
                        self.f.train_sequence,
                        self.f.train_file,
                        160,
                        120,
                    ]
                ])
            )

        elif split == DatasetSplit.VAL:

            config = self.f.val_config

            records = [
                self.f.create_val_prediction()
            ]

        else:

            raise ValueError(
                "TEST partition is forbidden"
            )

        self.write_predictions(
            predictions_path,
            records,
        )

        # 1. Normaliser les prédictions M2.
        run_m2_real_connector(
            manifest_path=self.f.manifest_path,
            predictions_path=predictions_path,
            evidence_path=self.f.evidence_path,
            output_dir=conversion_dir,
            config=config,
            source_dimensions_path=dimensions_path,
        )

        # 2. Exécuter le mining avec le seuil commun.
        run_mining_pipeline(
            manifest_path=(
                conversion_dir / "selected_manifest.csv"
            ),
            predictions_path=(
                conversion_dir
                / "normalized_predictions.jsonl"
            ),
            output_dir=mining_dir,
            model_version=config.provenance.model_version,
            min_confidence=0.10,
            prediction_source="m2",
        )

        # 3. Calculer les empreintes des rapports produits.
        conversion_hash = compute_file_sha256(
            conversion_dir / "conversion_report.json"
        )

        mining_hash = compute_file_sha256(
            mining_dir / "mining_report.json"
        )

        # 4. Charger les données avec leur provenance liée.
        bound_run = load_bound_mining_run(
            conversion_dir=conversion_dir,
            mining_dir=mining_dir,
            expected_conversion_report_sha256=(
                conversion_hash
            ),
            expected_mining_report_sha256=(
                mining_hash
            ),
        )

        return (
            bound_run,
            conversion_dir,
            mining_dir,
            conversion_hash,
            mining_hash,
        )

    def annotate_run(self, split, category):
        """Créer et restaurer une annotation SQLite de test."""

        (
            bound_run,
            conversion_dir,
            mining_dir,
            conversion_hash,
            mining_hash,
        ) = self.prepare_run(split)

        # 5. Créer une session persistante liée à M2.
        session = (
            AnnotationSession.create_persistent_session(
                mining_run=bound_run.mining_run,
                annotator_id="multirun-e2e-test",
                database_path=self.database_path,
                split=split,
                image_root=self.f.image_root,
                context_ratio=0.25,
                bound_run=bound_run,
            )
        )

        self.assertTrue(session.is_persistent)

        self.assertEqual(
            session.total_candidates,
            1,
        )

        candidate_id = (
            session.current_candidate.candidate_id
        )

        # 6. Extraire les pixels liés à la provenance.
        roi = session.load_current_roi()

        self.assertIsNotNone(roi)

        # 7. Simuler une décision humaine exclusivement
        # dans la base temporaire du test.
        session.submit_annotation(
            category=category,
            review_status=ReviewStatus.VERIFIED,
            notes="E2E simulated annotation - test only",
            displayed_roi=roi,
        )

        session_id = session.session_id

        self.assertIsNotNone(session_id)

        # 8. Restaurer la session depuis SQLite.
        restored = AnnotationSession.restore_from_store(
            session_id=session_id,
            mining_run=bound_run.mining_run,
            database_path=self.database_path,
            image_root=self.f.image_root,
            bound_run=bound_run,
        )

        self.assertEqual(
            restored.session_id,
            session_id,
        )

        self.assertIsNotNone(
            restored.current_annotation
        )

        # 9. Construire la source Multirun documentée.
        source = MultirunSource(
            conversion_dir=conversion_dir,
            mining_dir=mining_dir,
            conversion_report_sha256=conversion_hash,
            mining_report_sha256=mining_hash,
            database_path=self.database_path,
            image_root=self.f.image_root,
            session_ids=(session_id,),
            split=split,
        )

        return source, candidate_id

    def test_complete_multirun_pipeline(self):
        """Tester le parcours complet TRAIN et VAL."""

        # Créer un négatif TRAIN simulé.
        train_source, train_candidate_id = (
            self.annotate_run(
                DatasetSplit.TRAIN,
                NegativeCategory.CLOUD,
            )
        )

        # Créer un positif VAL simulé.
        val_source, val_candidate_id = (
            self.annotate_run(
                DatasetSplit.VAL,
                NegativeCategory.SMOKE,
            )
        )

        self.assertNotEqual(
            train_candidate_id,
            val_candidate_id,
        )

        # 10. Consolider les deux runs et publier
        # le dataset physique avec provenance V2.
        export_multirun_dataset(
            sources=[
                train_source,
                val_source,
            ],
            output_dir=self.output_dir,
        )

        self.assertTrue(
            self.output_dir.is_dir()
        )

        # 11. Relire le dataset avec le véritable
        # Data Science Loader.
        dataset = load_verified_dataset(
            dataset_root=self.output_dir,
        )

        self.assertIsNotNone(dataset)

        # 12. Charger les images des deux partitions.
        train_images = load_candidate_images(
            dataset=dataset,
            candidate_id=train_candidate_id,
            split=DatasetSplit.TRAIN,
        )

        val_images = load_candidate_images(
            dataset=dataset,
            candidate_id=val_candidate_id,
            split=DatasetSplit.VAL,
        )

        self.assertIsNotNone(train_images)

        self.assertIsNotNone(val_images)

        # 13. Auditer toutes les images exportées.
        audit_result = audit_dataset_images(
            dataset
        )

        self.assertIsNotNone(audit_result)

        # 14. Vérifier que les images originales existent.
        self.assertTrue(
            self.f.train_image.is_file()
        )

        self.assertTrue(
            self.f.val_image.is_file()
        )

        # Confirmer que les images originales des deux
        # partitions ne sont pas identiques.
        self.assertNotEqual(
            compute_file_sha256(self.f.train_image),
            compute_file_sha256(self.f.val_image),
        )


if __name__ == "__main__":
    unittest.main()