
"""Tests fonctionnels du dataset humain verifie M4."""

import csv
import hashlib
import json
import unittest

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import test_annotation_session as fixtures

from src.false_alarms.contract import (
    DatasetSplit,
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.annotation_session import (
    AnnotationSession,
)

from src.false_alarms.verified_dataset import (
    VERIFIED_MANIFEST_COLUMNS,
    collect_verified_examples,
    consolidate_verified_sessions,
    export_verified_dataset,
    validate_cross_split_integrity,
    verify_exported_dataset_files,
)


# =====================================================
# 1. Configuration et reutilisation des fixtures
# =====================================================

class TestVerifiedDataset(unittest.TestCase):
    """Tester le pipeline complet d'export M4."""

    def setUp(self):
        """Preparer les images et la base SQLite temporaire."""

        # Reutiliser les fixtures du moteur d'annotation.
        fixtures.TestAnnotationSession.setUp(self)

        self.database_path = (
            self.root / "verified_annotations.sqlite3"
        )

        self.output_dir = (
            self.root / "verified_dataset"
        )

        # Simuler la provenance M2 uniquement pour les tests.
        self.m2_run = self.create_declared_m2_run()

        # Construire une provenance strictement reservee
        # aux fixtures synthetiques de ce module.
        self.bound_run = self.build_test_bound_run()

    def build_test_bound_run(self):
        """
        Construire une liaison artificielle de test.

        Ne pas utiliser cette fonction en production.
        Elle ne valide aucune livraison M2 reelle.
        """

        from collections import Counter

        from src.false_alarms.coordinate_transform import (
            ImageDimensions,
        )

        from src.false_alarms.provenance_binding import (
            FrameBinding,
            BoundMiningRun,
        )

        # Regrouper les candidats provenant de la meme image.
        candidates = (
            self.m2_run.train_candidates
            + self.m2_run.val_candidates
        )

        counts = Counter(
            loaded.candidate.image_path
            for loaded in candidates
        )

        bindings = {}

        for loaded in candidates:

            candidate = loaded.candidate

            image_path = (
                self.image_root
                / candidate.image_path
            )

            # Calculer les empreintes sur les images
            # artificielles effectivement utilisees.
            image_hash = hashlib.sha256(
                image_path.read_bytes()
            ).hexdigest()

            filename = Path(
                candidate.image_path
            ).name

            binding = FrameBinding(
                sequence=candidate.sequence_id,
                filename=filename,
                split=candidate.split,
                offset=candidate.relative_seconds,
                original_dimensions=ImageDimensions(
                    loaded.image_width,
                    loaded.image_height,
                ),
                image_sha256=image_hash,
                boxes_count=counts[
                    candidate.image_path
                ],
            )

            previous = bindings.get(binding.key)

            if previous is not None and previous != binding:
                raise ValueError(
                    "Inconsistent synthetic frame binding"
                )

            bindings[binding.key] = binding

        # Empreinte artificielle identifiant cette fixture.
        # Aucun rapport de conversion reel n'est revendique.
        fixture_payload = {
            "scope": "synthetic-test-only",
            "mining_report_sha256": (
                self.m2_run.mining_report_sha256
            ),
            "images": [
                {
                    "sequence": key[0],
                    "filename": key[1],
                    "sha256": binding.image_sha256,
                }
                for key, binding in sorted(
                    bindings.items()
                )
            ],
        }

        conversion_hash = hashlib.sha256(
            json.dumps(
                fixture_payload,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        return BoundMiningRun(
            mining_run=self.m2_run,
            conversion_report_sha256=conversion_hash,
            frame_bindings=bindings,
        )

    def get_test_binding(self, mining_run):
        """Retourner uniquement la liaison de la fixture M2."""

        if mining_run.prediction_source == "synthetic":
            return None

        if mining_run != self.m2_run:
            raise ValueError(
                "Unexpected mining run in test fixture"
            )

        return self.bound_run

    # =================================================
    # 2. Fonctions utilitaires
    # =================================================

    def create_candidate(self, *args, **kwargs):
        """Reutiliser la creation des candidats de test."""

        return fixtures.TestAnnotationSession.create_candidate(
            self,
            *args,
            **kwargs,
        )

    def create_declared_m2_run(self):
        """Construire un run M2 artificiel pour les tests."""

        return fixtures.TestAnnotationSession.create_declared_m2_run(
            self
        )

    def create_persistent_session(
        self,
        split=DatasetSplit.TRAIN,
        mining_run=None,
        annotator_id="verified-test",
    ):
        """Creer une session SQLite persistante."""

        if mining_run is None:
            mining_run = self.m2_run

        return AnnotationSession.create_persistent_session(
            mining_run=mining_run,
            annotator_id=annotator_id,
            database_path=self.database_path,
            split=split,
            image_root=self.image_root,
            context_ratio=0.25,
            bound_run=self.get_test_binding(mining_run),
        )

    def submit_category(self, session, category):
        """Soumettre une decision humaine artificielle."""

        # UNKNOWN correspond a une decision ambigue.
        review_status = (
            ReviewStatus.AMBIGUOUS
            if category == NegativeCategory.UNKNOWN
            else ReviewStatus.VERIFIED
        )

        roi = session.load_current_roi(
            refresh=True
        )

        return session.submit_annotation(
            category=category,
            review_status=review_status,
            notes="Decision artificielle pour test fonctionnel.",
            displayed_roi=roi,
        )

    def collect_examples(
        self,
        session,
        mining_run=None,
    ):
        """Collecter les exemples persistants admissibles."""

        if mining_run is None:
            mining_run = self.m2_run

        return collect_verified_examples(
            mining_run=mining_run,
            session_id=session.session_id,
            database_path=self.database_path,
            image_root=self.image_root,
            bound_run=self.get_test_binding(mining_run),
        )

    def run_export(
        self,
        sessions,
        mining_run=None,
        output_dir=None,
    ):
        """Executer le pipeline global d'export."""

        if mining_run is None:
            mining_run = self.m2_run

        if output_dir is None:
            output_dir = self.output_dir

        return export_verified_dataset(
            mining_run=mining_run,
            session_ids=[
                session.session_id
                for session in sessions
            ],
            database_path=self.database_path,
            output_dir=output_dir,
            image_root=self.image_root,
            bound_run=self.get_test_binding(mining_run),
        )

    def read_manifest(self, split, output_dir=None):
        """Lire un manifeste CSV genere."""

        if output_dir is None:
            output_dir = self.output_dir

        manifest_path = (
            Path(output_dir)
            / f"{split.value}_manifest.csv"
        )

        with manifest_path.open(
            "r",
            encoding="utf-8",
            newline="",
        ) as file:

            reader = csv.DictReader(file)

            self.assertEqual(
                tuple(reader.fieldnames or ()),
                VERIFIED_MANIFEST_COLUMNS,
            )

            return list(reader)

    # =================================================
    # 3. Tests fonctionnels de l'export
    # =================================================

    def test_complete_train_val_export(self):
        """Verifier le pipeline SQLite vers PNG et CSV."""

        train_session = self.create_persistent_session(
            split=DatasetSplit.TRAIN
        )

        val_session = self.create_persistent_session(
            split=DatasetSplit.VAL
        )

        # Annoter deux candidats TRAIN.
        self.submit_category(
            train_session,
            NegativeCategory.CLOUD,
        )

        train_session.go_to(1)

        self.submit_category(
            train_session,
            NegativeCategory.SMOKE,
        )

        # Annoter un candidat VAL.
        self.submit_category(
            val_session,
            NegativeCategory.SMOKE,
        )

        # Executer le pipeline complet.
        report = self.run_export(
            [train_session, val_session]
        )

        self.assertTrue(
            self.output_dir.is_dir()
        )

        self.assertEqual(
            report["export_status"],
            "completed",
        )

        self.assertEqual(
            report["total_examples"],
            3,
        )

        self.assertEqual(
            report["total_exported_png_files"],
            6,
        )

        self.assertEqual(
            report["train"]["total_examples"],
            2,
        )

        self.assertEqual(
            report["val"]["total_examples"],
            1,
        )

        self.assertEqual(
            report["data_leakage_checks"]["status"],
            "PASS",
        )

        # VAL ne contient qu'une seule classe.
        self.assertFalse(
            report["minimum_binary_class_coverage"]
        )

        train_rows = self.read_manifest(
            DatasetSplit.TRAIN
        )

        val_rows = self.read_manifest(
            DatasetSplit.VAL
        )

        self.assertEqual(len(train_rows), 2)
        self.assertEqual(len(val_rows), 1)

        self.assertEqual(
            {row["binary_label"] for row in train_rows},
            {"0", "1"},
        )

        self.assertEqual(
            val_rows[0]["binary_label"],
            "1",
        )

        # Verifier les fichiers PNG et leurs empreintes.
        for row in train_rows + val_rows:

            for image_type in ("roi", "context"):

                image_path = (
                    self.output_dir
                    / row[f"{image_type}_path"]
                )

                self.assertTrue(
                    image_path.is_file()
                )

                actual_hash = hashlib.sha256(
                    image_path.read_bytes()
                ).hexdigest()

                self.assertEqual(
                    actual_hash,
                    row[f"{image_type}_sha256"],
                )

                with Image.open(image_path) as image:

                    self.assertEqual(
                        image.format,
                        "PNG",
                    )

                    image.verify()

        # Verifier le rapport JSON physique.
        report_path = (
            self.output_dir
            / "dataset_report.json"
        )

        restored_report = json.loads(
            report_path.read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(
            restored_report,
            report,
        )

        # Verifier les empreintes des manifestes.
        for name, expected_hash in (
            report["manifest_hashes"].items()
        ):

            actual_hash = hashlib.sha256(
                (self.output_dir / name).read_bytes()
            ).hexdigest()

            self.assertEqual(
                actual_hash,
                expected_hash,
            )

    # =================================================
    # 4. Tests des revisions humaines
    # =================================================

    def test_only_latest_revision_is_exported(self):
        """Conserver uniquement la derniere revision."""

        session = self.create_persistent_session()

        first = self.submit_category(
            session,
            NegativeCategory.CLOUD,
        )

        latest = self.submit_category(
            session,
            NegativeCategory.FOG,
        )

        examples = self.collect_examples(session)

        self.assertEqual(
            len(examples),
            1,
        )

        self.assertEqual(
            examples[0].category,
            NegativeCategory.FOG,
        )

        self.assertEqual(
            examples[0].annotation.annotation_id,
            latest.annotation_id,
        )

        self.assertNotEqual(
            examples[0].annotation.annotation_id,
            first.annotation_id,
        )

        self.assertEqual(
            examples[0].binary_label,
            0,
        )

    def test_latest_ambiguous_revision_is_excluded(self):
        """Exclure un candidat devenu ambigu."""

        session = self.create_persistent_session()

        self.submit_category(
            session,
            NegativeCategory.CLOUD,
        )

        self.submit_category(
            session,
            NegativeCategory.UNKNOWN,
        )

        examples = self.collect_examples(session)

        self.assertEqual(
            examples,
            (),
        )

    def test_pending_candidates_are_excluded(self):
        """Ne pas exporter les candidats non annotes."""

        session = self.create_persistent_session()

        self.submit_category(
            session,
            NegativeCategory.SMOKE,
        )

        examples = self.collect_examples(session)

        self.assertEqual(
            len(examples),
            1,
        )

        self.assertEqual(
            session.total_candidates,
            3,
        )

        self.assertEqual(
            examples[0].binary_label,
            1,
        )

    def test_empty_session_exports_empty_dataset(self):
        """Produire un rapport explicite sans annotations."""

        session = self.create_persistent_session()

        report = self.run_export([session])

        self.assertEqual(
            report["export_status"],
            "empty",
        )

        self.assertEqual(
            report["total_examples"],
            0,
        )

        self.assertFalse(
            report["minimum_binary_class_coverage"]
        )

        self.assertEqual(
            self.read_manifest(DatasetSplit.TRAIN),
            [],
        )

        self.assertEqual(
            self.read_manifest(DatasetSplit.VAL),
            [],
        )

        self.assertEqual(
            list(self.output_dir.rglob("*.png")),
            [],
        )

    # =================================================
    # 5. Tests de provenance des predictions
    # =================================================

    def test_synthetic_annotations_are_excluded(self):
        """Exclure les annotations issues du run synthetique."""

        session = self.create_persistent_session(
            mining_run=self.mining_run
        )

        self.submit_category(
            session,
            NegativeCategory.CLOUD,
        )

        # Verifier que la decision humaine existe.
        self.assertEqual(
            len(session.latest_annotations),
            1,
        )

        # Une annotation synthetique ne doit jamais
        # devenir un exemple du dataset M4.
        examples = self.collect_examples(
            session,
            mining_run=self.mining_run,
        )

        self.assertEqual(
            examples,
            (),
        )

        # Verifier egalement le pipeline complet.
        report = self.run_export(
            [session],
            mining_run=self.mining_run,
        )

        self.assertEqual(
            report["export_status"],
            "empty",
        )

        self.assertEqual(
            report["total_examples"],
            0,
        )

        self.assertFalse(
            report["synthetic_predictions_included"]
        )

        self.assertEqual(
            report["source_run"]["prediction_source"],
            "synthetic",
        )

        self.assertEqual(
            list(self.output_dir.rglob("*.png")),
            [],
        )

    def test_session_provenance_mismatch_is_rejected(self):
        """Refuser une session liee a un autre run."""

        session = self.create_persistent_session()

        self.submit_category(
            session,
            NegativeCategory.CLOUD,
        )

        # Tenter de charger une session M2
        # avec le run synthetique original.
        with self.assertRaises(ValueError):

            self.collect_examples(
                session,
                mining_run=self.mining_run,
            )

    # =================================================
    # 6. Tests de consolidation des sessions
    # =================================================

    def test_distinct_sessions_are_consolidated(self):
        """Fusionner des sessions sans candidats dupliques."""

        first_session = self.create_persistent_session(
            annotator_id="annotator-one"
        )

        second_session = self.create_persistent_session(
            annotator_id="annotator-two"
        )

        # Annoter le premier candidat.
        first_annotation = self.submit_category(
            first_session,
            NegativeCategory.CLOUD,
        )

        # Annoter un autre candidat dans la seconde session.
        second_session.go_to(1)

        second_annotation = self.submit_category(
            second_session,
            NegativeCategory.SMOKE,
        )

        examples = consolidate_verified_sessions(
            mining_run=self.m2_run,
            session_ids=[
                first_session.session_id,
                second_session.session_id,
            ],
            database_path=self.database_path,
            image_root=self.image_root,
            bound_run=self.bound_run,
        )

        self.assertEqual(
            len(examples),
            2,
        )

        self.assertEqual(
            {
                example.annotation.annotation_id
                for example in examples
            },
            {
                first_annotation.annotation_id,
                second_annotation.annotation_id,
            },
        )

        # Verifier la tracabilite des deux annotateurs.
        self.assertEqual(
            {
                example.annotation.annotator_id
                for example in examples
            },
            {
                "annotator-one",
                "annotator-two",
            },
        )

        # Verifier le pipeline global apres consolidation.
        report = self.run_export(
            [first_session, second_session]
        )

        self.assertEqual(
            report["total_examples"],
            2,
        )

        self.assertEqual(
            report["train"]["unique_annotators"],
            2,
        )

        self.assertEqual(
            len(report["train"]["annotation_sessions"]),
            2,
        )

    def test_duplicate_candidate_across_sessions_is_rejected(self):
        """Refuser deux decisions sur le meme candidat."""

        first_session = self.create_persistent_session(
            annotator_id="annotator-one"
        )

        second_session = self.create_persistent_session(
            annotator_id="annotator-two"
        )

        # Les deux sessions annotent le meme candidat,
        # mais avec des categories contradictoires.
        self.submit_category(
            first_session,
            NegativeCategory.CLOUD,
        )

        self.submit_category(
            second_session,
            NegativeCategory.SMOKE,
        )

        # Ne pas choisir arbitrairement une annotation.
        with self.assertRaisesRegex(
            ValueError,
            "Multiple verified annotations",
        ):

            self.run_export(
                [first_session, second_session]
            )

        # Aucun dataset final ne doit etre publie.
        self.assertFalse(
            self.output_dir.exists()
        )

    def test_duplicate_session_identifier_is_rejected(self):
        """Refuser une session fournie plusieurs fois."""

        session = self.create_persistent_session()

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate annotation session identifiers",
        ):

            self.run_export(
                [session, session]
            )

        self.assertFalse(
            self.output_dir.exists()
        )

    def test_session_order_does_not_change_export(self):
        """Verifier la reproductibilite de la consolidation."""

        train_session = self.create_persistent_session(
            split=DatasetSplit.TRAIN
        )

        val_session = self.create_persistent_session(
            split=DatasetSplit.VAL
        )

        self.submit_category(
            train_session,
            NegativeCategory.CLOUD,
        )

        self.submit_category(
            val_session,
            NegativeCategory.SMOKE,
        )

        # Premier export.
        first_report = self.run_export(
            [train_session, val_session]
        )

        # Second export avec ordre inverse des sessions.
        second_output = (
            self.root / "verified_dataset_second"
        )

        second_report = self.run_export(
            [val_session, train_session],
            output_dir=second_output,
        )

        # Les rapports doivent etre identiques.
        self.assertEqual(
            first_report,
            second_report,
        )

        # Comparer tous les fichiers des deux exports.
        first_files = {
            path.relative_to(self.output_dir)
            for path in self.output_dir.rglob("*")
            if path.is_file()
        }

        second_files = {
            path.relative_to(second_output)
            for path in second_output.rglob("*")
            if path.is_file()
        }

        self.assertEqual(
            first_files,
            second_files,
        )

        for relative_path in first_files:

            self.assertEqual(
                (self.output_dir / relative_path).read_bytes(),
                (second_output / relative_path).read_bytes(),
            )

    # =================================================
    # 7. Tests d'integrite des images
    # =================================================

    def test_modified_source_image_is_rejected(self):
        """Refuser une image modifiee apres annotation."""

        session = self.create_persistent_session()

        self.submit_category(
            session,
            NegativeCategory.CLOUD,
        )

        # Recuperer l'image originale annotee.
        image_path = (
            self.image_root
            / session.current_candidate.candidate.image_path
        )

        original_content = image_path.read_bytes()

        try:

            # Modifier uniquement une image temporaire.
            with Image.new(
                "RGB",
                (
                    fixtures.IMAGE_WIDTH,
                    fixtures.IMAGE_HEIGHT,
                ),
                (255, 0, 255),
            ) as image:

                image.save(
                    image_path,
                    format="JPEG",
                    quality=95,
                )

            # L'empreinte ne correspond plus a l'annotation.
            with self.assertRaises(ValueError):

                self.run_export([session])

            self.assertFalse(
                self.output_dir.exists()
            )

        finally:

            # Restaurer exactement le contenu original.
            image_path.write_bytes(
                original_content
            )

    def test_corrupted_exported_png_is_rejected(self):
        """Detecter la corruption d'une ROI exportee."""

        session = self.create_persistent_session()

        self.submit_category(
            session,
            NegativeCategory.CLOUD,
        )

        self.run_export([session])

        rows = self.read_manifest(
            DatasetSplit.TRAIN
        )

        # Restaurer le type numerique utilise en memoire.
        for row in rows:
            row["binary_label"] = int(
                row["binary_label"]
            )

        # Corrompre volontairement une ROI temporaire.
        roi_path = (
            self.output_dir
            / rows[0]["roi_path"]
        )

        roi_path.write_bytes(
            b"corrupted PNG content"
        )

        with self.assertRaisesRegex(
            ValueError,
            "Exported image hash mismatch",
        ):

            verify_exported_dataset_files(
                rows=rows,
                output_dir=self.output_dir,
            )

    # =================================================
    # 8. Tests de data leakage
    # =================================================

    def test_cross_split_image_hash_leakage(self):
        """Detecter une meme image dans TRAIN et VAL."""

        # Identifier les candidats avant la creation
        # des sessions persistantes.
        train_candidate = self.m2_run.train_candidates[0]
        val_candidate = self.m2_run.val_candidates[0]

        # Recuperer les chemins des deux images.
        train_path = (
            self.image_root
            / train_candidate.candidate.image_path
        )

        val_path = (
            self.image_root
            / val_candidate.candidate.image_path
        )

        original_val_content = val_path.read_bytes()

        try:

            # Introduire volontairement un doublon exact
            # avant les annotations humaines.
            val_path.write_bytes(
                train_path.read_bytes()
            )

            # Construire la provenance APRES introduction
            # du doublon, mais AVANT toute annotation.
            # Le test doit atteindre le controle de fuite
            # inter-partitions, pas echouer sur un hash modifie.
            self.bound_run = self.build_test_bound_run()

            train_session = self.create_persistent_session(
                split=DatasetSplit.TRAIN
            )

            val_session = self.create_persistent_session(
                split=DatasetSplit.VAL
            )

            self.submit_category(
                train_session,
                NegativeCategory.CLOUD,
            )

            self.submit_category(
                val_session,
                NegativeCategory.CLOUD,
            )

            # Le pipeline doit detecter le meme SHA-256.
            with self.assertRaisesRegex(
                ValueError,
                "Cross-split leakage detected: image_sha256",
            ):

                self.run_export(
                    [train_session, val_session]
                )

            # Aucun dataset incomplet ne doit etre publie.
            self.assertFalse(
                self.output_dir.exists()
            )

            # Verifier le nettoyage du staging.
            self.assertEqual(
                list(
                    self.root.glob(
                        f".{self.output_dir.name}_*"
                    )
                ),
                [],
            )

        finally:

            val_path.write_bytes(
                original_val_content
            )

            # Restaurer egalement la provenance de la fixture.
            self.bound_run = self.build_test_bound_run()

    def test_cross_split_sequence_leakage(self):
        """Detecter une sequence partagee entre partitions."""

        train_row = {
            "split": "train",
            "candidate_id": "candidate-train",
            "annotation_id": "annotation-train",
            "sequence_id": "shared-sequence",
            "source_image_path": "train/image.jpg",
            "image_sha256": "a" * 64,
            "roi_sha256": "b" * 64,
            "context_sha256": "c" * 64,
        }

        val_row = {
            "split": "val",
            "candidate_id": "candidate-val",
            "annotation_id": "annotation-val",
            "sequence_id": "shared-sequence",
            "source_image_path": "val/image.jpg",
            "image_sha256": "d" * 64,
            "roi_sha256": "e" * 64,
            "context_sha256": "f" * 64,
        }

        # Tester directement le controle inter-partitions.
        with self.assertRaisesRegex(
            ValueError,
            "Cross-split leakage detected: sequence_id",
        ):

            validate_cross_split_integrity(
                train_rows=[train_row],
                val_rows=[val_row],
            )

    def test_cross_split_crop_hash_leakage(self):
        """Detecter une ROI identique a un Context VAL."""

        train_row = {
            "split": "train",
            "candidate_id": "candidate-train",
            "annotation_id": "annotation-train",
            "sequence_id": "sequence-train",
            "source_image_path": "train/image.jpg",
            "image_sha256": "a" * 64,
            "roi_sha256": "b" * 64,
            "context_sha256": "c" * 64,
        }

        val_row = {
            "split": "val",
            "candidate_id": "candidate-val",
            "annotation_id": "annotation-val",
            "sequence_id": "sequence-val",
            "source_image_path": "val/image.jpg",
            "image_sha256": "d" * 64,
            "roi_sha256": "e" * 64,
            "context_sha256": "b" * 64,
        }

        with self.assertRaisesRegex(
            ValueError,
            "Identical exported crops detected",
        ):

            validate_cross_split_integrity(
                train_rows=[train_row],
                val_rows=[val_row],
            )

    # =================================================
    # 9. Tests de robustesse et rollback
    # =================================================

    def test_existing_dataset_is_not_overwritten(self):
        """Proteger un dataset deja exporte."""

        session = self.create_persistent_session()

        self.submit_category(
            session,
            NegativeCategory.CLOUD,
        )

        self.run_export([session])

        # Sauvegarder les empreintes du premier export.
        original_hashes = {
            path.relative_to(self.output_dir):
                hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
            for path in self.output_dir.rglob("*")
            if path.is_file()
        }

        # Refuser une seconde publication au meme endroit.
        with self.assertRaises(FileExistsError):

            self.run_export([session])

        # Verifier que le premier export reste intact.
        current_hashes = {
            path.relative_to(self.output_dir):
                hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
            for path in self.output_dir.rglob("*")
            if path.is_file()
        }

        self.assertEqual(
            original_hashes,
            current_hashes,
        )

    def test_export_failure_rolls_back_staging(self):
        """Nettoyer le staging apres une erreur tardive."""

        session = self.create_persistent_session()

        self.submit_category(
            session,
            NegativeCategory.CLOUD,
        )

        # Simuler une erreur apres l'export des PNG
        # et la generation des manifestes.
        with patch(
            "src.false_alarms.verified_dataset."
            "write_verified_dataset_report",
            side_effect=OSError(
                "Simulated report writing failure"
            ),
        ):

            with self.assertRaisesRegex(
                OSError,
                "Simulated report writing failure",
            ):

                self.run_export([session])

        # Aucun dataset final ne doit etre publie.
        self.assertFalse(
            self.output_dir.exists()
        )

        # Aucun staging incomplet ne doit rester.
        self.assertEqual(
            list(
                self.root.glob(
                    f".{self.output_dir.name}_*"
                )
            ),
            [],
        )

        # Verifier que la session SQLite reste exploitable.
        examples = self.collect_examples(session)

        self.assertEqual(
            len(examples),
            1,
        )

        # Relancer normalement apres l'erreur.
        report = self.run_export([session])

        self.assertEqual(
            report["export_status"],
            "completed",
        )

        self.assertEqual(
            report["total_examples"],
            1,
        )


# =====================================================
# 10. Execution directe des tests
# =====================================================

if __name__ == "__main__":
    unittest.main()
