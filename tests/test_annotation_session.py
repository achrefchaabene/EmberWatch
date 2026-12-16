
"""Tests unitaires et fonctionnels du moteur d'annotation M4."""

import hashlib
import tempfile
import unittest

from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.false_alarms.contract import (
    DatasetSplit,
    HardNegativeCandidate,
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.annotation_contract import (
    HumanAnnotation,
    is_eligible_for_training,
)

from src.false_alarms.candidate_export import (
    generate_candidate_id,
)

from src.false_alarms.candidate_loader import (
    LoadedCandidate,
    LoadedMiningRun,
)

from src.false_alarms.roi_extractor import (
    ExtractedROI,
)

from src.false_alarms.annotation_session import (
    AnnotationSession,
    SessionProgress,
    validate_session_split,
    validate_session_candidates,
)


# =========================================================
# 1. Configuration des fixtures
# =========================================================

MODEL_VERSION = "yolo-smoke@session-test"

REPORT_HASH = "a" * 64

MANIFEST_HASH = "b" * 64

PREDICTIONS_HASH = "c" * 64

ANNOTATOR_ID = "annotator-test"

IMAGE_WIDTH = 320

IMAGE_HEIGHT = 240


# =========================================================
# 2. Classe principale des tests
# =========================================================

class TestAnnotationSession(unittest.TestCase):
    """Tester le moteur de session indépendamment de Tkinter."""

    def setUp(self):
        """Préparer un dataset temporaire pour chaque test."""

        project_root = Path(__file__).resolve().parents[1]

        # Garder les fichiers temporaires sous D:.
        self.temp_directory = tempfile.TemporaryDirectory(
            prefix="annotation_session_test_",
            dir=project_root,
        )

        self.addCleanup(
            self.temp_directory.cleanup
        )

        self.root = Path(
            self.temp_directory.name
        )

        self.image_root = self.root / "figlib"

        self.image_root.mkdir()

        # Construire trois candidats TRAIN.
        self.train_candidates = (
            self.create_candidate(
                sequence_id="20160604_FIRE_rm-n-mobo-c",
                filename="1465063200_-02400.jpg",
                relative_seconds=-2400,
                split=DatasetSplit.TRAIN,
                color=(30, 100, 180),
            ),
            self.create_candidate(
                sequence_id="20160604_FIRE_rm-n-mobo-c",
                filename="1465063260_-02340.jpg",
                relative_seconds=-2340,
                split=DatasetSplit.TRAIN,
                color=(180, 180, 180),
            ),
            self.create_candidate(
                sequence_id="20210113_Borderfire_pi-s-mobo-c",
                filename="1610553600_+00000.jpg",
                relative_seconds=0,
                split=DatasetSplit.TRAIN,
                color=(100, 120, 140),
            ),
        )

        # Construire un candidat VAL artificiel.
        self.val_candidates = (
            self.create_candidate(
                sequence_id="20230101_FIRE_rm-n-mobo-c",
                filename="1672531200_+00060.jpg",
                relative_seconds=60,
                split=DatasetSplit.VAL,
                color=(220, 220, 220),
            ),
        )

        self.mining_run = LoadedMiningRun(
            train_candidates=self.train_candidates,
            val_candidates=self.val_candidates,
            model_version=MODEL_VERSION,
            min_confidence=0.50,
            prediction_source="synthetic",
            mining_report_sha256=REPORT_HASH,
            manifest_sha256=MANIFEST_HASH,
            predictions_sha256=PREDICTIONS_HASH,
        )

    # =====================================================
    # 3. Fonctions utilitaires
    # =====================================================

    def create_candidate(
        self,
        sequence_id,
        filename,
        relative_seconds,
        split,
        color,
    ):
        """Créer une image JPEG et son candidat associé."""

        sequence_directory = (
            self.image_root / sequence_id
        )

        sequence_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        image_path = (
            sequence_directory / filename
        )

        with Image.new(
            "RGB",
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            color,
        ) as image:

            image.save(
                image_path,
                format="JPEG",
                quality=95,
            )

        candidate = HardNegativeCandidate(
            sequence_id=sequence_id,
            image_path=f"{sequence_id}/{filename}",
            relative_seconds=relative_seconds,
            split=split,
            box=(40.2, 30.4, 140.7, 110.8),
            confidence=0.85,
            model_version=MODEL_VERSION,
            category=NegativeCategory.UNKNOWN,
            review_status=ReviewStatus.PENDING,
        )

        return LoadedCandidate(
            candidate_id=generate_candidate_id(
                candidate
            ),
            candidate=candidate,
            prediction_source="synthetic",
            mining_report_sha256=REPORT_HASH,
            manifest_sha256=MANIFEST_HASH,
            predictions_sha256=PREDICTIONS_HASH,
            image_width=IMAGE_WIDTH,
            image_height=IMAGE_HEIGHT,
        )

    def create_session(self, **changes):
        """Construire une session avec des paramètres modifiables."""

        parameters = {
            "mining_run": self.mining_run,
            "annotator_id": ANNOTATOR_ID,
            "split": DatasetSplit.TRAIN,
            "image_root": self.image_root,
            "context_ratio": 0.25,
        }

        parameters.update(changes)

        return AnnotationSession(
            **parameters
        )

    def replace_first_train_candidate(
        self,
        **changes,
    ):
        """Modifier une fixture pour tester les incohérences."""

        first = replace(
            self.train_candidates[0],
            **changes,
        )

        return replace(
            self.mining_run,
            train_candidates=(
                first,
                *self.train_candidates[1:],
            ),
        )

    def create_declared_m2_run(self):
        """Simuler la provenance M2 sans véritable inférence."""

        return replace(
            self.mining_run,
            prediction_source="m2",
            train_candidates=tuple(
                replace(
                    loaded,
                    prediction_source="m2",
                )
                for loaded in self.train_candidates
            ),
            val_candidates=tuple(
                replace(
                    loaded,
                    prediction_source="m2",
                )
                for loaded in self.val_candidates
            ),
        )

    def submit_cloud(self, session):
        """Soumettre une décision artificielle de type nuage."""

        displayed_roi = session.load_current_roi()

        return session.submit_annotation(
            displayed_roi=displayed_roi,
            category=NegativeCategory.CLOUD,
            review_status=ReviewStatus.VERIFIED,
            notes="Nuage visible dans la région de test.",
        )

    def submit_smoke(self, session):
        """Soumettre une décision artificielle de type fumée."""

        displayed_roi = session.load_current_roi()

        return session.submit_annotation(
            displayed_roi=displayed_roi,
            category=NegativeCategory.SMOKE,
            review_status=ReviewStatus.VERIFIED,
            notes="Fumée déclarée pour le test.",
        )

    def submit_ambiguous(self, session):
        """Soumettre une décision artificielle incertaine."""

        displayed_roi = session.load_current_roi()

        return session.submit_annotation(
            displayed_roi=displayed_roi,
            category=NegativeCategory.UNKNOWN,
            review_status=ReviewStatus.AMBIGUOUS,
            notes="Impossible de conclure avec certitude.",
        )

    # =====================================================
    # 4. Validation de la configuration
    # =====================================================

    def test_valid_train_split(self):
        """Accepter la partition TRAIN."""

        validate_session_split(
            DatasetSplit.TRAIN
        )

    def test_valid_val_split(self):
        """Accepter la partition VAL."""

        validate_session_split(
            DatasetSplit.VAL
        )

    def test_test_split_rejected(self):
        """Interdire la partition TEST."""

        with self.assertRaises(ValueError):

            validate_session_split(
                DatasetSplit.TEST
            )

    def test_invalid_split_type(self):
        """Refuser les valeurs qui ne sont pas des enums."""

        for value in (
            "train",
            "val",
            None,
            1,
            True,
        ):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    validate_session_split(value)

    def test_invalid_mining_run_type(self):
        """Refuser un objet qui n'est pas LoadedMiningRun."""

        with self.assertRaises(TypeError):

            self.create_session(
                mining_run={}
            )

    def test_empty_train_partition(self):
        """Refuser une session TRAIN sans candidats."""

        run = replace(
            self.mining_run,
            train_candidates=(),
        )

        with self.assertRaises(ValueError):

            self.create_session(
                mining_run=run
            )

    def test_empty_val_partition(self):
        """Refuser une session VAL sans candidats."""

        run = replace(
            self.mining_run,
            val_candidates=(),
        )

        with self.assertRaises(ValueError):

            self.create_session(
                mining_run=run,
                split=DatasetSplit.VAL,
            )

    def test_invalid_candidate_collection(self):
        """Exiger une collection immuable de candidats."""

        run = replace(
            self.mining_run,
            train_candidates=list(
                self.train_candidates
            ),
        )

        with self.assertRaises(TypeError):

            self.create_session(
                mining_run=run
            )

    def test_duplicate_candidate_identifier(self):
        """Refuser deux candidats avec le même identifiant."""

        run = replace(
            self.mining_run,
            train_candidates=(
                self.train_candidates[0],
                self.train_candidates[0],
            ),
        )

        with self.assertRaises(ValueError):

            self.create_session(
                mining_run=run
            )

    def test_candidate_partition_mismatch(self):
        """Refuser un candidat VAL placé dans TRAIN."""

        run = replace(
            self.mining_run,
            train_candidates=(
                self.val_candidates[0],
            ),
        )

        with self.assertRaises(ValueError):

            self.create_session(
                mining_run=run
            )

    def test_invalid_annotator_id(self):
        """Refuser une identité déclarée vide ou invalide."""

        for value in (
            "",
            "   ",
            None,
            123,
            " annotator ",
        ):

            with self.subTest(value=value):

                with self.assertRaises(
                    (ValueError, TypeError)
                ):

                    self.create_session(
                        annotator_id=value
                    )

    def test_invalid_context_ratio(self):
        """Refuser les ratios hors limites."""

        for value in (
            -0.1,
            2.1,
            float("nan"),
            float("inf"),
            True,
            "0.25",
            None,
        ):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    self.create_session(
                        context_ratio=value
                    )

    def test_initialization_without_image_read(self):
        """Ne pas décoder les images pendant l'initialisation."""

        with patch(
            "src.false_alarms.annotation_session."
            "extract_candidate_roi"
        ) as extractor:

            session = self.create_session()

            self.assertEqual(
                session.total_candidates,
                3,
            )

            extractor.assert_not_called()

    # =====================================================
    # 5. Validation de la provenance
    # =====================================================

    def test_invalid_run_report_hash(self):
        """Refuser une empreinte de rapport invalide."""

        run = replace(
            self.mining_run,
            mining_report_sha256="invalid",
        )

        with self.assertRaises(ValueError):

            self.create_session(
                mining_run=run
            )

    def test_invalid_run_manifest_hash(self):
        """Refuser une empreinte de manifeste invalide."""

        run = replace(
            self.mining_run,
            manifest_sha256="invalid",
        )

        with self.assertRaises(ValueError):

            self.create_session(
                mining_run=run
            )

    def test_invalid_run_predictions_hash(self):
        """Refuser une empreinte de prédictions invalide."""

        run = replace(
            self.mining_run,
            predictions_sha256="invalid",
        )

        with self.assertRaises(ValueError):

            self.create_session(
                mining_run=run
            )

    def test_invalid_run_prediction_source(self):
        """Refuser une provenance inconnue."""

        run = replace(
            self.mining_run,
            prediction_source="unknown",
        )

        with self.assertRaises(ValueError):

            self.create_session(
                mining_run=run
            )

    def test_candidate_source_mismatch(self):
        """Refuser une provenance différente du mining run."""

        run = self.replace_first_train_candidate(
            prediction_source="m2"
        )

        with self.assertRaises(ValueError):

            self.create_session(
                mining_run=run
            )

    def test_candidate_report_hash_mismatch(self):
        """Refuser un candidat issu d'un autre rapport."""

        run = self.replace_first_train_candidate(
            mining_report_sha256="d" * 64
        )

        with self.assertRaises(ValueError):

            self.create_session(
                mining_run=run
            )

    def test_candidate_manifest_hash_mismatch(self):
        """Refuser un candidat issu d'un autre manifeste."""

        run = self.replace_first_train_candidate(
            manifest_sha256="d" * 64
        )

        with self.assertRaises(ValueError):

            self.create_session(
                mining_run=run
            )

    def test_candidate_predictions_hash_mismatch(self):
        """Refuser un candidat issu d'autres prédictions."""

        run = self.replace_first_train_candidate(
            predictions_sha256="d" * 64
        )

        with self.assertRaises(ValueError):

            self.create_session(
                mining_run=run
            )

    def test_candidate_model_version_mismatch(self):
        """Refuser une version de modèle incohérente."""

        run = replace(
            self.mining_run,
            model_version="another-model",
        )

        with self.assertRaises(ValueError):

            self.create_session(
                mining_run=run
            )

    def test_candidate_identifier_mismatch(self):
        """Refuser un identifiant qui ne correspond pas au contenu."""

        run = self.replace_first_train_candidate(
            candidate_id="m4_" + "f" * 64
        )

        with self.assertRaises(ValueError):

            self.create_session(
                mining_run=run
            )

    # =====================================================
    # 6. Propriétés de la session
    # =====================================================

    def test_train_session_properties(self):
        """Vérifier les propriétés initiales de TRAIN."""

        session = self.create_session()

        self.assertEqual(
            session.annotator_id,
            ANNOTATOR_ID,
        )

        self.assertEqual(
            session.split,
            DatasetSplit.TRAIN,
        )

        self.assertEqual(
            session.total_candidates,
            3,
        )

        self.assertEqual(
            session.current_index,
            0,
        )

        self.assertEqual(
            session.current_position,
            1,
        )

        self.assertTrue(
            session.is_synthetic
        )

        self.assertEqual(
            session.prediction_source,
            "synthetic",
        )

        self.assertIsNone(
            session.current_annotation
        )

    def test_val_session_properties(self):
        """Vérifier l'isolation de la partition VAL."""

        session = self.create_session(
            split=DatasetSplit.VAL
        )

        self.assertEqual(
            session.total_candidates,
            1,
        )

        self.assertEqual(
            session.current_candidate.candidate.split,
            DatasetSplit.VAL,
        )

        self.assertFalse(
            session.has_previous
        )

        self.assertFalse(
            session.has_next
        )

    def test_declared_m2_session_properties(self):
        """Vérifier la provenance M2 simulée."""

        session = self.create_session(
            mining_run=self.create_declared_m2_run()
        )

        self.assertEqual(
            session.prediction_source,
            "m2",
        )

        self.assertFalse(
            session.is_synthetic
        )

    def test_deterministic_candidate_order(self):
        """Garantir un ordre reproductible par identifiant."""

        reversed_run = replace(
            self.mining_run,
            train_candidates=tuple(
                reversed(
                    self.train_candidates
                )
            ),
        )

        first_session = self.create_session()

        second_session = self.create_session(
            mining_run=reversed_run
        )

        for index in range(3):

            first = first_session.go_to(index)

            second = second_session.go_to(index)

            self.assertEqual(
                first.candidate_id,
                second.candidate_id,
            )

    def test_selected_candidates_are_sorted(self):
        """Vérifier le tri des identifiants."""

        candidates = validate_session_candidates(
            self.mining_run,
            DatasetSplit.TRAIN,
        )

        identifiers = [
            loaded.candidate_id
            for loaded in candidates
        ]

        self.assertEqual(
            identifiers,
            sorted(identifiers),
        )

    # =====================================================
    # 7. Navigation entre les candidats
    # =====================================================

    def test_go_to_valid_index(self):
        """Naviguer vers un index valide."""

        session = self.create_session()

        selected = session.go_to(2)

        self.assertEqual(
            session.current_index,
            2,
        )

        self.assertEqual(
            session.current_position,
            3,
        )

        self.assertEqual(
            selected,
            session.current_candidate,
        )

    def test_go_to_invalid_index_type(self):
        """Refuser les index non entiers."""

        session = self.create_session()

        for value in (
            True,
            False,
            "1",
            1.0,
            None,
        ):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    session.go_to(value)

    def test_go_to_outside_bounds(self):
        """Refuser les index hors de la session."""

        session = self.create_session()

        for index in (-1, 3, 100):

            with self.subTest(index=index):

                with self.assertRaises(IndexError):

                    session.go_to(index)

        self.assertEqual(
            session.current_index,
            0,
        )

    def test_go_to_candidate_identifier(self):
        """Naviguer directement par identifiant."""

        session = self.create_session()

        target = self.train_candidates[1]

        selected = session.go_to_candidate(
            target.candidate_id
        )

        self.assertEqual(
            selected,
            target,
        )

    def test_go_to_unknown_identifier(self):
        """Refuser un identifiant absent de la session."""

        session = self.create_session()

        with self.assertRaises(ValueError):

            session.go_to_candidate(
                "m4_" + "f" * 64
            )

    def test_go_to_invalid_identifier_type(self):
        """Refuser un identifiant non textuel."""

        session = self.create_session()

        with self.assertRaises(TypeError):

            session.go_to_candidate(123)

    def test_go_to_other_partition_identifier(self):
        """Interdire la navigation vers une autre partition."""

        session = self.create_session()

        with self.assertRaises(ValueError):

            session.go_to_candidate(
                self.val_candidates[0].candidate_id
            )

    def test_next_candidate(self):
        """Passer au candidat suivant."""

        session = self.create_session()

        session.next_candidate()

        self.assertEqual(
            session.current_index,
            1,
        )

        self.assertTrue(
            session.has_previous
        )

    def test_previous_candidate(self):
        """Revenir au candidat précédent."""

        session = self.create_session()

        session.go_to(2)

        session.previous_candidate()

        self.assertEqual(
            session.current_index,
            1,
        )

    def test_next_at_last_candidate(self):
        """Ne pas dépasser le dernier candidat."""

        session = self.create_session()

        session.go_to(2)

        last = session.current_candidate

        self.assertEqual(
            session.next_candidate(),
            last,
        )

        self.assertFalse(
            session.has_next
        )

    def test_previous_at_first_candidate(self):
        """Ne pas dépasser le premier candidat."""

        session = self.create_session()

        first = session.current_candidate

        self.assertEqual(
            session.previous_candidate(),
            first,
        )

        self.assertFalse(
            session.has_previous
        )

    def test_next_pending_candidate(self):
        """Naviguer vers le prochain candidat non examiné."""

        session = self.create_session()

        self.submit_cloud(session)

        selected = session.next_pending_candidate()

        self.assertIsNotNone(selected)

        self.assertEqual(
            session.current_index,
            1,
        )

        self.assertIsNone(
            session.current_annotation
        )

    def test_next_pending_skips_reviewed(self):
        """Ignorer les candidats déjà examinés."""

        session = self.create_session()

        self.submit_cloud(session)

        session.go_to(1)

        self.submit_ambiguous(session)

        session.go_to(0)

        session.next_pending_candidate()

        self.assertEqual(
            session.current_index,
            2,
        )

    def test_next_pending_wraparound(self):
        """Rechercher circulairement les candidats restants."""

        session = self.create_session()

        session.go_to(2)

        self.submit_cloud(session)

        session.next_pending_candidate()

        self.assertEqual(
            session.current_index,
            0,
        )

    def test_next_pending_current_candidate(self):
        """Retrouver le candidat courant s'il est le seul restant."""

        session = self.create_session()

        session.go_to(1)

        self.submit_cloud(session)

        session.go_to(2)

        self.submit_cloud(session)

        session.go_to(0)

        selected = session.next_pending_candidate()

        self.assertEqual(
            selected,
            session.current_candidate,
        )

        self.assertEqual(
            session.current_index,
            0,
        )

    def test_no_pending_candidate(self):
        """Retourner None lorsque tous les candidats sont examinés."""

        session = self.create_session()

        for index in range(3):

            session.go_to(index)

            self.submit_cloud(session)

        self.assertIsNone(
            session.next_pending_candidate()
        )

    # =====================================================
    # 8. Chargement et cache des ROI
    # =====================================================

    def test_load_current_roi(self):
        """Extraire les représentations du candidat actif."""

        session = self.create_session()

        result = session.load_current_roi()

        self.assertIsInstance(
            result,
            ExtractedROI,
        )

        self.assertEqual(
            result.candidate_id,
            session.current_candidate.candidate_id,
        )

        self.assertTrue(result.roi_png)

        self.assertTrue(result.context_png)

        self.assertTrue(result.overview_png)

    def test_roi_cache_reused(self):
        """Réutiliser la ROI du même candidat."""

        session = self.create_session()

        first = session.load_current_roi()

        with patch(
            "src.false_alarms.annotation_session."
            "extract_candidate_roi"
        ) as extractor:

            second = session.load_current_roi()

            extractor.assert_not_called()

        self.assertIs(
            first,
            second,
        )

    def test_roi_cache_invalidated_on_navigation(self):
        """Ne jamais réutiliser la ROI d'un autre candidat."""

        session = self.create_session()

        first = session.load_current_roi()

        session.next_candidate()

        second = session.load_current_roi()

        self.assertNotEqual(
            first.candidate_id,
            second.candidate_id,
        )

        self.assertIsNot(
            first,
            second,
        )

    def test_same_index_preserves_cache(self):
        """Conserver le cache si le candidat ne change pas."""

        session = self.create_session()

        first = session.load_current_roi()

        session.go_to(
            session.current_index
        )

        self.assertIs(
            first,
            session.load_current_roi(),
        )

    def test_refresh_roi(self):
        """Forcer une nouvelle vérification de l'image."""

        session = self.create_session()

        first = session.load_current_roi()

        second = session.load_current_roi(
            refresh=True
        )

        self.assertIsNot(
            first,
            second,
        )

        self.assertEqual(
            first,
            second,
        )

    def test_invalid_refresh_parameter(self):
        """Refuser un paramètre refresh non booléen."""

        session = self.create_session()

        for value in (
            1,
            "true",
            None,
        ):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    session.load_current_roi(
                        refresh=value
                    )

    def test_roi_missing_image(self):
        """Signaler une image physique absente."""

        session = self.create_session()

        path = (
            self.image_root
            / session.current_candidate.candidate.image_path
        )

        path.unlink()

        with self.assertRaises(
            (ValueError, OSError)
        ):

            session.load_current_roi()

    def test_roi_image_hash(self):
        """Comparer l'empreinte ROI au fichier physique."""

        session = self.create_session()

        result = session.load_current_roi()

        path = (
            self.image_root
            / result.image_path
        )

        expected_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        self.assertEqual(
            result.image_sha256,
            expected_hash,
        )

    def test_roi_context_ratio(self):
        """Appliquer le ratio configuré dans la session."""

        session = self.create_session(
            context_ratio=0.0
        )

        result = session.load_current_roi()

        self.assertEqual(
            result.crop_box,
            result.context_box,
        )

        self.assertEqual(
            result.roi_png,
            result.context_png,
        )

    def test_roi_provenance_mismatches(self):
        """Refuser toute incohérence de provenance de la ROI."""

        session = self.create_session()

        original = session.load_current_roi()

        invalid_values = {
            "candidate_id": "m4_" + "f" * 64,
            "image_path": "other/image.jpg",
            "prediction_source": "m2",
            "split": DatasetSplit.VAL,
            "mining_report_sha256": "d" * 64,
            "manifest_sha256": "d" * 64,
            "predictions_sha256": "d" * 64,
            "image_sha256": "invalid",
        }

        for field, value in invalid_values.items():

            with self.subTest(field=field):

                modified = replace(
                    original,
                    **{field: value},
                )

                with patch(
                    "src.false_alarms.annotation_session."
                    "extract_candidate_roi",
                    return_value=modified,
                ):

                    with self.assertRaises(ValueError):

                        session.load_current_roi(
                            refresh=True
                        )

    # =====================================================
    # 9. Intégrité des images pendant la session
    # =====================================================

    def test_changed_image_rejected_on_refresh(self):
        """Détecter une image modifiée après consultation."""

        session = self.create_session()

        result = session.load_current_roi()

        path = (
            self.image_root
            / result.image_path
        )

        # Modifier uniquement une fixture temporaire.
        with Image.new(
            "RGB",
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            (255, 0, 0),
        ) as modified:

            modified.save(
                path,
                format="JPEG",
                quality=95,
            )

        with self.assertRaises(ValueError):

            session.load_current_roi(
                refresh=True
            )

    def test_changed_image_rejected_after_navigation(self):
        """Conserver l'empreinte après un changement de candidat."""

        session = self.create_session()

        result = session.load_current_roi()

        original_index = session.current_index

        path = (
            self.image_root
            / result.image_path
        )

        session.next_candidate()

        with Image.new(
            "RGB",
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            (255, 0, 0),
        ) as modified:

            modified.save(
                path,
                format="JPEG",
                quality=95,
            )

        session.go_to(
            original_index
        )

        with self.assertRaises(ValueError):

            session.load_current_roi()

    def test_changed_image_rejected_on_submit(self):
        """Revérifier l'image avant toute décision humaine."""

        session = self.create_session()

        result = session.load_current_roi()

        path = (
            self.image_root
            / result.image_path
        )

        with Image.new(
            "RGB",
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            (255, 0, 0),
        ) as modified:

            modified.save(
                path,
                format="JPEG",
                quality=95,
            )

        with self.assertRaises(ValueError):

            session.submit_annotation(
                displayed_roi=result,
                category=NegativeCategory.CLOUD,
                review_status=ReviewStatus.VERIFIED,
                notes="Décision sur une image modifiée.",
            )

        self.assertEqual(
            session.annotation_history,
            (),
        )

        self.assertIsNone(
            session.current_annotation
        )

    def test_original_image_preserved(self):
        """Ne modifier ni le JPEG ni sa date de modification."""

        session = self.create_session()

        path = (
            self.image_root
            / session.current_candidate.candidate.image_path
        )

        original_content = path.read_bytes()

        original_mtime = path.stat().st_mtime_ns

        self.submit_cloud(session)

        self.assertEqual(
            path.read_bytes(),
            original_content,
        )

        self.assertEqual(
            path.stat().st_mtime_ns,
            original_mtime,
        )

    # =====================================================
    # 10. Validation des décisions humaines
    # =====================================================

    def test_submit_without_loading_roi(self):
        """Interdire une décision avant consultation de la ROI."""

        session = self.create_session()

        with self.assertRaises(RuntimeError):

            session.submit_annotation(
                displayed_roi=None,
                category=NegativeCategory.CLOUD,
                review_status=ReviewStatus.VERIFIED,
                notes="Décision sans image.",
            )

    def test_submit_after_navigation_without_loading(self):
        """Exiger la consultation du nouveau candidat."""

        session = self.create_session()

        displayed_roi = session.load_current_roi()

        session.next_candidate()

        with self.assertRaises(RuntimeError):

            session.submit_annotation(
                displayed_roi=displayed_roi,
                category=NegativeCategory.CLOUD,
                review_status=ReviewStatus.VERIFIED,
                notes="Décision sans nouvelle ROI.",
            )

    def test_submit_verified_cloud(self):
        """Créer une annotation vérifiée de type nuage."""

        session = self.create_session()

        annotation = self.submit_cloud(
            session
        )

        self.assertIsInstance(
            annotation,
            HumanAnnotation,
        )

        self.assertEqual(
            annotation.category,
            NegativeCategory.CLOUD,
        )

        self.assertEqual(
            annotation.review_status,
            ReviewStatus.VERIFIED,
        )

        self.assertEqual(
            session.current_annotation,
            annotation,
        )

    def test_submit_verified_smoke(self):
        """Créer une décision de type fumée."""

        session = self.create_session()

        annotation = self.submit_smoke(
            session
        )

        self.assertEqual(
            annotation.category,
            NegativeCategory.SMOKE,
        )

        self.assertFalse(
            annotation.is_hard_negative
        )

    def test_submit_ambiguous_annotation(self):
        """Conserver une décision incertaine."""

        session = self.create_session()

        annotation = self.submit_ambiguous(
            session
        )

        self.assertEqual(
            annotation.category,
            NegativeCategory.UNKNOWN,
        )

        self.assertEqual(
            annotation.review_status,
            ReviewStatus.AMBIGUOUS,
        )

        self.assertFalse(
            annotation.is_verified
        )

    def test_submit_invalid_category_status_pairs(self):
        """Refuser les combinaisons interdites par le contrat."""

        session = self.create_session()

        displayed_roi = session.load_current_roi()

        invalid_pairs = (
            (
                NegativeCategory.UNKNOWN,
                ReviewStatus.VERIFIED,
            ),
            (
                NegativeCategory.CLOUD,
                ReviewStatus.AMBIGUOUS,
            ),
            (
                NegativeCategory.SMOKE,
                ReviewStatus.PENDING,
            ),
        )

        for category, status in invalid_pairs:

            with self.subTest(
                category=category,
                status=status,
            ):

                with self.assertRaises(ValueError):

                    session.submit_annotation(
                        displayed_roi=displayed_roi,
                        category=category,
                        review_status=status,
                        notes="Décision invalide.",
                    )

        self.assertEqual(
            session.annotation_history,
            (),
        )

    def test_submit_invalid_category_type(self):
        """Refuser une catégorie non conforme au contrat."""

        session = self.create_session()

        displayed_roi = session.load_current_roi()

        with self.assertRaises(
            (ValueError, TypeError)
        ):

            session.submit_annotation(
                displayed_roi=displayed_roi,
                category="cloud",
                review_status=ReviewStatus.VERIFIED,
                notes="Catégorie invalide.",
            )

    def test_submit_invalid_status_type(self):
        """Refuser un statut non conforme au contrat."""

        session = self.create_session()

        displayed_roi = session.load_current_roi()

        with self.assertRaises(
            (ValueError, TypeError)
        ):

            session.submit_annotation(
                displayed_roi=displayed_roi,
                category=NegativeCategory.CLOUD,
                review_status="verified",
                notes="Statut invalide.",
            )

    def test_submit_invalid_notes(self):
        """Exiger une justification textuelle valide."""

        session = self.create_session()

        displayed_roi = session.load_current_roi()

        for notes in (
            "",
            "   ",
            None,
            123,
            " justification ",
        ):

            with self.subTest(notes=notes):

                with self.assertRaises(
                    (ValueError, TypeError)
                ):

                    session.submit_annotation(
                        displayed_roi=displayed_roi,
                        category=NegativeCategory.CLOUD,
                        review_status=ReviewStatus.VERIFIED,
                        notes=notes,
                    )

        self.assertEqual(
            session.annotation_history,
            (),
        )

    def test_annotation_provenance(self):
        """Conserver l'identité et les empreintes de la décision."""

        session = self.create_session()

        result = session.load_current_roi()

        annotation = self.submit_cloud(
            session
        )

        self.assertEqual(
            annotation.annotator_id,
            ANNOTATOR_ID,
        )

        self.assertEqual(
            annotation.candidate_id,
            result.candidate_id,
        )

        self.assertEqual(
            annotation.image_sha256,
            result.image_sha256,
        )

        self.assertEqual(
            annotation.mining_report_sha256,
            REPORT_HASH,
        )

        self.assertEqual(
            annotation.prediction_source,
            "synthetic",
        )

        self.assertIsNone(
            annotation.previous_annotation_id
        )

    def test_synthetic_annotation_not_eligible(self):
        """Interdire l'utilisation des fixtures pour l'entraînement."""

        session = self.create_session()

        annotation = self.submit_cloud(
            session
        )

        self.assertFalse(
            annotation.is_real_prediction
        )

        self.assertFalse(
            is_eligible_for_training(
                session.current_candidate.candidate,
                annotation,
            )
        )

    def test_val_annotation(self):
        """Autoriser une annotation de validation conforme."""

        session = self.create_session(
            split=DatasetSplit.VAL
        )

        annotation = self.submit_cloud(
            session
        )

        self.assertEqual(
            annotation.candidate_id,
            self.val_candidates[0].candidate_id,
        )

        self.assertFalse(
            is_eligible_for_training(
                session.current_candidate.candidate,
                annotation,
            )
        )

    # =====================================================
    # 11. Historique et corrections
    # =====================================================

    def test_first_annotation_history(self):
        """Ajouter la première décision à l'historique."""

        session = self.create_session()

        annotation = self.submit_cloud(
            session
        )

        self.assertEqual(
            session.annotation_history,
            (annotation,),
        )

        self.assertEqual(
            session.latest_annotations,
            (annotation,),
        )

    def test_annotation_correction_chain(self):
        """Relier une correction à la décision précédente."""

        session = self.create_session()

        first = self.submit_cloud(
            session
        )

        second = self.submit_smoke(
            session
        )

        self.assertNotEqual(
            first.annotation_id,
            second.annotation_id,
        )

        self.assertEqual(
            second.previous_annotation_id,
            first.annotation_id,
        )

        self.assertEqual(
            session.annotation_history,
            (first, second),
        )

        self.assertEqual(
            session.latest_annotations,
            (second,),
        )

    def test_multiple_corrections(self):
        """Conserver une chaîne complète de trois décisions."""

        session = self.create_session()

        first = self.submit_cloud(session)

        second = self.submit_smoke(session)

        third = self.submit_ambiguous(session)

        self.assertEqual(
            second.previous_annotation_id,
            first.annotation_id,
        )

        self.assertEqual(
            third.previous_annotation_id,
            second.annotation_id,
        )

        self.assertEqual(
            len(session.annotation_history),
            3,
        )

        self.assertEqual(
            len(session.latest_annotations),
            1,
        )

    def test_history_immutable_snapshot(self):
        """Exposer un historique indépendant des ajouts suivants."""

        session = self.create_session()

        first = self.submit_cloud(session)

        snapshot = session.annotation_history

        self.submit_smoke(session)

        self.assertIsInstance(
            snapshot,
            tuple,
        )

        self.assertEqual(
            snapshot,
            (first,),
        )

        self.assertEqual(
            len(session.annotation_history),
            2,
        )

    def test_annotation_restored_after_navigation(self):
        """Retrouver la dernière décision en revenant au candidat."""

        session = self.create_session()

        annotation = self.submit_cloud(
            session
        )

        session.next_candidate()

        self.assertIsNone(
            session.current_annotation
        )

        session.previous_candidate()

        self.assertEqual(
            session.current_annotation,
            annotation,
        )

    def test_independent_candidate_histories(self):
        """Ne pas relier les décisions de candidats différents."""

        session = self.create_session()

        first = self.submit_cloud(session)

        session.next_candidate()

        second = self.submit_smoke(session)

        self.assertNotEqual(
            first.candidate_id,
            second.candidate_id,
        )

        self.assertIsNone(
            second.previous_annotation_id
        )

        self.assertEqual(
            len(session.latest_annotations),
            2,
        )

    def test_latest_annotations_deterministic_order(self):
        """Retourner les dernières décisions dans l'ordre de session."""

        session = self.create_session()

        for index in (2, 0, 1):

            session.go_to(index)

            self.submit_cloud(session)

        identifiers = [
            annotation.candidate_id
            for annotation in session.latest_annotations
        ]

        self.assertEqual(
            identifiers,
            sorted(identifiers),
        )

    def test_failed_correction_preserves_previous(self):
        """Ne pas écraser une décision après une erreur."""

        session = self.create_session()

        first = self.submit_cloud(
            session
        )

        # Reafficher la ROI avant de tenter une correction.
        displayed_roi = session.load_current_roi()

        with self.assertRaises(ValueError):

            session.submit_annotation(
                displayed_roi=displayed_roi,
                category=NegativeCategory.UNKNOWN,
                review_status=ReviewStatus.VERIFIED,
                notes="Correction invalide.",
            )

        self.assertEqual(
            session.current_annotation,
            first,
        )

        self.assertEqual(
            session.annotation_history,
            (first,),
        )

    def test_annotation_immutable(self):
        """Interdire la modification directe d'une décision."""

        session = self.create_session()

        annotation = self.submit_cloud(
            session
        )

        with self.assertRaises(FrozenInstanceError):

            annotation.notes = "Modification interdite"

    # =====================================================
    # 12. Statistiques de progression
    # =====================================================

    def test_initial_progress(self):
        """Vérifier les statistiques avant toute annotation."""

        session = self.create_session()

        progress = session.get_progress()

        self.assertIsInstance(
            progress,
            SessionProgress,
        )

        self.assertEqual(
            progress.total_candidates,
            3,
        )

        self.assertEqual(
            progress.reviewed_candidates,
            0,
        )

        self.assertEqual(
            progress.pending_candidates,
            3,
        )

        self.assertEqual(
            progress.verified_candidates,
            0,
        )

        self.assertEqual(
            progress.ambiguous_candidates,
            0,
        )

        self.assertEqual(
            progress.verified_hard_negatives,
            0,
        )

        self.assertEqual(
            progress.completion_percentage,
            0.0,
        )

        self.assertFalse(
            progress.is_complete
        )

    def test_progress_after_verified_annotation(self):
        """Compter une décision vérifiée."""

        session = self.create_session()

        self.submit_cloud(session)

        progress = session.get_progress()

        self.assertEqual(
            progress.reviewed_candidates,
            1,
        )

        self.assertEqual(
            progress.pending_candidates,
            2,
        )

        self.assertEqual(
            progress.verified_candidates,
            1,
        )

        self.assertAlmostEqual(
            progress.completion_percentage,
            100.0 / 3.0,
        )

    def test_progress_after_ambiguous_annotation(self):
        """Compter une décision ambiguë comme examinée."""

        session = self.create_session()

        self.submit_ambiguous(session)

        progress = session.get_progress()

        self.assertEqual(
            progress.reviewed_candidates,
            1,
        )

        self.assertEqual(
            progress.ambiguous_candidates,
            1,
        )

        self.assertEqual(
            progress.verified_candidates,
            0,
        )

    def test_progress_after_correction(self):
        """Compter les dernières décisions sans doublons."""

        session = self.create_session()

        self.submit_cloud(session)

        self.submit_ambiguous(session)

        progress = session.get_progress()

        self.assertEqual(
            progress.reviewed_candidates,
            1,
        )

        self.assertEqual(
            progress.verified_candidates,
            0,
        )

        self.assertEqual(
            progress.ambiguous_candidates,
            1,
        )

        self.assertEqual(
            len(session.annotation_history),
            2,
        )

    def test_synthetic_hard_negative_count(self):
        """Exclure les hard negatives artificiels du compteur réel."""

        session = self.create_session()

        annotation = self.submit_cloud(
            session
        )

        self.assertTrue(
            annotation.is_hard_negative
        )

        self.assertEqual(
            session.get_progress().verified_hard_negatives,
            0,
        )

    def test_declared_m2_hard_negative_count(self):
        """Tester le compteur avec une provenance M2 simulée."""

        session = self.create_session(
            mining_run=self.create_declared_m2_run()
        )

        self.submit_cloud(session)

        self.assertEqual(
            session.get_progress().verified_hard_negatives,
            1,
        )

    def test_declared_m2_smoke_not_hard_negative(self):
        """Ne pas compter la fumée comme faux positif."""

        session = self.create_session(
            mining_run=self.create_declared_m2_run()
        )

        self.submit_smoke(session)

        self.assertEqual(
            session.get_progress().verified_hard_negatives,
            0,
        )

    def test_complete_session(self):
        """Atteindre 100 % après examen de tous les candidats."""

        session = self.create_session()

        self.submit_cloud(session)

        session.next_candidate()

        self.submit_smoke(session)

        session.next_candidate()

        self.submit_ambiguous(session)

        progress = session.get_progress()

        self.assertEqual(
            progress.reviewed_candidates,
            3,
        )

        self.assertEqual(
            progress.pending_candidates,
            0,
        )

        self.assertEqual(
            progress.verified_candidates,
            2,
        )

        self.assertEqual(
            progress.ambiguous_candidates,
            1,
        )

        self.assertEqual(
            progress.completion_percentage,
            100.0,
        )

        self.assertTrue(
            progress.is_complete
        )

    def test_progress_current_position(self):
        """Synchroniser la position avec la navigation."""

        session = self.create_session()

        session.go_to(2)

        self.assertEqual(
            session.get_progress().current_position,
            3,
        )

    def test_empty_progress_percentage(self):
        """Éviter une division par zéro."""

        progress = SessionProgress(
            total_candidates=0,
            reviewed_candidates=0,
            pending_candidates=0,
            verified_candidates=0,
            ambiguous_candidates=0,
            verified_hard_negatives=0,
            current_position=0,
        )

        self.assertEqual(
            progress.completion_percentage,
            0.0,
        )

        self.assertFalse(
            progress.is_complete
        )

    def test_progress_immutable(self):
        """Interdire la modification directe des statistiques."""

        session = self.create_session()

        progress = session.get_progress()

        with self.assertRaises(FrozenInstanceError):

            progress.total_candidates = 100

    # =====================================================
    # 13. Isolation des sessions
    # =====================================================

    def test_independent_sessions(self):
        """Ne pas partager les annotations entre deux sessions."""

        first_session = self.create_session()

        second_session = self.create_session()

        self.submit_cloud(first_session)

        self.assertEqual(
            len(first_session.annotation_history),
            1,
        )

        self.assertEqual(
            len(second_session.annotation_history),
            0,
        )

    def test_independent_session_navigation(self):
        """Ne pas partager la position courante."""

        first_session = self.create_session()

        second_session = self.create_session()

        first_session.next_candidate()

        self.assertEqual(
            first_session.current_index,
            1,
        )

        self.assertEqual(
            second_session.current_index,
            0,
        )

    def test_raw_candidate_preserved(self):
        """Ne pas modifier le candidat brut après annotation."""

        session = self.create_session()

        before = session.current_candidate

        self.submit_cloud(session)

        after = session.current_candidate

        self.assertEqual(
            before,
            after,
        )

        self.assertEqual(
            after.candidate.category,
            NegativeCategory.UNKNOWN,
        )

        self.assertEqual(
            after.candidate.review_status,
            ReviewStatus.PENDING,
        )

    def test_session_creates_no_persistent_files(self):
        """Ne produire aucun fichier d'annotation persistant."""

        session = self.create_session()

        before = {
            path.relative_to(self.root).as_posix()
            for path in self.root.rglob("*")
        }

        self.submit_cloud(session)

        self.submit_smoke(session)

        after = {
            path.relative_to(self.root).as_posix()
            for path in self.root.rglob("*")
        }

        self.assertEqual(
            before,
            after,
        )


# =========================================================
# 14. Exécution directe des tests
# =========================================================

if __name__ == "__main__":

    unittest.main(
        verbosity=2
    )
