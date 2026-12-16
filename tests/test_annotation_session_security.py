
"""Tests de sécurité du moteur d'annotation M4."""

import unittest

from dataclasses import replace
from unittest.mock import patch

from PIL import Image

from src.false_alarms.contract import (
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.candidate_export import (
    generate_candidate_id,
)

import test_annotation_session as fixtures


# =========================================================
# 1. Configuration et fonctions utilitaires
# =========================================================

class TestAnnotationSessionSecurity(unittest.TestCase):
    """Vérifier la liaison entre la ROI affichée et la décision."""

    # Réutiliser les fixtures sans hériter des 94 anciens tests.
    setUp = fixtures.TestAnnotationSession.setUp

    create_candidate = (
        fixtures.TestAnnotationSession.create_candidate
    )

    create_session = (
        fixtures.TestAnnotationSession.create_session
    )

    def submit_roi(self, session, displayed_roi):
        """Soumettre explicitement la référence de la ROI."""

        return session.submit_annotation(
            category=NegativeCategory.CLOUD,
            review_status=ReviewStatus.VERIFIED,
            notes="Décision artificielle de sécurité.",
            displayed_roi=displayed_roi,
        )

    def assert_rejected_without_changes(
        self,
        session,
        displayed_roi,
        expected_exception=RuntimeError,
    ):
        """Vérifier le rejet sans modification des annotations."""

        history_before = session.annotation_history

        latest_before = session.latest_annotations

        progress_before = session.get_progress()

        current_before = session.current_annotation

        with self.assertRaises(expected_exception):

            self.submit_roi(
                session,
                displayed_roi,
            )

        # Une décision refusée ne doit modifier aucun résultat.
        self.assertEqual(
            session.annotation_history,
            history_before,
        )

        self.assertEqual(
            session.latest_annotations,
            latest_before,
        )

        self.assertEqual(
            session.get_progress(),
            progress_before,
        )

        self.assertEqual(
            session.current_annotation,
            current_before,
        )

    def create_shared_image_session(self):
        """Construire deux candidats sur une même image JPEG."""

        first = self.train_candidates[0]

        # Créer une deuxième boîte sur la même image physique.
        second_candidate = replace(
            first.candidate,
            box=(150.0, 120.0, 220.0, 200.0),
        )

        second = replace(
            first,
            candidate=second_candidate,
            candidate_id=generate_candidate_id(
                second_candidate
            ),
        )

        run = replace(
            self.mining_run,
            train_candidates=(first, second),
        )

        session = self.create_session(
            mining_run=run
        )

        return session, first, second

    # =====================================================
    # 2. Protection contre les ROI obsolètes
    # =====================================================

    def test_stale_roi_after_navigation(self):
        """Refuser une ancienne ROI après changement de candidat."""

        session = self.create_session()

        old_roi = session.load_current_roi()

        session.next_candidate()

        current_roi = session.load_current_roi()

        self.assertNotEqual(
            old_roi.candidate_id,
            current_roi.candidate_id,
        )

        self.assert_rejected_without_changes(
            session,
            old_roi,
        )

    def test_stale_roi_after_refresh(self):
        """Refuser une ancienne référence après rafraîchissement."""

        session = self.create_session()

        old_roi = session.load_current_roi()

        refreshed_roi = session.load_current_roi(
            refresh=True
        )

        # Le contenu est identique, mais la référence est nouvelle.
        self.assertEqual(
            old_roi,
            refreshed_roi,
        )

        self.assertIsNot(
            old_roi,
            refreshed_roi,
        )

        self.assert_rejected_without_changes(
            session,
            old_roi,
        )

    def test_stale_roi_after_return_to_candidate(self):
        """Refuser une ancienne ROI même après retour au candidat."""

        session = self.create_session()

        old_roi = session.load_current_roi()

        original_index = session.current_index

        session.next_candidate()

        session.load_current_roi()

        session.go_to(original_index)

        current_roi = session.load_current_roi()

        self.assertEqual(
            old_roi,
            current_roi,
        )

        self.assertIsNot(
            old_roi,
            current_roi,
        )

        self.assert_rejected_without_changes(
            session,
            old_roi,
        )

    # =====================================================
    # 3. Identité et isolation des références
    # =====================================================

    def test_foreign_session_roi_rejected(self):
        """Refuser une ROI issue d'une autre session."""

        first_session = self.create_session()

        second_session = self.create_session()

        foreign_roi = first_session.load_current_roi()

        local_roi = second_session.load_current_roi()

        self.assertEqual(
            foreign_roi,
            local_roi,
        )

        self.assertIsNot(
            foreign_roi,
            local_roi,
        )

        self.assert_rejected_without_changes(
            second_session,
            foreign_roi,
        )

        self.assertEqual(
            first_session.annotation_history,
            (),
        )

    def test_equal_roi_copy_rejected(self):
        """Refuser une copie même si son contenu est identique."""

        session = self.create_session()

        original = session.load_current_roi()

        copied = replace(original)

        self.assertEqual(
            original,
            copied,
        )

        self.assertIsNot(
            original,
            copied,
        )

        self.assert_rejected_without_changes(
            session,
            copied,
        )

    def test_invalid_roi_type_rejected(self):
        """Refuser les objets qui ne sont pas des ExtractedROI."""

        session = self.create_session()

        session.load_current_roi()

        for invalid_roi in (
            None,
            {},
            "roi",
            123,
            True,
        ):

            with self.subTest(value=invalid_roi):

                self.assert_rejected_without_changes(
                    session,
                    invalid_roi,
                    expected_exception=TypeError,
                )

    def test_missing_displayed_roi_argument(self):
        """Exiger explicitement la référence de la ROI."""

        session = self.create_session()

        session.load_current_roi()

        with self.assertRaises(TypeError):

            session.submit_annotation(
                category=NegativeCategory.CLOUD,
                review_status=ReviewStatus.VERIFIED,
                notes="Référence ROI absente.",
            )

        self.assertEqual(
            session.annotation_history,
            (),
        )

    # =====================================================
    # 4. Protection contre les doubles soumissions
    # =====================================================

    def test_duplicate_submission_rejected(self):
        """Interdire deux décisions avec la même référence."""

        session = self.create_session()

        displayed_roi = session.load_current_roi()

        first = self.submit_roi(
            session,
            displayed_roi,
        )

        self.assert_rejected_without_changes(
            session,
            displayed_roi,
        )

        self.assertEqual(
            session.annotation_history,
            (first,),
        )

    def test_consumed_roi_rejected_after_reload(self):
        """Refuser une référence consommée même après rechargement."""

        session = self.create_session()

        old_roi = session.load_current_roi()

        self.submit_roi(
            session,
            old_roi,
        )

        new_roi = session.load_current_roi()

        self.assertEqual(
            old_roi,
            new_roi,
        )

        self.assertIsNot(
            old_roi,
            new_roi,
        )

        self.assert_rejected_without_changes(
            session,
            old_roi,
        )

    def test_correction_after_new_display(self):
        """Autoriser une correction après un nouvel affichage."""

        session = self.create_session()

        first_roi = session.load_current_roi()

        first = self.submit_roi(
            session,
            first_roi,
        )

        second_roi = session.load_current_roi()

        self.assertIsNot(
            first_roi,
            second_roi,
        )

        second = session.submit_annotation(
            category=NegativeCategory.SMOKE,
            review_status=ReviewStatus.VERIFIED,
            notes="Correction après nouvelle consultation.",
            displayed_roi=second_roi,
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

        self.assertEqual(
            session.get_progress().reviewed_candidates,
            1,
        )

    # =====================================================
    # 5. Intégrité des images partagées
    # =====================================================

    def test_shared_unchanged_image_accepted(self):
        """Autoriser deux boîtes différentes sur une image intacte."""

        session, first, second = (
            self.create_shared_image_session()
        )

        session.go_to_candidate(
            first.candidate_id
        )

        first_roi = session.load_current_roi()

        first_annotation = self.submit_roi(
            session,
            first_roi,
        )

        session.go_to_candidate(
            second.candidate_id
        )

        second_roi = session.load_current_roi()

        second_annotation = self.submit_roi(
            session,
            second_roi,
        )

        self.assertEqual(
            first_roi.image_path,
            second_roi.image_path,
        )

        self.assertEqual(
            first_roi.image_sha256,
            second_roi.image_sha256,
        )

        self.assertNotEqual(
            first_roi.candidate_id,
            second_roi.candidate_id,
        )

        self.assertNotEqual(
            first_roi.crop_box,
            second_roi.crop_box,
        )

        self.assertEqual(
            session.annotation_history,
            (first_annotation, second_annotation),
        )

        self.assertIsNone(
            second_annotation.previous_annotation_id
        )

        self.assertTrue(
            session.get_progress().is_complete
        )

    def test_shared_modified_image_rejected(self):
        """Détecter une modification entre deux boîtes du même JPEG."""

        session, first, second = (
            self.create_shared_image_session()
        )

        session.go_to_candidate(
            first.candidate_id
        )

        first_roi = session.load_current_roi()

        first_annotation = self.submit_roi(
            session,
            first_roi,
        )

        path = self.image_root / first_roi.image_path

        # Modifier uniquement une image temporaire de test.
        with Image.new(
            "RGB",
            (
                fixtures.IMAGE_WIDTH,
                fixtures.IMAGE_HEIGHT,
            ),
            (255, 0, 0),
        ) as modified:

            modified.save(
                path,
                format="JPEG",
                quality=95,
            )

        session.go_to_candidate(
            second.candidate_id
        )

        progress_before = session.get_progress()

        # L'empreinte doit être liée à l'image, pas au candidat.
        with self.assertRaises(ValueError):

            session.load_current_roi()

        self.assertEqual(
            session.annotation_history,
            (first_annotation,),
        )

        self.assertEqual(
            session.get_progress(),
            progress_before,
        )

        self.assertIsNone(
            session.current_annotation
        )

        self.assert_rejected_without_changes(
            session,
            first_roi,
        )

    # =====================================================
    # 6. Intégrité du contenu visuel
    # =====================================================

    def test_changed_roi_content_same_hash_rejected(self):
        """Refuser une ROI modifiée malgré une empreinte identique."""

        session = self.create_session()

        original = session.load_current_roi()

        # Simuler une extraction incohérente avec le même SHA-256.
        modified = replace(
            original,
            roi_png=original.roi_png + b"modified",
        )

        self.assertEqual(
            original.image_sha256,
            modified.image_sha256,
        )

        self.assertNotEqual(
            original,
            modified,
        )

        with patch(
            "src.false_alarms.annotation_session."
            "extract_candidate_roi",
            return_value=modified,
        ):

            self.assert_rejected_without_changes(
                session,
                original,
                expected_exception=ValueError,
            )

        # Après échec, l'ancienne référence doit rester inutilisable.
        self.assert_rejected_without_changes(
            session,
            original,
        )

        # Une extraction réelle permet de reprendre la session.
        recovered = session.load_current_roi()

        self.assertEqual(
            recovered,
            original,
        )

        self.assertIsNot(
            recovered,
            original,
        )

        annotation = self.submit_roi(
            session,
            recovered,
        )

        self.assertEqual(
            session.annotation_history,
            (annotation,),
        )


# =========================================================
# 7. Exécution directe
# =========================================================

if __name__ == "__main__":

    unittest.main(
        verbosity=2
    )
